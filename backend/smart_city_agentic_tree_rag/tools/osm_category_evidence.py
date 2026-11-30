"""Verify category-constrained nearby POIs against OpenStreetMap feature history.

This adapter is deliberately evidence-only: it never changes the source CSV,
does not infer a category from a business name, and records the OSM object,
version date, tags, and distance used for each match.
"""
from __future__ import annotations

import json
import math
import os
import re
import logging
import random
import ssl
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import urlencode
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from typing import Any

from ..evidence.spatial_answer import extract_direction_predicate


OSM_API_URL = os.getenv("CITY_OSM_API_URL", "https://api.openstreetmap.org/api/0.6")
USER_AGENT = os.getenv("CITY_OSM_USER_AGENT", "IOC-TreeRAG/0.1 (OpenStreetMap category evidence)")
logger = logging.getLogger(__name__)


def _request_bytes(request, timeout: float) -> tuple[bytes, dict]:
    """Retry transient read-only map requests; never substitute source or query."""
    retries = int(os.getenv("CITY_OSM_MAX_RETRIES", "3"))
    if not 0 <= retries <= 3:
        raise ValueError("CITY_OSM_MAX_RETRIES must be between 0 and 3.")
    attempts = []
    for index in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read()
            attempts.append({"attempt": index + 1, "status": "success"})
            return body, {"attempt_count": index + 1, "attempts": attempts}
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            code = getattr(exc, "code", None)
            transient = (code in {408, 425, 429, 500, 502, 503, 504}
                         if isinstance(exc, urllib.error.HTTPError) else
                         not isinstance(getattr(exc, "reason", exc), ssl.SSLCertVerificationError))
            attempts.append({"attempt": index + 1, "status": "error",
                             "error_type": type(exc).__name__, "http_status": code})
            delay = min(30.0, 2 ** index + random.uniform(0, 0.25))
            retry_after = exc.headers.get("Retry-After") if isinstance(exc, urllib.error.HTTPError) and exc.headers else None
            if retry_after:
                try:
                    advertised = float(retry_after)
                except ValueError:
                    try:
                        advertised = (parsedate_to_datetime(retry_after) - datetime.now(timezone.utc)).total_seconds()
                    except (ValueError, TypeError, OverflowError):
                        advertised = 0
                if advertised > 60:
                    transient = False  # Do not retry earlier than the server permits.
                delay = max(delay, min(60.0, max(0.0, advertised)))
            if isinstance(exc, urllib.error.HTTPError):
                exc.close()
            if not transient or index >= retries:
                exc.request_attempts = attempts
                logger.warning("Map request failed after %s attempt(s): %s HTTP=%s",
                               len(attempts), type(exc).__name__, code)
                raise
            attempts[-1]["retry_delay_seconds"] = round(delay, 3)
            logger.warning("Map request attempt %s failed (%s HTTP=%s); retry in %.2fs",
                           index + 1, type(exc).__name__, code, delay)
            time.sleep(delay)


def _distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6_371_008.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    value = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * radius * math.asin(min(1.0, math.sqrt(value)))


def _category_terms(question: str) -> list[tuple[str, str]]:
    """Map explicit requested categories to OSM tag=value predicates.

    Exact OSM amenity values are accepted directly. A small synonym map handles
    common English category labels without classifying entities by their names.
    """
    text = question.casefold()
    predicates = {
        "cafe": ("amenity", "cafe"), "cafes": ("amenity", "cafe"),
        "coffee shop": ("amenity", "cafe"), "coffee shops": ("amenity", "cafe"),
        "restaurant": ("amenity", "restaurant"), "restaurants": ("amenity", "restaurant"),
        "bar": ("amenity", "bar"), "bars": ("amenity", "bar"),
        "pub": ("amenity", "pub"), "pubs": ("amenity", "pub"),
        "school": ("amenity", "school"), "schools": ("amenity", "school"),
        "hospital": ("amenity", "hospital"), "hospitals": ("amenity", "hospital"),
        "pharmacy": ("amenity", "pharmacy"), "pharmacies": ("amenity", "pharmacy"),
        "bank": ("amenity", "bank"), "banks": ("amenity", "bank"),
        "dentist": ("amenity", "dentist"), "dentists": ("amenity", "dentist"),
        "fast_food": ("amenity", "fast_food"), "cinema": ("amenity", "cinema"),
        # OSM represents sandwich venues through several independently
        # maintained tags; retain these as candidate predicates so the map
        # query can cover common deli and sandwich-cuisine tagging practices.
        "sandwich shop": ("shop", "deli"), "sandwich shops": ("shop", "deli"),
        "sandwich": ("cuisine", "sandwich"), "sandwiches": ("cuisine", "sandwich"),
    }
    found = [(label, tag) for label, tag in predicates.items()
             if re.search(rf"(?<![\w]){re.escape(label)}(?![\w])", text)]
    if any(label in {"bar", "bars"} for label, _ in found):
        # Pub is a venue subtype commonly included in natural-language "bars" queries.
        found.append(("pub", ("amenity", "pub")))
    if any(label in {"sandwich shop", "sandwich shops", "sandwich", "sandwiches"}
           for label, _ in found):
        found.append(("sandwich shop", ("amenity", "fast_food")))
    # MapQA category questions commonly use the exact underscore labels from
    # its amenity vocabulary (for example, money_transfer or art_school).
    # Preserve those observed category tokens as OSM amenity predicates rather
    # than silently treating them as unsupported prose.
    compound_labels = dict.fromkeys(re.findall(
        r"(?<![\w])([a-z][a-z0-9]*(?:_[a-z0-9]+)+)(?![\w])", text))
    for label in compound_labels:
        found.append((label, ("amenity", label)))
        # Dataset vocabularies often pluralize labels while OSM stores the
        # corresponding amenity value in singular form (e.g. arts_centres).
        if label.endswith("s") and len(label) > 2:
            found.append((label[:-1], ("amenity", label[:-1])))
    # MapQA also contains single-token amenity values (for example, "studio")
    # that are not in the synonym list above. For a nearest/closest request,
    # read the requested class from the noun phrase before its spatial clause
    # and query that exact OSM amenity value. This keeps OSM lookup available
    # across the source vocabulary without adding question-specific cases.
    nearest_patterns = (
        r"\b(?:nearest|closest)\s+(?:the\s+)?(.+?)\s+"
        r"(?:located|situated|positioned|found|east\s+of|west\s+of|north\s+of|south\s+of|"
        r"near|around|to|from)\b",
        r"\bwhat\s+(.+?)\s+is\s+(?:the\s+)?(?:nearest|closest)\b",
        r"\bwhich\s+(.+?)\s+is\s+(?:the\s+)?(?:nearest|closest)\b",
        r"\b(?:what|which)\s+(.+?)\s+is\s+(?:right\s+by|adjacent\s+to|next\s+to|beside|near|nearby|around)\b",
    )
    nearest_labels = [match.group(1) for pattern in nearest_patterns
                      if (match := re.search(pattern, text))]
    generic_labels = {"poi", "place", "location", "entity", "site", "thing", "item", "point"}
    for raw_label in nearest_labels:
        for part in re.split(r"\s*(?:;|/|\bor\b)\s*", raw_label):
            label = " ".join(part.split()).strip(" -_")
            if label and label not in generic_labels:
                found.append((label, ("amenity", label.replace(" ", "_"))))
    dentist_labels = {label for label, _ in found if label in {"dentist", "dentists"}}
    found.extend((label, ("healthcare", "dentist")) for label in dentist_labels)
    explicit = re.findall(r"\b(amenity|shop|leisure|tourism)=([a-z0-9_:-]+)\b", text)
    found.extend((value, (key, value)) for key, value in explicit)
    unique = {}
    for label, predicate in found:
        unique[predicate] = (label, predicate)
    return list(unique.values())


def _request_json(url: str, data: bytes | None = None, timeout: float = 20) -> Any:
    request = urllib.request.Request(
        url, data=data, headers={"User-Agent": USER_AGENT,
                                 "Content-Type": "application/x-www-form-urlencoded" if data else "application/json"},
    )
    body, metadata = _request_bytes(request, timeout)
    payload = json.loads(body.decode("utf-8"))
    if isinstance(payload, dict):
        payload["_request_metadata"] = metadata
    return payload


def _request_text(url: str, timeout: float = 30) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    body, _ = _request_bytes(request, timeout)
    return body.decode("utf-8")


def resolve_osm_named_anchor(name: str, region: str = "") -> dict:
    """Resolve a missing source-table anchor by a unique exact OSM name.

    Fuzzy results are not silently selected; multiple distinct exact-name
    locations remain ambiguous.
    """
    local_index = _local_osm_index_path()
    if local_index:
        import sqlite3
        wanted = _candidate_name_key(name)
        connection = sqlite3.connect(f"file:{local_index}?mode=ro", uri=True, timeout=20)
        try:
            local_matches = [
                {"name": item_name, "osm_type": osm_type, "osm_id": int(osm_id),
                 "lat": float(lat), "lon": float(lon), "category": None,
                 "display_name": item_name, "address": {}, "tags": json.loads(tags_json)}
                for item_name, osm_type, osm_id, lat, lon, tags_json in connection.execute(
                    "SELECT name, osm_type, osm_id, lat, lon, tags_json FROM features "
                    "WHERE name IS NOT NULL AND name != ''")
                if _candidate_name_key(item_name) == wanted
            ]
        finally:
            connection.close()
        if local_matches:
            coordinates = {(item["lat"], item["lon"]) for item in local_matches}
            return {
                "status": "unique" if len(coordinates) == 1 else "ambiguous",
                "query": name, "matches": local_matches,
                "distinct_coordinate_count": len(coordinates),
                "source": "local Illinois OSM snapshot exact-name lookup",
            }
    query = ", ".join(part.strip() for part in (name, region) if part and part.strip())
    endpoint = os.getenv("CITY_NOMINATIM_SEARCH_URL", "https://nominatim.openstreetmap.org/search")
    payload = _request_json(endpoint + "?" + urlencode({
        "q": query, "format": "jsonv2", "limit": 10, "addressdetails": 1,
        "namedetails": 1, "extratags": 1,
    }), timeout=20)
    wanted_keys = _anchor_name_keys(name)

    def is_exact_name_or_alias(item: dict) -> bool:
        values = [item.get("name", "")]
        alias_keys = {"name", "old_name", "alt_name", "official_name", "short_name",
                      "loc_name", "previous_name"}
        for source_key in ("namedetails", "extratags"):
            details = item.get(source_key) or {}
            if isinstance(details, dict):
                values.extend(value for key, value in details.items()
                              if key.casefold() in alias_keys)
        for value in values:
            for alias in re.split(r"\s*;\s*", str(value)):
                if alias.strip() and _anchor_name_keys(alias) & wanted_keys:
                    return True
        return False

    matches = [item for item in payload if is_exact_name_or_alias(item)]
    coordinates = {(float(item["lat"]), float(item["lon"])) for item in matches
                   if item.get("lat") is not None and item.get("lon") is not None}
    status = "no_match" if not coordinates else ("unique" if len(coordinates) == 1 else "ambiguous")
    return {
        "status": status, "query": query,
        "matches": [{"name": item.get("name"), "osm_type": item.get("osm_type"),
                     "osm_id": item.get("osm_id"), "lat": float(item["lat"]),
                     "lon": float(item["lon"]), "category": item.get("type"),
                     "display_name": item.get("display_name"), "address": item.get("address", {})}
                    for item in matches if item.get("lat") is not None and item.get("lon") is not None],
        "distinct_coordinate_count": len(coordinates),
        "source": "OpenStreetMap Nominatim exact-name search",
    }


def _road_intersection_name_key(value: str) -> str:
    """Normalize road labels without conflating distinct road classes or route refs."""
    road_type_aliases = {
        "st": "street", "str": "street", "street": "street",
        "rd": "road", "road": "road",
        "ave": "avenue", "av": "avenue", "avenue": "avenue",
        "hwy": "highway", "highway": "highway",
        "rte": "route", "route": "route",
        "blvd": "boulevard", "boulevard": "boulevard",
        "dr": "drive", "drive": "drive", "ln": "lane", "lane": "lane",
        "pkwy": "parkway", "parkway": "parkway", "ct": "court", "court": "court",
        "pl": "place", "place": "place",
    }
    compass = {"n": "north", "s": "south", "e": "east", "w": "west"}

    tokens = re.findall(r"\d+(?:st|nd|rd|th)?|[a-z]+", str(value or "").casefold())
    normalized = []
    for token in tokens:
        if re.fullmatch(r"\d+(?:st|nd|rd|th)", token):
            token = re.sub(r"(?:st|nd|rd|th)$", "", token)
        if token.isdigit():
            token = str(int(token))
        token = compass.get(token, road_type_aliases.get(token, token))
        normalized.append(token)
    # Strip directional prefixes/suffixes only from numbered named roads;
    # preserve road class and route identifiers so 104th Avenue and IL 104
    # cannot be mistaken for 104th Street.
    road_types = set(road_type_aliases.values())
    if any(token in road_types for token in normalized) and any(token.isdigit() for token in normalized):
        normalized = [token for token in normalized if token not in {"north", "south", "east", "west"}]
    return " ".join(sorted(normalized))


def _local_osm_road_intersection(road_a: str, road_b: str) -> dict | None:
    """Resolve exact road labels against the local Illinois OSM topology."""
    import sqlite3
    from pathlib import Path

    local_path = Path(_local_osm_index_path() or "")
    roads_path = local_path.parent / "roads.sqlite" if local_path else Path()
    pbf_path = local_path.parent / "illinois-latest.osm.pbf" if local_path else Path()
    if not roads_path.is_file() or not pbf_path.is_file():
        return None

    road_key = _road_intersection_name_key

    wanted_a, wanted_b = road_key(road_a), road_key(road_b)
    if not wanted_a or not wanted_b:
        return {"status": "no_match", "matches": [], "road_a": road_a, "road_b": road_b,
                "source": "local Illinois OSM road topology", "reason": "Road label is empty after normalization."}
    connection = sqlite3.connect(f"file:{roads_path}?mode=ro", uri=True)
    ways_by_key: dict[str, list[dict]] = {}
    try:
        for way_id, name, ref in connection.execute(
                "SELECT id, name, ref FROM ways WHERE highway IS NOT NULL AND (name IS NOT NULL OR ref IS NOT NULL)"):
            refs = [part.strip() for part in str(ref or "").split(";") if part.strip()]
            aliases = {road_key(name), road_key(ref)}
            aliases.update(road_key(f"{name or ''} {part}") for part in refs)
            for alias in aliases - {""}:
                ways_by_key.setdefault(alias, []).append({"id": int(way_id), "name": name, "ref": ref})
        ways_a = ways_by_key.get(wanted_a, [])
        ways_b = ways_by_key.get(wanted_b, [])
        if not ways_a or not ways_b:
            missing = [label for label, ways in ((road_a, ways_a), (road_b, ways_b)) if not ways]
            return {"status": "no_match", "matches": [], "road_a": road_a, "road_b": road_b,
                    "source": "local Illinois OSM road topology", "missing_road_labels": missing,
                    "candidate_way_counts": {"road_a": len(ways_a), "road_b": len(ways_b)}}
        rows = {int(row[0]): row for row in connection.execute(
            "SELECT id, name, ref, nodes FROM ways WHERE id IN (%s)" % ",".join("?" for _ in {
                item["id"] for item in ways_a + ways_b}),
            tuple({item["id"] for item in ways_a + ways_b}))}
        nodes_a = {int(node) for item in ways_a for node in json.loads(rows[item["id"]][3] or "[]")}
        nodes_b = {int(node) for item in ways_b for node in json.loads(rows[item["id"]][3] or "[]")}
        shared_nodes = nodes_a & nodes_b
    finally:
        connection.close()
    if not shared_nodes:
        return {"status": "no_match", "matches": [], "road_a": road_a, "road_b": road_b,
                "source": "local Illinois OSM shared highway-way nodes",
                "candidate_way_counts": {"road_a": len(ways_a), "road_b": len(ways_b)},
                "shared_node_count": 0}

    runtime_python = local_path.parent / "python"
    if runtime_python.is_dir() and str(runtime_python) not in __import__("sys").path:
        __import__("sys").path.insert(0, str(runtime_python))
    try:
        import osmium
    except ImportError as exc:
        return {"status": "incomplete", "matches": [], "road_a": road_a, "road_b": road_b,
                "source": "local Illinois OSM shared highway-way nodes",
                "error": f"pyosmium unavailable: {exc}"}
    coordinates = {}

    class NodeLocationHandler(osmium.SimpleHandler):
        def node(self, obj):
            if obj.id in shared_nodes and obj.location.valid():
                coordinates[int(obj.id)] = (float(obj.location.lat), float(obj.location.lon))

    NodeLocationHandler().apply_file(str(pbf_path), locations=False)
    matches = []
    for node_id in sorted(shared_nodes):
        coord = coordinates.get(node_id)
        if coord is None:
            continue
        for way_a in ways_a:
            if node_id not in {int(value) for value in json.loads(rows[way_a["id"]][3] or "[]")}:
                continue
            for way_b in ways_b:
                if node_id not in {int(value) for value in json.loads(rows[way_b["id"]][3] or "[]")}:
                    continue
                matches.append({"name": f"{road_a} & {road_b}", "osm_type": "node", "osm_id": node_id,
                                "lat": coord[0], "lon": coord[1], "tags": {},
                                "road_ways": [{"id": way_a["id"], "name": way_a["name"], "ref": way_a["ref"]},
                                              {"id": way_b["id"], "name": way_b["name"], "ref": way_b["ref"]}]})
    return {"status": "verified" if matches else "incomplete", "matches": matches,
            "road_a": road_a, "road_b": road_b,
            "source": "local Illinois OSM PBF shared highway-way node",
            "candidate_way_counts": {"road_a": len(ways_a), "road_b": len(ways_b)},
            "shared_node_count": len(shared_nodes), "coordinate_count": len(coordinates)}


def resolve_osm_road_intersection(road_a: str, road_b: str) -> dict:
    """Resolve two named roads by their shared OSM way node, without proximity guessing."""
    road_a, road_b = str(road_a or "").strip(), str(road_b or "").strip()
    if not road_a or not road_b:
        return {"status": "no_match", "matches": [], "source": "OpenStreetMap Overpass road topology"}

    local_result = _local_osm_road_intersection(road_a, road_b)
    if local_result and local_result.get("status") == "verified":
        return local_result
    if local_result and os.getenv("CITY_OSM_OFFLINE_ONLY", "0").strip().casefold() in {"1", "true", "yes"}:
        # A pinned local snapshot is authoritative for reproducible benchmark
        # runs. Avoid long, unstable Overpass retries after the snapshot has
        # already established that the named ways do not share a topology node.
        return {**local_result, "offline_only": True}

    def name_pattern(value: str) -> str:
        return ".*".join(re.escape(part) for part in value.split())

    # Keep the literal pair first. Some benchmark anchor labels include a
    # leading street number (e.g. "108 Davis Road") that is an address/prefix,
    # while OSM names the highway "Davis Road". Only try that alternate when
    # the local snapshot specifically lacks the literal road label, and still
    # require an actual shared OSM way node before accepting it.
    road_variants = {road_a: [road_a], road_b: [road_b]}
    missing = set(local_result.get("missing_road_labels", [])) if local_result else set()
    road_suffix = r"(?:road|rd|street|st|avenue|ave|boulevard|blvd|drive|dr|lane|ln|place|pl|court|ct)"
    for label in (road_a, road_b):
        if label not in missing:
            continue
        match = re.fullmatch(rf"\s*\d+\s+(.+?\b{road_suffix})\s*", label, re.I)
        if match:
            alias = match.group(1).strip()
            if alias and alias.casefold() != label.casefold():
                road_variants[label].append(alias)

    request_audit, errors = [], []
    seen_coordinates = set()
    for query_a in road_variants[road_a]:
        for query_b in road_variants[road_b]:
            a_pattern, b_pattern = name_pattern(query_a), name_pattern(query_b)
            # Restrict same-name roads to the Illinois benchmark extent. The
            # result must be a shared way node, never a guessed nearby point.
            query = (
                _overpass_header(45)
                + f'way["highway"]["name"~"{a_pattern}",i](37.0,-92.0,43.0,-87.0)->.road_a;'
                + f'way["highway"]["name"~"{b_pattern}",i](37.0,-92.0,43.0,-87.0)->.road_b;'
                + "node(w.road_a)(w.road_b);out body;"
            )
            try:
                payload = _request_overpass_json(query, timeout=55)
            except Exception as exc:
                errors.append({"query_roads": [query_a, query_b],
                               "error": f"{type(exc).__name__}: {exc}",
                               "request_attempts": getattr(exc, "overpass_endpoint_attempts", [])})
                continue
            matches = []
            for item in payload.get("elements", []):
                if item.get("lat") is None or item.get("lon") is None:
                    continue
                coord = (float(item["lat"]), float(item["lon"]))
                if coord in seen_coordinates:
                    continue
                seen_coordinates.add(coord)
                matches.append({"name": f"{road_a} & {road_b}", "osm_type": item.get("type"),
                                "osm_id": item.get("id"), "lat": coord[0], "lon": coord[1],
                                "tags": item.get("tags") or {},
                                "matched_road_labels": [query_a, query_b]})
                request_audit.append({"coordinate": coord, "endpoint": payload.get("_overpass_endpoint"),
                                      "query_roads": [query_a, query_b],
                                      "endpoint_attempts": payload.get("_overpass_failover_attempts", [])})
            if matches:
                return {"status": "verified", "matches": matches, "road_a": road_a, "road_b": road_b,
                        "source": "OpenStreetMap Overpass shared highway-way node",
                        "endpoint": payload.get("_overpass_endpoint"),
                        "endpoint_attempts": payload.get("_overpass_failover_attempts", []),
                        "local_snapshot_result": local_result,
                        "normalized_road_labels": request_audit[0]["query_roads"]}
    return {"status": "incomplete" if errors else "no_match", "matches": [],
            "road_a": road_a, "road_b": road_b,
            "source": "OpenStreetMap Overpass road topology",
            "local_snapshot_result": local_result,
            "candidate_road_label_pairs": [[a, b] for a in road_variants[road_a] for b in road_variants[road_b]],
            "request_errors": errors}


def _snapshot_timestamp() -> str | None:
    value = os.getenv("CITY_OSM_SNAPSHOT_TIMESTAMP", "").strip()
    if not value:
        return None
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset().total_seconds() != 0:
        raise ValueError("CITY_OSM_SNAPSHOT_TIMESTAMP must be an explicit UTC ISO timestamp.")
    return parsed.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _overpass_header(timeout: int) -> str:
    snapshot = _snapshot_timestamp()
    return f'[out:json][timeout:{timeout}]' + (f'[date:"{snapshot}"]' if snapshot else "") + ";"


def _overpass_endpoints() -> list[str]:
    """Return configured Overpass instances in preference order.

    The default primary is the instance reachable from the current deployment;
    callers can still pin a private instance or append organization-approved
    mirrors through environment configuration.
    """
    configured = os.getenv("CITY_OVERPASS_API_URL", "").strip()
    candidates = ([configured] if configured else [])
    candidates.extend(part.strip() for part in os.getenv(
        "CITY_OVERPASS_FAILOVER_URLS",
        "https://overpass-api.de/api/interpreter,"
        "https://maps.mail.ru/osm/tools/overpass/api/interpreter,"
        "https://overpass.private.coffee/api/interpreter",
    ).split(",") if part.strip())
    return list(dict.fromkeys(candidates))


def _request_overpass_json(query: str, timeout: float) -> dict:
    """Try Overpass instances in order and retain an audit of each failure."""
    attempts = []
    last_error = None
    for endpoint in _overpass_endpoints():
        try:
            payload = _request_json(endpoint, data=urlencode({"data": query}).encode(), timeout=timeout)
            payload["_overpass_endpoint"] = endpoint
            payload["_overpass_failover_attempts"] = attempts + [{"endpoint": endpoint, "status": "success"}]
            return payload
        except Exception as exc:
            last_error = exc
            attempts.append({"endpoint": endpoint, "status": "failed",
                             "error_type": type(exc).__name__, "error": str(exc),
                             "request_attempts": getattr(exc, "request_attempts", [])})
    if last_error is None:
        raise RuntimeError("No Overpass endpoint is configured.")
    last_error.overpass_endpoint_attempts = attempts
    raise last_error


def nearby_amenity_tags(anchors: list[tuple[float, float]], radius_m: float = 100,
                       source_records: list[dict] | None = None,
                       predicates: list[tuple[str, str]] | None = None,
                       anchor_name: str | None = None, *, exclude_anchor: bool = True) -> dict:
    """Return distinct OSM amenity tags observed inside a metric radius of anchors.

    Unlike candidate-name history matching, this operation queries the actual
    geospatial features in the requested circle and preserves the feature IDs,
    coordinates, tags and measured Haversine distance as evidence. When source
    rows are supplied, a feature must match a source name within 25m.
    """
    if not anchors or not 0 < float(radius_m) <= 5000:
        raise ValueError("Nearby amenity search requires anchors and a radius in (0, 5000] metres.")
    found: dict[tuple[str, str, str], dict] = {}
    errors = []
    request_audit = []
    excluded_anchor_features = []
    source_by_name = {}
    for record in source_records or []:
        source_by_name.setdefault(record["name"].strip().casefold(), []).append(record)
    excluded = set()
    local_index = _local_osm_index_path()
    if local_index:
        predicates = list(dict.fromkeys(predicates or []))
        local_items = _local_map_elements(anchors, predicates, int(math.ceil(radius_m)))
        for item in local_items:
            tags = item.get("tags") or {}
            active_category = next((value for key, value in predicates
                                    if tags.get(key) == value), "")
            disused_category = next((value for key, value in predicates
                                     if tags.get(f"disused:{key}") == value), "")
            if not predicates:
                active_category = str(tags.get("amenity", "")).strip()
                disused_category = str(tags.get("disused:amenity", "")).strip()
            category = active_category or disused_category
            if not category:
                continue
            feature_name = str(tags.get("name", "")).strip()
            if exclude_anchor and anchor_name and feature_name.casefold() == anchor_name.strip().casefold():
                excluded_anchor_features.append({
                    "type": item.get("type"), "id": item.get("id"), "name": feature_name,
                    "reason": "The OSM feature name matches the named radius-query anchor.",
                })
                continue
            point = (float(item["lat"]), float(item["lon"]))
            measured = [(anchor, _distance_m(*anchor, *point)) for anchor in anchors]
            measured = [(anchor, distance) for anchor, distance in measured if distance <= radius_m]
            if not measured:
                continue
            bound_source = None
            if source_records is not None:
                candidates = source_by_name.get(str(tags.get("name", "")).strip().casefold(), [])
                candidates = [(record, _distance_m(*point, record["lat"], record["lon"]))
                              for record in candidates]
                candidates = [(record, separation) for record, separation in candidates if separation <= 25]
                if not candidates:
                    excluded.add((item.get("type"), item.get("id")))
                    continue
                bound_source, _ = min(candidates, key=lambda pair: pair[1])
            anchor, distance = min(measured, key=lambda pair: pair[1])
            found[(category, str(item["type"]), str(item["id"]))] = {
                "category": category,
                "category_status": "active" if active_category else "disused",
                "source_record": bound_source,
                "anchor": {"lat": float(anchor[0]), "lon": float(anchor[1])},
                "feature": {"type": item["type"], "id": item["id"],
                            "version": item.get("version"), "timestamp": item.get("timestamp"),
                            "name": tags.get("name"), "lat": point[0], "lon": point[1], "tags": tags},
                "distance_m": round(distance, 2),
                "evidence_source": "local Illinois OSM PBF snapshot",
            }
        features = sorted(found.values(), key=lambda item: (item["category"], item["distance_m"],
                                                             str(item["feature"]["id"])))
        categories = sorted({item["category"] for item in features})
        return {
            "status": "verified" if features else "no_match",
            "source": "local Illinois OSM PBF feature index",
            "attribution": "© OpenStreetMap contributors",
            "radius_m": float(radius_m), "distance_method": "Haversine great-circle distance",
            "snapshot_timestamp": None,
            "source_binding": "exact_name_and_25m_coordinate_match" if source_records is not None else "local_map_only",
            "outside_source_features_rejected": len(excluded),
            "anchors": [{"lat": float(lat), "lon": float(lon)} for lat, lon in anchors],
            "categories": categories, "features": features, "errors": [],
            "excluded_anchor_features": excluded_anchor_features,
            "local_snapshot_path": local_index,
            "local_snapshot_file_mtime_utc": _local_index_metadata(local_index).get("source_file_mtime_utc"),
            "fallback_used": False,
            "limitations": ["The regional PBF extract is a static OSM snapshot; the exact replication cutoff is not recorded."] if features else [],
            "request_audit": [{"source": "local_osm_index", "features_in_radius": len(features)}],
        }
    # Batch nearby anchors so a duplicated business name does not issue one
    # public map request per row. Keep batches bounded for Overpass query size.
    for offset in range(0, len(anchors), 25):
        anchor_batch = anchors[offset:offset + 25]
        selectors = "".join(
            f"node(around:{float(radius_m):.3f},{lat:.8f},{lon:.8f})[amenity];"
            f"way(around:{float(radius_m):.3f},{lat:.8f},{lon:.8f})[amenity];"
            f"relation(around:{float(radius_m):.3f},{lat:.8f},{lon:.8f})[amenity];"
            f'node(around:{float(radius_m):.3f},{lat:.8f},{lon:.8f})["disused:amenity"];'
            f'way(around:{float(radius_m):.3f},{lat:.8f},{lon:.8f})["disused:amenity"];'
            f'relation(around:{float(radius_m):.3f},{lat:.8f},{lon:.8f})["disused:amenity"];'
            for lat, lon in anchor_batch
        )
        query = _overpass_header(35) + "(" + selectors + ");out meta center;"
        try:
            payload = _request_overpass_json(query, timeout=45)
            request_audit.append({"anchors": [{"lat": lat, "lon": lon} for lat, lon in anchor_batch],
                                  "endpoint": payload.get("_overpass_endpoint"),
                                  "endpoint_attempts": payload.get("_overpass_failover_attempts", []),
                                  **payload.get("_request_metadata", {})})
            elements = payload.get("elements", [])
            for item in elements:
                tags = item.get("tags") or {}
                active_category = str(tags.get("amenity", "")).strip()
                disused_category = str(tags.get("disused:amenity", "")).strip()
                feature_name = str(tags.get("name", "")).strip()
                if exclude_anchor and anchor_name and feature_name.casefold() == anchor_name.strip().casefold():
                    excluded_anchor_features.append({
                        "type": item.get("type"), "id": item.get("id"), "name": feature_name,
                        "reason": "The OSM feature name matches the named radius-query anchor.",
                    })
                    continue
                category = active_category or disused_category
                if not category:
                    continue
                category_status = "active" if active_category else "disused"
                point = item.get("center") or item
                if point.get("lat") is None or point.get("lon") is None:
                    continue
                candidate_lat, candidate_lon = float(point["lat"]), float(point["lon"])
                measured = [(anchor, _distance_m(anchor[0], anchor[1], candidate_lat, candidate_lon))
                            for anchor in anchor_batch]
                measured = [(anchor, distance) for anchor, distance in measured if distance <= radius_m]
                if not measured:
                    continue
                bound_source = None
                if source_records is not None:
                    candidates = source_by_name.get(str(tags.get("name", "")).strip().casefold(), [])
                    candidates = [(record, _distance_m(candidate_lat, candidate_lon, record["lat"], record["lon"]))
                                  for record in candidates]
                    candidates = [(record, separation) for record, separation in candidates if separation <= 25]
                    if not candidates:
                        excluded.add((item.get("type"), item.get("id")))
                        continue
                    bound_source, _ = min(candidates, key=lambda pair: pair[1])
                anchor, distance = min(measured, key=lambda pair: pair[1])
                key = (category, str(item.get("type", "")), str(item.get("id", "")))
                found[key] = {
                    "category": category, "category_status": category_status,
                    "source_record": bound_source,
                    "anchor": {"lat": float(anchor[0]), "lon": float(anchor[1])},
                    "feature": {"type": item.get("type"), "id": item.get("id"),
                                "version": item.get("version"), "timestamp": item.get("timestamp"),
                                "name": tags.get("name"), "lat": float(point["lat"]),
                                "lon": float(point["lon"]), "tags": tags},
                    "distance_m": round(distance, 2),
                }
        except Exception as exc:
            errors.append(f"anchor batch {offset // 25 + 1}: {type(exc).__name__}: {exc}")
            request_audit.append({"anchors": [{"lat": lat, "lon": lon} for lat, lon in anchor_batch],
                                  "attempts": getattr(exc, "request_attempts", []),
                                  "endpoint_attempts": getattr(exc, "overpass_endpoint_attempts", []),
                                  "status": "failed"})
    features = sorted(found.values(), key=lambda item: (item["category"], item["distance_m"],
                                                         str(item["feature"]["id"])))
    fallback_errors = []
    fallback_audit = []
    used_map_fallback = False
    # Overpass may be unavailable even when the official OSM API is reachable.
    # Query only requested category tags in bounded map windows, then apply the
    # requested circle with measured Haversine distance. Never treat an empty
    # successful Overpass answer as a network failure.
    if errors and predicates:
        try:
            map_items = _map_elements(anchors, predicates, int(math.ceil(radius_m)))
            used_map_fallback = True
            for item in map_items:
                tags = item.get("tags") or {}
                active_category = next((value for key, value in predicates
                                        if tags.get(key) == value), "")
                disused_category = next((value for key, value in predicates
                                         if tags.get(f"disused:{key}") == value), "")
                category = active_category or disused_category
                if not category or item.get("lat") is None or item.get("lon") is None:
                    continue
                point = (float(item["lat"]), float(item["lon"]))
                measured = [(anchor, _distance_m(*anchor, *point)) for anchor in anchors]
                measured = [(anchor, distance) for anchor, distance in measured if distance <= radius_m]
                if not measured:
                    continue
                anchor, distance = min(measured, key=lambda pair: pair[1])
                feature_type = item.get("type")
                feature_id = item.get("id")
                key = (category, str(feature_type), str(feature_id))
                found[key] = {
                    "category": category,
                    "category_status": "active" if active_category else "disused",
                    "source_record": None,
                    "anchor": {"lat": float(anchor[0]), "lon": float(anchor[1])},
                    "feature": {"type": feature_type, "id": feature_id,
                                "version": None, "timestamp": None,
                                "name": tags.get("name"), "lat": point[0], "lon": point[1],
                                "tags": tags},
                    "distance_m": round(distance, 2),
                    "evidence_source": "OpenStreetMap official map API current tags",
                }
            fallback_audit.append({"endpoint": f"{OSM_API_URL}/map",
                                   "anchors_queried": len(anchors),
                                   "features_within_radius": sum(1 for item in found.values()
                                                                  if item.get("evidence_source"))})
        except Exception as exc:
            fallback_errors.append(f"OSM map API fallback: {type(exc).__name__}: {exc}")
            fallback_audit.append({"endpoint": f"{OSM_API_URL}/map", "status": "failed"})
    features = sorted(found.values(), key=lambda item: (item["category"], item["distance_m"],
                                                         str(item["feature"]["id"])))
    categories = sorted({item["category"] for item in features})
    effective_errors = [] if used_map_fallback else errors
    if errors and not used_map_fallback:
        effective_errors = [*errors, *fallback_errors]
    return {
        "status": "verified" if features and not effective_errors else ("incomplete" if effective_errors else "no_match"),
        "source": ("OpenStreetMap official map API current amenity features (Overpass fallback)"
                   if used_map_fallback else
                   ("OpenStreetMap Overpass API historical amenity features" if _snapshot_timestamp()
                    else "OpenStreetMap Overpass API live amenity features")),
        "attribution": "© OpenStreetMap contributors",
        "radius_m": float(radius_m), "distance_method": "Haversine great-circle distance",
        "snapshot_timestamp": _snapshot_timestamp(),
        "source_binding": "exact_name_and_25m_coordinate_match" if source_records is not None else "live_map_only",
        "outside_source_features_rejected": len(excluded),
        "anchors": [{"lat": float(lat), "lon": float(lon)} for lat, lon in anchors],
        "categories": categories, "features": features, "errors": effective_errors,
        "primary_source_errors": errors, "fallback_used": used_map_fallback,
        "limitations": (["Fallback uses current OSM tags; the local CSV snapshot date is unknown and may differ."]
                        if used_map_fallback else []),
        "fallback_request_audit": fallback_audit, "request_audit": request_audit,
    }


def _nearest_local_category_matches(payload: dict, anchors: list[tuple[float, float]],
                                    categories: list[tuple[str, tuple[str, str]]],
                                    direction: str, ranking_metric: str,
                                    limit_per_anchor: int = 10) -> tuple[list[dict], list[dict]]:
    """Rank a complete local category snapshot and retain bounded top-k evidence per anchor."""
    import numpy as np

    candidates = []
    for item in payload.get("elements", []):
        tags = item.get("tags") or {}
        observed = [(key, value) for _, (key, value) in categories if tags.get(key) == value]
        if not observed:
            continue
        point = item.get("center") or item
        if point.get("lat") is None or point.get("lon") is None:
            continue
        lat, lon = float(point["lat"]), float(point["lon"])
        key, value = observed[0]
        candidates.append({"item": item, "tags": tags, "lat": lat, "lon": lon,
                           "category_key": key, "category_value": value,
                           "name": str(tags.get("name") or "")})
    if not candidates:
        return [], []

    lats = np.radians(np.asarray([row["lat"] for row in candidates], dtype=np.float64))
    lons = np.radians(np.asarray([row["lon"] for row in candidates], dtype=np.float64))
    named_mask = np.asarray([bool(row["name"].strip()) for row in candidates], dtype=bool)
    match_rows, unnamed_evidence = [], []
    earth_radius = 6_371_008.8
    for anchor_lat, anchor_lon in anchors:
        anchor_lat_r, anchor_lon_r = math.radians(float(anchor_lat)), math.radians(float(anchor_lon))
        dlat, dlon = lats - anchor_lat_r, lons - anchor_lon_r
        if ranking_metric == "euclidean_degrees":
            scores = np.hypot(np.degrees(dlat), np.degrees(dlon))
        else:
            haversine_a = (np.sin(dlat / 2.0) ** 2 + math.cos(anchor_lat_r) * np.cos(lats)
                           * np.sin(dlon / 2.0) ** 2)
            scores = 2.0 * earth_radius * np.arcsin(np.sqrt(np.minimum(1.0, haversine_a)))
        direction_mask = np.ones(len(candidates), dtype=bool)
        if direction == "east":
            direction_mask &= np.degrees(lons) > float(anchor_lon)
        elif direction == "west":
            direction_mask &= np.degrees(lons) < float(anchor_lon)
        elif direction == "north":
            direction_mask &= np.degrees(lats) > float(anchor_lat)
        elif direction == "south":
            direction_mask &= np.degrees(lats) < float(anchor_lat)
        named_indices = np.flatnonzero(direction_mask & named_mask)
        all_indices = np.flatnonzero(direction_mask)
        selected_indices = named_indices if len(named_indices) else all_indices
        if not len(selected_indices):
            continue
        ordered_indices = sorted(
            (int(index) for index in selected_indices),
            key=lambda index: (float(scores[index]), candidates[index]["name"].casefold(),
                               str(candidates[index]["item"].get("id"))),
        )[:limit_per_anchor]
        for rank, selected in enumerate(ordered_indices, start=1):
            row = candidates[selected]
            item = row["item"]
            distance_m = float(scores[selected]) if ranking_metric == "haversine_m" else _distance_m(
                float(anchor_lat), float(anchor_lon), row["lat"], row["lon"])
            match_rows.append({
                "anchor": {"lat": float(anchor_lat), "lon": float(anchor_lon)},
                "candidate_name": row["name"], "category": row["category_value"],
                "category_tag": {"key": row["category_key"], "value": row["category_value"]},
                "feature": {"type": item.get("type"), "id": item.get("id"),
                            "version": item.get("version"), "timestamp": item.get("timestamp"),
                            "lat": row["lat"], "lon": row["lon"], "tags": row["tags"]},
                "candidate_coordinates": {"lat": row["lat"], "lon": row["lon"]},
                "source_record": None,
                "distance_m": round(distance_m, 2),
                "distance_degrees": math.hypot(row["lat"] - float(anchor_lat), row["lon"] - float(anchor_lon)),
                "direction_predicate": direction or "none", "rank_for_anchor": rank,
                "ranking_metric": ranking_metric,
            })

        if named_indices.size and all_indices.size > named_indices.size:
            unnamed_indices = np.flatnonzero(direction_mask & ~named_mask)
            if unnamed_indices.size:
                unnamed_index = int(unnamed_indices[np.argmin(scores[unnamed_indices])])
                unnamed = candidates[unnamed_index]
                unnamed_evidence.append({
                    "anchor": {"lat": float(anchor_lat), "lon": float(anchor_lon)},
                    "nearest_unnamed_feature": {
                        "candidate_name": "", "category": unnamed["category_value"],
                        "category_tag": {"key": unnamed["category_key"], "value": unnamed["category_value"]},
                        "feature": {"type": unnamed["item"].get("type"), "id": unnamed["item"].get("id"),
                                    "lat": unnamed["lat"], "lon": unnamed["lon"], "tags": unnamed["tags"]},
                        "distance_m": round(float(scores[unnamed_index]), 2),
                    },
                })
    return match_rows, unnamed_evidence


def nearest_category_features(question: str, anchors: list[tuple[float, float]],
                              radius_m: float | None = None, source_records: list[dict] | None = None) -> dict:
    """Search tagged map features directly, so sparse categories aren't lost
    behind a fixed top-N list of unclassified entities.
    """
    categories = _category_terms(question)
    local_index = _local_osm_index_path()
    requested_radius_m = radius_m
    if radius_m is None:
        # A nearest query over the regional snapshot must rank the whole
        # snapshot; a fixed 50 km window can silently exclude the true nearest
        # tagged feature. The large local query radius is only an R-tree window
        # covering the complete globe, then distance is ranked from observed
        # features. Live Overpass remains bounded by its supported query scope.
        radius_m = 20_000_000 if local_index else 200_000
    if not categories or not anchors or not 0 < float(radius_m) <= 20_000_000:
        return {"status": "not_applicable", "matches": [], "errors": []}
    direction = extract_direction_predicate(question) or ""
    matches, errors, unnamed_feature_evidence = [], [], []
    request_audit = []
    source_by_name = {}
    if source_records is not None:
        for row in source_records:
            source_by_name.setdefault(row["name"].strip().casefold(), []).append(row)
    rejected_outside_source = set()
    tag_filters = []
    for key, value in dict.fromkeys(predicate for _, predicate in categories):
        tag_filters.extend((f"node(around:{radius_m:.1f},{{lat}},{{lon}})[{key}={value}];",
                            f"way(around:{radius_m:.1f},{{lat}},{{lon}})[{key}={value}];",
                            f"relation(around:{radius_m:.1f},{{lat}},{{lon}})[{key}={value}];"))
    center_lat, center_lon = anchors[0]
    envelope_radius = radius_m + max(_distance_m(center_lat, center_lon, lat, lon) for lat, lon in anchors)
    map_fallback_radius_m = None
    if envelope_radius <= 200_000:
        # One enclosing circle covers all requested circles by triangle inequality.
        # Actual anchor coordinates, direction predicates and ranking stay separate.
        clauses = "".join(
            f'{kind}(around:{envelope_radius:.1f},{center_lat:.8f},{center_lon:.8f})[{key}={value}];'
            for key, value in dict.fromkeys(predicate for _, predicate in categories)
            for kind in ("node", "way", "relation"))
    else:
        clauses = "".join(pattern.format(lat=f"{lat:.8f}", lon=f"{lon:.8f}")
                          for lat, lon in anchors for pattern in tag_filters)
    if local_index:
        shared_payload = {"elements": _local_map_elements(
            [(center_lat, center_lon)], list(dict.fromkeys(predicate for _, predicate in categories)),
            int(math.ceil(envelope_radius))), "_local_snapshot": True}
        shared_error = None
    else:
        shared_query = _overpass_header(45) + f"({clauses});out meta center;"
        try:
            overpass_timeout = float(os.getenv("CITY_OVERPASS_TIMEOUT_SECONDS", "55"))
            if not 1 <= overpass_timeout <= 120:
                raise ValueError("CITY_OVERPASS_TIMEOUT_SECONDS must be between 1 and 120.")
            shared_payload = _request_overpass_json(shared_query, timeout=overpass_timeout)
            shared_error = None
        except Exception as exc:
            shared_payload, shared_error = None, exc
            # Overpass can be unavailable while the official OSM map endpoint
            # still serves bounded windows. Search up to 10 km around each
            # anchor; if a nearer tagged feature is found there, it is a valid
            # nearest result. Missing anchors remain incomplete when the full
            # requested radius is wider than this fallback window.
            try:
                map_fallback_radius_m = min(int(math.ceil(radius_m)), 10_000)
                map_items = _map_elements(
                    anchors,
                    list(dict.fromkeys(predicate for _, predicate in categories)),
                    map_fallback_radius_m,
                )
                shared_payload = {
                    "elements": map_items,
                    "_map_fallback": True,
                    "_map_fallback_radius_m": map_fallback_radius_m,
                    "_overpass_error": f"{type(exc).__name__}: {exc}",
                }
                shared_error = None
            except Exception as map_exc:
                request_audit.append({
                    "source": "overpass_then_osm_map",
                    "overpass_error": f"{type(exc).__name__}: {exc}",
                    "map_error": f"{type(map_exc).__name__}: {map_exc}",
                    "status": "failed",
                })
    if local_index and requested_radius_m is None and source_records is None:
        ranking_metric = os.getenv("CITY_SPATIAL_DISTANCE_METRIC", "haversine_m").strip()
        if ranking_metric not in {"euclidean_degrees", "haversine_m"}:
            raise ValueError(f"Unsupported configured spatial ranking metric: {ranking_metric!r}.")
        top_k = int(os.getenv("CITY_OSM_CATEGORY_TOP_K", "10"))
        if not 1 <= top_k <= 100:
            raise ValueError("CITY_OSM_CATEGORY_TOP_K must be between 1 and 100.")
        matches, unnamed_feature_evidence = _nearest_local_category_matches(
            shared_payload or {}, anchors, categories, direction, ranking_metric, top_k)
        winner_matches = [item for item in matches
                          if item.get("rank_for_anchor") == 1 and item.get("candidate_name")]
        unique_winner_names = list(dict.fromkeys(item["candidate_name"] for item in winner_matches))
        matched_anchor_keys = {(item["anchor"]["lat"], item["anchor"]["lon"]) for item in matches}
        status = ("verified" if matches and len(matched_anchor_keys) == len(anchors)
                  else "incomplete" if matches else "no_match")
        consensus_answer = (
            unique_winner_names[0]
            if status == "verified" and len(winner_matches) == len(anchors)
            and len(unique_winner_names) == 1 else None
        )
        return {
            "status": status,
            "source": "local Illinois OSM PBF snapshot tagged features",
            "attribution": "© OpenStreetMap contributors",
            "search_radius_m": None,
            "ranking_metric": ranking_metric,
            "direction_predicate": direction or None,
            "requested_categories": [{"label": label, "tag": {"key": key, "value": value}}
                                     for label, (key, value) in categories],
            "anchor_count": len(anchors), "matches": matches,
            "per_anchor_winners": winner_matches,
            "answer": consensus_answer,
            "consensus_rule": "the rank-1 named candidate is identical for every resolved anchor",
            "limit_per_anchor": top_k,
            "unnamed_feature_evidence": unnamed_feature_evidence,
            "requested_radius_m": None,
            "map_request_count": 0,
            "source_binding": "local_snapshot",
            "source_record_count": None,
            "snapshot_timestamp": _snapshot_timestamp(),
            "local_snapshot_path": local_index,
            "outside_source_features_rejected": 0,
            "errors": [],
            "request_audit": [{"anchor": {"lat": lat, "lon": lon}, "source": "local_osm_index"}
                              for lat, lon in anchors],
            "coverage_note": "All tagged features in the configured local OSM snapshot were searched; there is no added radius cutoff.",
        }
    for anchor_lat, anchor_lon in anchors:
        try:
            if shared_error is not None:
                raise shared_error
            payload = shared_payload
            request_audit.append({"anchor": {"lat": anchor_lat, "lon": anchor_lon},
                                  "source": ("local_osm_index" if payload.get("_local_snapshot") else
                                             "osm_map_fallback" if payload.get("_map_fallback") else "overpass"),
                                  "overpass_error": payload.get("_overpass_error"),
                                  "map_fallback_radius_m": payload.get("_map_fallback_radius_m"),
                                  "endpoint": payload.get("_overpass_endpoint"),
                                  "endpoint_attempts": payload.get("_overpass_failover_attempts", []),
                                  **payload.get("_request_metadata", {})})
            per_anchor = []
            for item in payload.get("elements", []):
                tags = item.get("tags") or {}
                observed = [(key, value) for _, (key, value) in categories
                            if tags.get(key) == value]
                if not observed:
                    continue
                point = item.get("center") or item
                if point.get("lat") is None or point.get("lon") is None:
                    continue
                lat, lon = float(point["lat"]), float(point["lon"])
                feature_lat, feature_lon = lat, lon
                bound_source = None
                if source_records is not None:
                    candidates = source_by_name.get(str(tags.get("name", "")).strip().casefold(), [])
                    candidates = [(row, _distance_m(lat, lon, row["lat"], row["lon"])) for row in candidates]
                    candidates = [(row, separation) for row, separation in candidates if separation <= 25]
                    if not candidates:
                        rejected_outside_source.add((str(item.get("type")), str(item.get("id"))))
                        continue
                    bound_source, separation = min(candidates, key=lambda pair: pair[1])
                    lat, lon = bound_source["lat"], bound_source["lon"]
                delta_lat, delta_lon = lat - float(anchor_lat), lon - float(anchor_lon)
                if ((direction == "east" and delta_lon <= 0) or
                    (direction == "west" and delta_lon >= 0) or
                    (direction == "north" and delta_lat <= 0) or
                    (direction == "south" and delta_lat >= 0)):
                    continue
                distance = _distance_m(float(anchor_lat), float(anchor_lon), lat, lon)
                if distance > radius_m:
                    continue
                distance_degrees = math.hypot(lat - float(anchor_lat), lon - float(anchor_lon))
                key, value = observed[0]
                per_anchor.append({
                    "anchor": {"lat": float(anchor_lat), "lon": float(anchor_lon)},
                    "candidate_name": tags.get("name") or "",
                    "category": value, "category_tag": {"key": key, "value": value},
                    "feature": {"type": item.get("type"), "id": item.get("id"),
                                "version": item.get("version"), "timestamp": item.get("timestamp"),
                                "lat": feature_lat, "lon": feature_lon, "tags": tags},
                    "candidate_coordinates": {"lat": lat, "lon": lon},
                    "source_record": bound_source,
                    "distance_m": round(distance, 2),
                    "distance_degrees": distance_degrees,
                    "direction_predicate": direction or "none",
                })
            ranking_metric = os.getenv("CITY_SPATIAL_DISTANCE_METRIC", "haversine_m").strip()
            if ranking_metric not in {"euclidean_degrees", "haversine_m"}:
                raise ValueError(f"Unsupported configured spatial ranking metric: {ranking_metric!r}.")
            per_anchor.sort(key=lambda row: (row["distance_degrees"] if ranking_metric == "euclidean_degrees"
                                             else row["distance_m"], row["candidate_name"].casefold(),
                                             str(row["feature"]["id"])))
            unnamed = [row for row in per_anchor if not (row.get("candidate_name") or "").strip()]
            if unnamed:
                unnamed_feature_evidence.append({
                    "anchor": {"lat": float(anchor_lat), "lon": float(anchor_lon)},
                    "nearest_unnamed_feature": unnamed[0],
                })
            named = [row for row in per_anchor if (row.get("candidate_name") or "").strip()]
            # These queries ask for an entity name. A nearer unnamed OSM object
            # is retained as evidence, but cannot stand in for a named answer.
            per_anchor = named or per_anchor
            if per_anchor:
                per_anchor[0]["rank_for_anchor"] = 1
                per_anchor[0]["ranking_metric"] = ranking_metric
                matches.append(per_anchor[0])
        except Exception as exc:
            errors.append(f"anchor ({anchor_lat}, {anchor_lon}): {type(exc).__name__}: {exc}")
            request_audit.append({"anchor": {"lat": anchor_lat, "lon": anchor_lon},
                                  "attempts": getattr(exc, "request_attempts", []), "status": "failed"})
    if (map_fallback_radius_m is not None and map_fallback_radius_m < radius_m
            and len(matches) < len(anchors)):
        errors.append(
            f"Overpass was unavailable; OSM /map searched only {map_fallback_radius_m} metres "
            "around each anchor and did not find a category match for every anchor. "
            "Unmatched anchors remain unresolved because a wider search was not completed."
        )
    names = [item["candidate_name"] for item in matches if item["candidate_name"]]
    unique_names = list(dict.fromkeys(names))
    status = ("verified" if matches and len(matches) == len(anchors) and not errors
              else "incomplete" if errors or matches else "no_match")
    answer = unique_names[0] if status == "verified" and len(unique_names) == 1 else None
    return {
        "status": status, "source": ("local Illinois OSM PBF snapshot tagged features" if local_index else
            "OpenStreetMap official map API current tagged features (Overpass fallback)"
            if shared_payload and shared_payload.get("_map_fallback") else
            "OpenStreetMap Overpass API historical tagged features" if _snapshot_timestamp()
            else "OpenStreetMap Overpass API live tagged features"),
        "attribution": "© OpenStreetMap contributors",
        "search_radius_m": (None if local_index and requested_radius_m is None else float(radius_m)),
        "ranking_metric": os.getenv("CITY_SPATIAL_DISTANCE_METRIC", "haversine_m").strip(),
        "direction_predicate": direction or None, "requested_categories": [
            {"label": label, "tag": {"key": key, "value": value}}
            for label, (key, value) in categories],
        "anchor_count": len(anchors), "matches": matches, "answer": answer,
        "unnamed_feature_evidence": unnamed_feature_evidence,
        "requested_radius_m": requested_radius_m,
        "map_request_count": 0 if local_index else 1,
        "source_binding": ("exact_name_and_25m_coordinate_match" if source_records is not None
                           else "local_snapshot" if local_index else "live_map_only"),
        "source_record_count": len(source_records) if source_records is not None else None,
        "snapshot_timestamp": _snapshot_timestamp(),
        "local_snapshot_path": local_index,
        "outside_source_features_rejected": len(rejected_outside_source),
        "errors": errors, "request_audit": request_audit,
        "coverage_note": ("All tagged features in the configured local OSM snapshot were searched; there is no added radius cutoff."
                          if local_index and requested_radius_m is None else
                          f"OSM /map searched a complete {map_fallback_radius_m:g}-metre window around each anchor."
                          if map_fallback_radius_m is not None and map_fallback_radius_m >= radius_m else
                          f"OSM /map searched {map_fallback_radius_m:g} metres around each anchor; unmatched anchors remain incomplete."
                          if map_fallback_radius_m is not None else
                          f"Only tagged features inside {radius_m:g} metres of each anchor were searched."),
    }


def source_named_category_candidates(question: str, anchors: list[tuple[float, float]],
                                     source_records: list[dict], *, limit_per_anchor: int = 2) -> dict:
    """Rank original source points whose exact names have consistent OSM categories.

    This supplements a current-map search when the original point snapshot and
    current OSM snapshot differ. It does not claim that an OSM object is the
    same physical entity as a source row: category evidence is exact-name-wide,
    and the original row supplies only the candidate coordinate. No distance
    cutoff is added; results are ranked independently for every anchor.
    """
    categories = _category_terms(question)
    local_index = _local_osm_index_path()
    if not categories or not anchors or not source_records or not local_index:
        return {"status": "not_applicable", "matches": [], "errors": [],
                "reason": "Exact-name category enrichment requires category terms, anchors, source points, and a local OSM index."}
    import sqlite3

    requested = {predicate for _, predicate in categories}
    observed_by_name: dict[str, set[tuple[str, str]]] = {}
    evidence_by_name: dict[str, list[dict]] = {}
    connection = sqlite3.connect(f"file:{local_index}?mode=ro", uri=True, timeout=20)
    try:
        for name, raw_tags in connection.execute(
                "SELECT name, tags_json FROM features WHERE name IS NOT NULL AND name != ''"):
            tags = json.loads(raw_tags)
            key = _candidate_name_key(name)
            for predicate in requested:
                tag, value = predicate
                if tags.get(tag) == value:
                    observed_by_name.setdefault(key, set()).add(predicate)
                    rows = evidence_by_name.setdefault(key, [])
                    if len(rows) < 3:
                        rows.append({"name": name, "tag": {"key": tag, "value": value}})
    finally:
        connection.close()

    # Only transfer a category when the exact name has one unambiguous
    # requested category in the map snapshot.
    category_by_name = {name: next(iter(predicates)) for name, predicates in observed_by_name.items()
                        if len(predicates) == 1}
    direction = extract_direction_predicate(question) or ""
    candidates_by_name: dict[str, dict] = {}
    for row in source_records:
        name = str(row.get("name") or "").strip()
        key = _candidate_name_key(name)
        predicate = category_by_name.get(key)
        if not name or predicate is None:
            continue
        existing = candidates_by_name.get(key)
        item = {"candidate_name": name, "category_tag": {"key": predicate[0], "value": predicate[1]},
                "candidate_coordinates": {"lat": float(row["lat"]), "lon": float(row["lon"])},
                "source_record": {"source_file": row.get("source_file"),
                                  "source_sha256": row.get("source_sha256")},
                "category_evidence": evidence_by_name.get(key, []),
                "category_binding": "uniform_exact_name_category_in_local_osm_snapshot"}
        if existing is None:
            candidates_by_name[key] = {"name": name, "rows": [item]}
        else:
            existing["rows"].append(item)

    matches = []
    for anchor_lat, anchor_lon in anchors:
        per_anchor = []
        for item in candidates_by_name.values():
            for candidate in item["rows"]:
                point = candidate["candidate_coordinates"]
                lat, lon = point["lat"], point["lon"]
                if ((direction == "east" and lon <= anchor_lon) or
                    (direction == "west" and lon >= anchor_lon) or
                    (direction == "north" and lat <= anchor_lat) or
                    (direction == "south" and lat >= anchor_lat)):
                    continue
                distance = _distance_m(anchor_lat, anchor_lon, lat, lon)
                per_anchor.append({"anchor": {"lat": float(anchor_lat), "lon": float(anchor_lon)},
                                   **candidate, "distance_m": round(distance, 2),
                                   "ranking_metric": "haversine_m"})
        per_anchor.sort(key=lambda item: (item["distance_m"], item["candidate_name"].casefold()))
        for rank, item in enumerate(per_anchor[:limit_per_anchor], start=1):
            item["rank_for_anchor"] = rank
            item["ranked_candidate_count"] = len(per_anchor)
            matches.append(item)
    return {"status": "supplemental", "source": "original entity coordinates ranked with exact-name OSM category evidence",
            "category_binding": "uniform_exact_name_category_in_local_osm_snapshot",
            "identity_binding": "not_established_between_source_row_and_osm_object",
            "search_radius_m": None, "ranking_metric": "haversine_m",
            "anchor_count": len(anchors), "candidate_name_count": len(candidates_by_name),
            "limit_per_anchor": limit_per_anchor, "matches": matches,
            "errors": [],
            "limitations": ["Candidate category is transferred by exact name only when requested OSM category evidence is uniform.",
                            "This does not establish that a historical source point and a current OSM object are the same physical entity.",
                            "No distance threshold is applied; the list is ranked and capped per anchor."]}


def _coordinate_value(row: dict, prefix: str, axis: str):
    aliases = {
        ("anchor", "lat"): ("anchor_lat", "anchor_latitude"),
        ("anchor", "lon"): ("anchor_lon", "anchor_long", "anchor_lng", "anchor_longitude"),
        ("candidate", "lat"): ("candidate_lat", "candidate_latitude", "cand_lat"),
        ("candidate", "lon"): ("candidate_lon", "candidate_long", "candidate_lng", "candidate_longitude",
                                  "cand_lon", "cand_long", "cand_lng"),
    }
    # LLM-generated SQL often emits either ``candidate_lat`` or the equally
    # clear alias ``candidate Lat``. Normalize separators so both forms feed
    # the same spatial verifier.
    casefolded = {re.sub(r"[^a-z0-9]+", "_", str(key).casefold()).strip("_"): value
                  for key, value in row.items()}
    for field in aliases[(prefix, axis)]:
        value = casefolded.get(re.sub(r"[^a-z0-9]+", "_", field.casefold()).strip("_"))
        if value not in (None, ""):
            return value
    return None


def _normalize_candidate_rows(rows: list[dict]) -> list[dict] | None:
    normalized = []
    for source_order, row in enumerate(rows):
        casefolded = {re.sub(r"[^a-z0-9]+", "_", str(key).casefold()).strip("_"): value
                      for key, value in row.items()}
        name = casefolded.get("candidate_name") or casefolded.get("name")
        anchor_lat = _coordinate_value(row, "anchor", "lat")
        anchor_lon = _coordinate_value(row, "anchor", "lon")
        candidate_lat = _coordinate_value(row, "candidate", "lat")
        candidate_lon = _coordinate_value(row, "candidate", "lon")
        if not name or any(value is None for value in (anchor_lat, anchor_lon, candidate_lat, candidate_lon)):
            return None
        distance_fields = ("distance", "distance_degrees", "approx_distance", "distance_m",
                           "haversine_m", "haversine_distance_m", "distance_meters", "distance_deg")
        distance_field = next((key for key in distance_fields if key in casefolded), None)
        distance = None
        if distance_field is not None:
            try:
                distance = float(casefolded[distance_field])
            except (TypeError, ValueError):
                pass
        normalized.append({**row, "candidate_name": str(name), "anchor_lat": anchor_lat,
                           "anchor_long": anchor_lon, "candidate_lat": candidate_lat,
                           "candidate_long": candidate_lon, "source_result_order": source_order,
                           "source_distance": distance, "source_distance_field": distance_field})
    return normalized


def has_ranked_candidate_coordinates(rows: list[dict]) -> bool:
    return bool(rows) and _normalize_candidate_rows(rows) is not None


def _local_osm_index_path() -> str | None:
    path = os.getenv("CITY_OSM_LOCAL_DB", "").strip()
    if not path or not os.path.isfile(path):
        return None
    snapshot_region = os.getenv("CITY_OSM_LOCAL_DB_REGION", "").strip().casefold()
    if snapshot_region:
        try:
            from ..llm_mode import DATASET_REGION
            request_region = str(DATASET_REGION.get() or "").strip().casefold()
        except Exception:
            request_region = ""
        snapshot_label = snapshot_region.split(",", 1)[0].strip()
        if not request_region or (snapshot_label and snapshot_label not in request_region):
            return None
    return path


def _local_index_metadata(db_path: str) -> dict[str, str]:
    import sqlite3

    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=15)
    try:
        return dict(connection.execute("SELECT key, value FROM metadata"))
    finally:
        connection.close()


def _local_map_elements(anchors: list[tuple[float, float]], predicates: list[tuple[str, str]] | None,
                        radius_m: int, candidate_names: list[str] | None = None) -> list[dict]:
    """Query the downloaded regional OSM snapshot without network access."""
    import sqlite3

    db_path = _local_osm_index_path()
    if not db_path:
        return []
    wanted_tags = {f"{key}={value}" for key, value in predicates or []}
    wanted_tags.update(f"disused:{key}={value}" for key, value in predicates or [])
    wanted_names = {_candidate_name_key(name) for name in candidate_names or [] if str(name).strip()}
    postgis_dsn = os.getenv("CITY_OSM_POSTGIS_DSN", "").strip()
    if postgis_dsn:
        from .osm_postgis import nearby_features

        metadata = _local_index_metadata(db_path)
        return nearby_features(
            postgis_dsn, anchors, radius_m, wanted_tags, wanted_names,
            metadata.get("source_file_mtime_utc"), _candidate_name_key,
        )
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=15)
    elements = {}
    try:
        metadata = dict(connection.execute("SELECT key, value FROM metadata"))
        source_timestamp = metadata.get("source_file_mtime_utc")
        if not source_timestamp and metadata.get("source_pbf"):
            source_path = Path(__file__).resolve().parents[5] / metadata["source_pbf"]
            if source_path.is_file():
                source_timestamp = datetime.fromtimestamp(
                    source_path.stat().st_mtime, timezone.utc).isoformat()
        for lat, lon in anchors:
            lat_delta = radius_m / 111_320.0
            lon_delta = radius_m / max(1.0, 111_320.0 * math.cos(math.radians(lat)))
            bottom, top = lat - lat_delta, lat + lat_delta
            left, right = lon - lon_delta, lon + lon_delta
            sql = (
                "SELECT f.osm_type, f.osm_id, f.name, f.lat, f.lon, f.version, f.timestamp, f.tags_json "
                "FROM feature_spatial s JOIN features f USING(feature_key) "
                "WHERE s.min_lat<=? AND s.max_lat>=? AND s.min_lon<=? AND s.max_lon>=?"
            )
            params: list[object] = [top, bottom, right, left]
            # A nearest query uses a wide R-tree envelope to avoid inventing a
            # radius. Filter the requested OSM tags inside SQLite before
            # materializing rows; parsing every feature's JSON in Python for
            # each planner branch made one Illinois category lookup take
            # minutes. Preserve the broader path when callers also request
            # candidate-name matching, since that path intentionally unions
            # name matches with tag matches.
            if predicates and not wanted_names:
                tag_terms = []
                for key, value in predicates:
                    for actual_key in (key, f"disused:{key}"):
                        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", actual_key):
                            path = "$." + actual_key
                        else:
                            path = '$.' + '"' + actual_key.replace('"', '\\"') + '"'
                        tag_terms.append("json_extract(f.tags_json, ?) = ?")
                        params.extend((path, value))
                if tag_terms:
                    sql += " AND (" + " OR ".join(tag_terms) + ")"
            rows = connection.execute(sql, params).fetchall()
            for osm_type, osm_id, name, feature_lat, feature_lon, version, timestamp, raw_tags in rows:
                tags = json.loads(raw_tags)
                category_match = any(tags.get(key) == value or tags.get(f"disused:{key}") == value
                                     for key, value in predicates or [])
                if not predicates:
                    category_match = bool(tags.get("amenity") or tags.get("disused:amenity"))
                name_match = bool(wanted_names and _candidate_name_key(name or "") in wanted_names)
                if not (category_match or name_match):
                    continue
                key = (str(osm_type), int(osm_id))
                elements[key] = {
                    "type": osm_type, "id": int(osm_id), "lat": float(feature_lat),
                    "lon": float(feature_lon), "version": int(version) if version is not None else None,
                    "timestamp": timestamp, "name": name, "tags": tags,
                    "_local_snapshot_timestamp": source_timestamp,
                    "_evidence_source": "local Illinois OSM PBF snapshot",
                }
    finally:
        connection.close()
    return list(elements.values())


def _map_elements(anchors: list[tuple[float, float]], predicates: list[tuple[str, str]],
                  radius_m: int, candidate_names: list[str] | None = None) -> list[dict]:
    """Read compact local OSM map windows through the official API.

    Overpass is intentionally not required. Only nearby current OSM objects
    that carry the requested category (or its disused:* form) need a history
    lookup, which bounds both network traffic and the evidence scope.
    """
    local_path = _local_osm_index_path()
    if local_path:
        return _local_map_elements(anchors, predicates, radius_m, candidate_names)
    # The official OSM /map API is for small editable-map windows, not a
    # substitute for a regional Overpass query. Avoid submitting overlarge
    # bounding boxes (which the API rejects) or presenting a smaller window as
    # complete evidence.
    if radius_m > 10_000:
        raise ValueError(
            f"OSM /map fallback supports bounded windows up to 10000 m; "
            f"the requested complete search radius is {radius_m} m."
        )
    wanted_tags = {f"{key}={value}" for key, value in predicates}
    wanted_tags.update(f"disused:{key}={value}" for key, value in predicates)
    wanted_names = {_candidate_name_key(name) for name in candidate_names or [] if str(name).strip()}
    elements = {}
    for lat, lon in anchors:
        lat_delta = radius_m / 111_320.0
        lon_delta = radius_m / max(1.0, 111_320.0 * math.cos(math.radians(lat)))
        left, bottom = lon - lon_delta, lat - lat_delta
        right, top = lon + lon_delta, lat + lat_delta
        url = f"{OSM_API_URL}/map?bbox={left:.7f},{bottom:.7f},{right:.7f},{top:.7f}"
        root = ET.fromstring(_request_text(url, timeout=35))
        node_coords = {}
        for node in root.findall("node"):
            if node.get("lat") is not None and node.get("lon") is not None:
                node_coords[node.get("id")] = (float(node.get("lat")), float(node.get("lon")))
            tags = {tag.get("k", ""): tag.get("v", "") for tag in node.findall("tag")}
            category_match = any(f"{key}={value}" in wanted_tags for key, value in tags.items())
            candidate_name_match = bool(wanted_names and _candidate_name_key(tags.get("name", "")) in wanted_names)
            if category_match or candidate_name_match:
                elements[("node", int(node.get("id")))] = {
                    "type": "node", "id": int(node.get("id")),
                    "lat": float(node.get("lat")), "lon": float(node.get("lon")), "tags": tags,
                }
        for way in root.findall("way"):
            tags = {tag.get("k", ""): tag.get("v", "") for tag in way.findall("tag")}
            category_match = any(f"{key}={value}" in wanted_tags for key, value in tags.items())
            candidate_name_match = bool(wanted_names and _candidate_name_key(tags.get("name", "")) in wanted_names)
            if not (category_match or candidate_name_match):
                continue
            coords = [node_coords[ref.get("ref")] for ref in way.findall("nd")
                      if ref.get("ref") in node_coords]
            if not coords:
                continue
            elements[("way", int(way.get("id")))] = {
                "type": "way", "id": int(way.get("id")),
                "lat": sum(point[0] for point in coords) / len(coords),
                "lon": sum(point[1] for point in coords) / len(coords), "tags": tags,
            }
    return list(elements.values())


@lru_cache(maxsize=512)
def _history(kind: str, osm_id: int) -> tuple[dict, ...]:
    if kind not in {"node", "way", "relation"} or not isinstance(osm_id, int):
        raise ValueError("Invalid OpenStreetMap object reference.")
    response = _request_json(f"{OSM_API_URL}/{kind}/{osm_id}/history.json", timeout=20)
    return tuple(response.get("elements", []))


def _candidate_name_key(value: str) -> str:
    import unicodedata
    value = unicodedata.normalize("NFKC", str(value)).casefold()
    value = value.replace("’", "'").replace("‘", "'").replace("`", "'")
    return " ".join(re.findall(r"[a-z0-9]+", value))


def _candidate_name_match_keys(value: str) -> set[str]:
    """Return conservative spelling aliases for exact venue-name matching."""
    key = _candidate_name_key(value)
    aliases = {key} if key else set()
    # Ampersands and the word "and" are commonly interchanged in business
    # names (for example, "Bavette's Bar & Boeuf" vs. "Bavette's Bar and
    # Boeuf"). Keep the original key and add this single explicit alias so
    # exact entity resolution does not need a slow LLM call for punctuation.
    without_conjunction = " ".join(token for token in key.split() if token != "and")
    if without_conjunction:
        aliases.add(without_conjunction)
    # OSM names often append a literal venue-type descriptor that the train
    # POI name omits ("Amaya Restaurant" vs "Amaya"). Strip only trailing
    # generic type tokens, retaining the original key so distinct brands are
    # never merged by a lossy interior-token normalization.
    tokens = key.split()
    generic_suffixes = {"restaurant", "restaurants", "cafe", "cafes", "bar", "bars",
                        "pub", "pubs", "hotel", "hotels", "shop", "shops", "store", "stores"}
    while len(tokens) > 1 and tokens[-1] in generic_suffixes:
        tokens.pop()
        aliases.add(" ".join(tokens))
    return aliases


def _anchor_name_keys(value: str) -> set[str]:
    """Normalize common road abbreviations for exact geocoder-name matching."""
    tokens = _candidate_name_key(value).split()
    replacements = {"n": "north", "s": "south", "e": "east", "w": "west",
                    "st": "street", "rd": "road", "ave": "avenue", "blvd": "boulevard",
                    "ln": "lane", "dr": "drive", "hwy": "highway", "pkwy": "parkway"}
    expanded = [replacements.get(token, token) for token in tokens]
    return {" ".join(tokens), " ".join(expanded)}


def verify_ranked_candidates(question: str, rows: list[dict], *,
                             radius_m: int = 200, match_tolerance_m: float | None = None,
                             llm_client=None) -> dict:
    """Verify category tags and associate OSM objects with source rows.

    The query's own radius limits the geographic search. OSM-to-CSV identity
    association uses exact names when unambiguous, then a constrained model
    judgment over names, tags, coordinates and measured distances. Distances
    are evidence in that judgment and are never an identity cutoff.
    """
    categories = _category_terms(question)
    if not categories:
        return {"status": "not_applicable", "reason": "No supported explicit category was found."}
    rows = _normalize_candidate_rows(rows)
    if not rows:
        return {"status": "incomplete", "reason": "Ranked rows lack anchor/candidate coordinates and names."}

    radius_match = re.search(r"\bwithin\s+(\d+(?:\.\d+)?)\s*(?:m|meters?|metres?)\b", question, re.I)
    search_radius = float(radius_match.group(1)) if radius_match else float(radius_m)
    anchors = sorted({(float(row["anchor_lat"]), float(row["anchor_long"])) for row in rows})
    # Planner SQL commonly names the configured great-circle metric
    # ``haversine_m``. If a producer omits a recognized distance projection,
    # derive it from the returned coordinate tuples so explicit query radii
    # still bound both candidate validation and the model context.
    for row in rows:
        row["osm_radius_distance_m"] = _distance_m(
            float(row["anchor_lat"]), float(row["anchor_long"]),
            float(row["candidate_lat"]), float(row["candidate_long"]),
        )
        if row.get("source_distance") is None and os.getenv(
                "CITY_SPATIAL_DISTANCE_METRIC", "haversine_m").strip() == "haversine_m":
            row["source_distance"] = row["osm_radius_distance_m"]
            row["source_distance_field"] = "computed_haversine_m_from_returned_coordinates"
    rows = [row for row in rows if row["osm_radius_distance_m"] <= search_radius]
    if not rows:
        return {
            "status": "no_match", "requested_categories": [
                {"label": label, "tag": {"key": key, "value": value}}
                for label, (key, value) in categories],
            "source": "OpenStreetMap local category snapshot",
            "anchor_count": len(anchors), "osm_objects_checked": 0,
            "history_versions_checked": 0, "matches": [], "errors": [],
            "search_radius_m": search_radius,
            "limitations": [f"No coordinate-source candidate falls within {search_radius:g} metres."],
        }
    predicates = list(dict.fromkeys(predicate for _, predicate in categories))
    try:
        elements = _map_elements(anchors, predicates, search_radius,
                                 candidate_names=[row["candidate_name"] for row in rows])
    except Exception as exc:
        return {
            "status": "incomplete",
            "requested_categories": [{"label": label, "tag": {"key": key, "value": value}}
                                      for label, (key, value) in categories],
            "source": "OpenStreetMap official map API and object history",
            "anchor_count": len(anchors), "osm_objects_checked": 0,
            "history_versions_checked": 0, "matches": [],
            "errors": [f"OSM map lookup failed: {type(exc).__name__}: {exc}"],
            "limitations": ["No category was inferred because the OSM lookup did not complete."],
        }

    unique = {}
    for item in elements:
        if item.get("type") not in {"node", "way", "relation"} or item.get("id") is None:
            continue
        if item.get("lat") is None or item.get("lon") is None:
            continue
        point = (float(item["lat"]), float(item["lon"]))
        distances = {anchor: _distance_m(*anchor, *point) for anchor in anchors}
        if not any(distance <= search_radius for distance in distances.values()):
            continue
        key = (str(item["type"]), int(item["id"]))
        unique[key] = {**item, "_anchor_distances": distances}

    def get_versions(item):
        if item.get("_local_snapshot_timestamp"):
            return item, ({"version": item.get("version"),
                           "timestamp": item.get("timestamp"),
                           "tags": item.get("tags") or {}},)
        return item, _history(str(item["type"]), int(item["id"]))

    histories, errors = {}, []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(get_versions, item) for item in unique.values()]
        for future in as_completed(futures):
            try:
                item, versions = future.result()
                histories[(str(item["type"]), int(item["id"]))] = versions
            except Exception as exc:
                errors.append(f"OSM history lookup failed: {type(exc).__name__}: {exc}")

    tagged_objects = {}
    for object_key, item in unique.items():
        versions = histories.get(object_key, ())
        matching_versions = []
        for version in versions:
            tags = version.get("tags") or {}
            for category, (tag_key, tag_value) in categories:
                active = tags.get(tag_key) == tag_value
                disused = tags.get(f"disused:{tag_key}") == tag_value
                if active or disused:
                    matching_versions.append({
                        "version": version.get("version"),
                        "timestamp": version.get("timestamp"),
                        "lifecycle_status": "active" if active else "disused",
                        "tag": {"key": tag_key if active else f"disused:{tag_key}", "value": tag_value},
                        "tags": tags,
                        "category": category,
                    })
        if matching_versions:
            latest = max(versions, key=lambda version: version.get("version", 0), default={})
            tags = latest.get("tags") or item.get("tags") or {}
            name = str(tags.get("name") or (matching_versions[-1].get("tags") or {}).get("name") or "").strip()
            tagged_objects[object_key] = {
                "object": item, "name": name,
                "categories": sorted({version["category"] for version in matching_versions}),
                "matching_versions": matching_versions,
                "latest_tags": tags,
            }

    # Build identity associations independently for each source anchor. Exact,
    # normalized names are decisive when unique. All remaining candidates are
    # offered to the model with measured distances as evidence, with no cutoff.
    associations = []
    association_reviews = []
    for anchor in anchors:
        anchor_rows = [row for row in rows
                       if (float(row["anchor_lat"]), float(row["anchor_long"])) == anchor
                       and (not isinstance(row.get("source_distance"), (int, float))
                            or float(row["source_distance"]) <= search_radius)]
        anchor_objects = [(key, value) for key, value in tagged_objects.items()
                          if value["object"]["_anchor_distances"].get(anchor, float("inf")) <= search_radius]
        exact = []
        ambiguous_rows, ambiguous_objects = [], []
        for row in anchor_rows:
            candidate_keys = _candidate_name_match_keys(row["candidate_name"])
            matches = [(key, value) for key, value in anchor_objects
                       if candidate_keys & _candidate_name_match_keys(value["name"])]
            if len(matches) == 1:
                exact.append((row, matches[0][0], matches[0][1]))
            else:
                ambiguous_rows.append(row)
                ambiguous_objects.extend(matches)
        associations.extend(exact)
        if llm_client is None or not ambiguous_rows or not anchor_objects:
            continue

        # The final TourismQA ranker can only return source-corpus entities.
        # Do not send every nearby OSM feature to an LLM to associate unrelated
        # businesses by proximity. Keep only name-supported identity pairs;
        # exact normalized names were already accepted above.
        import difflib
        generic_name_tokens = {
            "the", "restaurant", "restaurants", "cafe", "bar", "pub", "hotel",
            "ltd", "limited", "inc", "llc", "co", "company", "shop", "shops",
        }

        def plausible_name_variant(left: str, right: str) -> bool:
            left_key, right_key = _candidate_name_key(left), _candidate_name_key(right)
            if not left_key or not right_key:
                return False
            if left_key == right_key or left_key in right_key or right_key in left_key:
                return True
            if difflib.SequenceMatcher(None, left_key, right_key).ratio() >= 0.72:
                return True
            left_tokens = set(left_key.split()) - generic_name_tokens
            right_tokens = set(right_key.split()) - generic_name_tokens
            return bool(left_tokens and right_tokens and left_tokens.intersection(right_tokens))

        supported_pairs = [
            (row, key, value)
            for row in ambiguous_rows
            for key, value in anchor_objects
            if plausible_name_variant(row["candidate_name"], value["name"])
        ]
        if not supported_pairs:
            association_reviews.append({
                "anchor": {"lat": anchor[0], "lon": anchor[1]},
                "method": "skipped_without_name_supported_identity_pair",
                "candidate_count": len(ambiguous_rows),
                "osm_feature_count": len(anchor_objects),
                "selected_associations": 0,
                "reason": "Nearby map features had no plausible venue-name correspondence; distance alone is not identity evidence.",
            })
            continue
        supported_rows = {id(row) for row, _, _ in supported_pairs}
        supported_objects = {key for _, key, _ in supported_pairs}
        ambiguous_rows = [row for row in ambiguous_rows if id(row) in supported_rows]
        anchor_objects = [(key, value) for key, value in anchor_objects if key in supported_objects]

        import json as _json
        from ..llm_mode import invoke_llm
        row_ids = {id(row): f"candidate_{index}" for index, row in enumerate(ambiguous_rows)}
        object_ids = {key: f"{key[0]}/{key[1]}" for key, _ in anchor_objects}
        candidates = [{
            "candidate_id": row_ids[id(row)], "name": row["candidate_name"],
            "coordinates": {"lat": row["candidate_lat"], "lon": row["candidate_long"]},
            "distance_from_anchor_m": round(row["osm_radius_distance_m"], 2),
        } for row in ambiguous_rows]
        osm_features = []
        for key, value in anchor_objects:
            point = value["object"]
            nearest_candidate_rows = sorted((
                round(_distance_m(float(row["candidate_lat"]), float(row["candidate_long"]),
                                  float(point["lat"]), float(point["lon"])), 2),
                row_ids[id(row)],
            ) for row in ambiguous_rows)[:3]
            osm_features.append({
                "object_ref": object_ids[key], "name": value["name"],
                "category_tags": [{"category": version["category"], "tag": version["tag"],
                                   "lifecycle_status": version["lifecycle_status"]}
                                  for version in value["matching_versions"]],
                "coordinates": {"lat": point["lat"], "lon": point["lon"]},
                "distance_from_anchor_m": point["_anchor_distances"].get(anchor),
                "nearest_source_candidates": [
                    {"candidate_id": candidate_id, "distance_m": distance}
                    for distance, candidate_id in nearest_candidate_rows
                ],
            })
        schema = {"type": "object", "properties": {
            "associations": {"type": "array", "items": {"type": "object", "properties": {
                "candidate_id": {"type": "string"}, "object_ref": {"type": "string"}},
                "required": ["candidate_id", "object_ref"], "additionalProperties": False}},
            "reason": {"type": "string"}}, "required": ["associations", "reason"],
            "additionalProperties": False}
        prompt = (
            "Associate OSM category-tagged features with rows from the coordinate source, if the evidence supports "
            "the identity. This is an entity-resolution judgment, not a proximity filter. Consider names, venue-name "
            "variants, OSM tags, coordinates, and measured distances together. Distance is evidence only: there is "
            "no fixed metre cutoff. Do not match two businesses merely because they are close, and do not reject a "
            "plausible same-venue name variant solely because coordinates differ. Select only candidate_id and "
            "object_ref values present in the supplied lists; leave uncertain pairs out. OSM supplies category tags; "
            "do not infer a category from candidate names. Return JSON only.\n"
            f"Question: {question}\nAnchor coordinates: {_json.dumps({'lat':anchor[0],'lon':anchor[1]})}\n"
            f"Source candidates: {_json.dumps(candidates,ensure_ascii=False)}\n"
            f"OSM features: {_json.dumps(osm_features,ensure_ascii=False)}"
        )
        response = invoke_llm(llm_client, prompt, max_tokens=2400, response_format={
            "type": "json_schema", "json_schema": {"name": "ranked_osm_entity_associations",
                "strict": True, "schema": schema}})
        if (getattr(response, "response_metadata", {}) or {}).get("finish_reason") == "length":
            raise ValueError("Ranked OSM association prompt reached its token limit.")
        decision = _json.loads(response.content)
        row_by_id = {row_ids[id(row)]: row for row in ambiguous_rows}
        object_by_id = {object_ids[key]: (key, value) for key, value in anchor_objects}
        # An OSM feature already bound by a unique exact name cannot also be
        # assigned by a proximity-led LLM judgment to a different source row.
        # This prevents one physical venue from becoming several CSV entities.
        claimed_objects = {object_key for _, object_key, _ in exact}
        accepted = []
        rejected_invalid_references = 0
        for pair in decision["associations"]:
            candidate_id, object_ref = pair["candidate_id"], pair["object_ref"]
            if candidate_id not in row_by_id or object_ref not in object_by_id:
                rejected_invalid_references += 1
                continue
            row, (key, value) = row_by_id[candidate_id], object_by_id[object_ref]
            if key in claimed_objects:
                continue
            claimed_objects.add(key)
            accepted.append((row, key, value))
        associations.extend(accepted)
        association_reviews.append({"anchor": {"lat": anchor[0], "lon": anchor[1]},
            "method": "prompt_judgment_using_names_tags_coordinates_and_distances",
            "candidate_count": len(candidates), "osm_feature_count": len(osm_features),
            "selected_associations": len(accepted),
            "rejected_invalid_references": rejected_invalid_references,
            "reason": str(decision.get("reason", ""))})
        if rejected_invalid_references:
            errors.append(f"OSM association model returned {rejected_invalid_references} unknown candidate/object reference(s); they were ignored.")

    grouped = {}
    for row, object_key, value in associations:
        item = value["object"]
        versions = value["matching_versions"]
        name = value["name"] or str(row["candidate_name"])
        category = versions[-1]["category"]
        anchor = {"lat": float(row["anchor_lat"]), "lon": float(row["anchor_long"])}
        candidate_coordinates = {"lat": float(row["candidate_lat"]), "lon": float(row["candidate_long"])}
        separation = _distance_m(float(item["lat"]), float(item["lon"]),
                                 candidate_coordinates["lat"], candidate_coordinates["lon"])
        match_key = (anchor["lat"], anchor["lon"], name.casefold(),
                     candidate_coordinates["lat"], candidate_coordinates["lon"], object_key)
        grouped.setdefault(match_key, {
            "anchor": anchor, "candidate_name": str(row["candidate_name"]),
            "candidate_coordinates": candidate_coordinates,
            "distance_from_osm_feature_m": round(separation, 2),
            "distance_from_anchor_m": round(_distance_m(anchor["lat"], anchor["lon"],
                                                        candidate_coordinates["lat"], candidate_coordinates["lon"]), 2),
            "source_result_order": row["source_result_order"],
            "source_distance": row["source_distance"],
            "source_distance_field": row["source_distance_field"],
            "category": category,
            "osm_object": {"type": object_key[0], "id": object_key[1],
                           "url": f"https://www.openstreetmap.org/{object_key[0]}/{object_key[1]}",
                           "history_url": f"https://api.openstreetmap.org/api/0.6/{object_key[0]}/{object_key[1]}/history.json"},
            "history_versions": versions,
        })

    evidence = list(grouped.values())
    evidence.sort(key=lambda item: (item["anchor"]["lat"], item["anchor"]["lon"],
                                    item["source_distance"] if item["source_distance"] is not None
                                    else item["source_result_order"]))
    rank_by_anchor = {}
    for match in evidence:
        anchor_key = (match["anchor"]["lat"], match["anchor"]["lon"])
        rank_by_anchor[anchor_key] = rank_by_anchor.get(anchor_key, 0) + 1
        match["category_rank_for_anchor"] = rank_by_anchor[anchor_key]
        match["history_versions"].sort(key=lambda item: item.get("timestamp") or "")
        match["historically_active_category"] = any(v["lifecycle_status"] == "active"
                                                     for v in match["history_versions"])
        history = histories.get((match["osm_object"]["type"], match["osm_object"]["id"]), ())
        latest = max(history, key=lambda version: version.get("version", 0), default={})
        latest_tags = latest.get("tags") or {}
        match["currently_active_category"] = any(latest_tags.get(key) == value
                                                   for key, value in predicates)

    local_snapshot = bool(_local_osm_index_path())
    limitations = [
        "The local source snapshot date is unknown; OSM version timestamps are reported from object history.",
        "Candidate identity association used names, tags, coordinates and measured distances without a fixed co-location cutoff.",
    ]
    if local_snapshot:
        limitations = [
            "Category tags come from the local Illinois OSM PBF extract; full object history is not included.",
            "The source CSV snapshot date is unknown, so its labels may differ from the OSM extract.",
            "Candidate identity association used names, tags, coordinates and measured distances without a fixed co-location cutoff.",
        ]
    else:
        limitations.insert(0, "OSM historical tags are independent metadata evidence and are not part of the local CSV snapshot.")
    return {
        "status": "verified" if evidence else ("incomplete" if errors else "no_match"),
        "requested_categories": [{"label": label, "tag": {"key": key, "value": value}}
                                  for label, (key, value) in categories],
        "source": "local Illinois OSM PBF snapshot" if local_snapshot else "OpenStreetMap object history",
        "api_base_url": None if local_snapshot else OSM_API_URL,
        "attribution": "© OpenStreetMap contributors", "anchor_count": len(anchors),
        "anchors": [{"lat": lat, "lon": lon} for lat, lon in anchors],
        "radius_m": search_radius,
        "ranking_basis": "source_SQL_distance (or source row order); OSM distance is identity evidence only",
        "osm_objects_checked": len(histories), "history_versions_checked": sum(map(len, histories.values())),
        "association_reviews": association_reviews, "matches": evidence, "errors": errors,
        "local_snapshot_path": _local_osm_index_path() if local_snapshot else None,
        "limitations": limitations,
    }
