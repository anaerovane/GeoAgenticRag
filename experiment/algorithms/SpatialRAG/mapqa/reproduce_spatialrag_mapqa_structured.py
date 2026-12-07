#!/usr/bin/env python3
"""Evaluate a structured, OSM-enriched Spatial-RAG MapQA adaptation.

This is a separate experimental method from the upstream text-only baseline.
It uses only public question text and the input mention coordinates shipped in
MapQA test records at inference time. Positive contexts are read after retrieval
and used only for scoring. OSM tags come from an independent Geofabrik extract.
"""
from __future__ import annotations

import sys as _qtroute_bootstrap_sys
from pathlib import Path as _qtroute_bootstrap_path
for _qtroute_root in _qtroute_bootstrap_path(__file__).resolve().parents:
    if ((_qtroute_root / "algorithms" / "api_support.py").is_file()
            and (_qtroute_root / "scoring" / "scoring_api_client.py").is_file()):
        _qtroute_bootstrap_sys.path.insert(0, str(_qtroute_root))
        _qtroute_bootstrap_sys.path.insert(0, str(_qtroute_root / "algorithms"))
        break

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
import uuid
from functools import lru_cache
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = (Path(__file__).resolve().parents[3] / 'method/SpatialRAG/mapqa/reproduce_spatialrag_mapqa_structured.py').parent
MAPQA = ROOT / "sources/mapqa/upstream"
REPO = ROOT / "references/AdnanSattar_Spatial-RAG"
API = REPO / "api"
sys.path.insert(0, str(API))

TAG_KEYS = {
    "amenity", "shop", "tourism", "leisure", "healthcare", "office", "craft",
    "public_transport", "railway", "historic", "sport", "school", "club",
    "emergency", "military", "natural", "waterway", "man_made", "building",
}
MERCATOR_R = 6378137.0
MERCATOR_LIMIT = 20037508.342789244
RADIUS_RE = re.compile(
    r"\bwithin\s+(\d+(?:\.\d+)?)\s*(m|meter|meters|metre|metres|km|kilometer|kilometers|mile|miles)\b",
    re.I,
)
DIRECTION_RE = re.compile(r"\b(north|south|east|west)(?:[- ]?(east|west))?\b", re.I)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def normalize(text: str) -> str:
    return "".join(ch for ch in str(text).casefold() if ch.isalnum())


def normalize_mapqa_coord(a: float, b: float) -> tuple[float, float, str] | None:
    """Return (longitude, latitude, detected CRS) for MapQA's mixed arrays."""
    a, b = float(a), float(b)
    # Prefer Illinois bounds before generic WGS84 checks: reversed values such
    # as (-87.89, 41.97) are numerically valid lat/lon but geographically wrong.
    if 36.0 <= a <= 43.5 and -92.5 <= b <= -86.5:
        return b, a, "EPSG:4326"
    if 36.0 <= b <= 43.5 and -92.5 <= a <= -86.5:
        return a, b, "EPSG:4326_swapped"
    if -90 <= a <= 90 and -180 <= b <= 180:
        return b, a, "EPSG:4326"
    if -90 <= b <= 90 and -180 <= a <= 180:
        return a, b, "EPSG:4326_swapped"
    if abs(a) <= MERCATOR_LIMIT and abs(b) <= MERCATOR_LIMIT:
        # The Illinois source's projected coordinates are stored y,x in lat/lng.
        if a >= 0 > b:
            y, x = a, b
        elif b >= 0 > a:
            y, x = b, a
        else:
            return None
        lon = math.degrees(x / MERCATOR_R)
        lat = math.degrees(2 * math.atan(math.exp(y / MERCATOR_R)) - math.pi / 2)
        if -90 <= lat <= 90 and -180 <= lon <= 180:
            return lon, lat, "EPSG:3857_swapped"
    return None


def load_source_rows(dataset: str) -> list[dict]:
    files = sorted((MAPQA / "retrieval/illinois/test").glob("test_*.json"))
    rows = []
    for path in files:
        if dataset == "ame" and path.name != "test_il_dpr_cased_amenities_around_specific.json":
            continue
        source_rows = json.loads(path.read_text(encoding="utf-8"))
        for row in source_rows:
            coords = []
            for lat, lon in zip(row.get("lat", []), row.get("lng", [])):
                result = normalize_mapqa_coord(lat, lon)
                if result:
                    coords.append({"lon": result[0], "lat": result[1], "crs": result[2]})
            rows.append({
                "case": f"{path.stem}_{row['id']}",
                "question_id": str(row["id"]),
                "source_file": str(path.relative_to(ROOT)),
                "question": row["question"],
                "input_coords": coords,
            })
    return rows


def find_category(question: str, taxonomy: set[str]) -> tuple[str | None, list[str]]:
    text = " " + re.sub(r"[^a-z0-9]+", " ", question.casefold().replace("_", " ")).strip() + " "
    matches: list[tuple[int, str]] = []
    for raw in taxonomy:
        for part in raw.split(";"):
            words = re.sub(r"[^a-z0-9]+", " ", part.casefold().replace("_", " ")).strip()
            if not words or len(words) < 3:
                continue
            candidates = {words}
            last = words.split()[-1]
            if not last.endswith("s"):
                candidates.add(" ".join(words.split()[:-1] + [last + "s"]))
            for candidate in candidates:
                if f" {candidate} " in text:
                    matches.append((len(candidate), part.casefold().strip()))
    if not matches:
        return None, []
    longest = max(x[0] for x in matches)
    category = sorted({x[1] for x in matches if x[0] == longest})[0]
    if category in {"amenity", "amenities", "facility", "facilities"}:
        return None, []
    aliases = {category}
    if category == "bar":
        aliases.add("pub")
    if category == "prep_school":
        aliases.update({"preparatory", "preparatory_school"})
    return category, sorted(aliases)


def parse_radius(question: str, default_m: float = 1000.0) -> tuple[float, str]:
    match = RADIUS_RE.search(question)
    if not match:
        return default_m, "default"
    value = float(match.group(1))
    unit = match.group(2).casefold()
    scale = 1000.0 if unit.startswith("k") else (1609.344 if unit.startswith("mile") else 1.0)
    return value * scale, "explicit"


def parse_relation(question: str, source_file: str) -> str:
    q = question.casefold()
    if "compare_closer" in source_file or re.search(r"\bwhich is closer\b|\bcloser to\b", q):
        return "compare_closer"
    if "direction_nearest" in source_file or DIRECTION_RE.search(q):
        return "direction_nearest"
    if "nearest_amenity" in source_file or re.search(r"\b(nearest|closest)\b", q):
        return "nearest"
    if "amenities_around" in source_file or "within" in q or re.search(r"\b(near|around|neighbor)\w*\b", q):
        return "radius"
    return "at_location"


def direction_words(question: str) -> set[str]:
    match = DIRECTION_RE.search(question)
    if not match:
        return set()
    first, second = match.groups()
    result = {first.casefold()}
    if second:
        result.add(second.casefold())
    return result


def category_values(category: str | None, aliases: list[str]) -> list[str] | None:
    if not category:
        return None
    values = {x.casefold() for x in aliases}
    if category in {"bar", "pub"}:
        values.update({"bar", "pub"})
    return sorted(values)


def osm_entity_point(obj) -> tuple[float, float] | None:
    try:
        if hasattr(obj, "location") and obj.location.valid():
            return float(obj.location.lon), float(obj.location.lat)
        if hasattr(obj, "nodes"):
            from shapely.geometry import LineString, Polygon
            points = [(float(n.lon), float(n.lat)) for n in obj.nodes if n.location.valid()]
            if not points:
                return None
            if len(points) >= 4 and points[0] == points[-1]:
                geom = Polygon(points)
                if geom.is_valid and not geom.is_empty:
                    c = geom.representative_point()
                    return float(c.x), float(c.y)
            c = LineString(points).centroid
            return float(c.x), float(c.y)
    except Exception:
        return None
    return None


class OsmFeatureCollector:
    def __init__(self):
        from osmium import SimpleHandler

        class Handler(SimpleHandler):
            def __init__(self, outer):
                super().__init__()
                self.outer = outer

            def node(self, obj): self.outer.add(obj, "node")
            def way(self, obj): self.outer.add(obj, "way")

        self.features: dict[str, list[dict]] = defaultdict(list)
        self.count = 0
        self.handler_type = Handler

    def add(self, obj, kind: str):
        tags = {str(t.k): str(t.v) for t in obj.tags}
        name = tags.get("name") or tags.get("official_name") or tags.get("short_name")
        if not name or not any(key in tags for key in TAG_KEYS):
            return
        point = osm_entity_point(obj)
        if not point:
            return
        values = sorted({v.casefold().strip() for k, v in tags.items() if k in TAG_KEYS and v.strip()})
        if not values:
            return
        key = normalize(name)
        if not key:
            return
        self.features[key].append({"name": name, "lon": point[0], "lat": point[1],
                                   "tags": {k: tags[k] for k in TAG_KEYS if k in tags},
                                   "category_values": values, "osm_type": kind,
                                   "osm_id": int(obj.id)})
        self.count += 1


def haversine_m(lon1, lat1, lon2, lat2):
    rad = math.pi / 180.0
    dlat = (lat2 - lat1) * rad
    dlon = (lon2 - lon1) * rad
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1 * rad) * math.cos(lat2 * rad) * math.sin(dlon / 2) ** 2
    return 6371008.8 * 2 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def build_tag_rows(pbf_path: Path, output_path: Path, max_match_m: float = 150.0):
    import osmium

    source = MAPQA / "llm/illinois_test/entities.csv"
    with source.open(encoding="utf-8-sig", newline="") as f:
        candidates = list(csv.DictReader(f))
    collector = OsmFeatureCollector()
    handler = collector.handler_type(collector)
    handler.apply_file(str(pbf_path), locations=True, idx="flex_mem")
    stats = {"candidate_count": len(candidates), "tagged_objects": collector.count,
             "matched_candidates": 0, "unmatched_candidates": 0,
             "max_match_m": max_match_m, "osm_sha256": sha256(pbf_path)}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as out:
        for source_row, row in enumerate(candidates, 1):
            title = (row.get("Name") or "").strip()
            lat, lon = float(row["Lat"]), float(row["Long"])
            opts = collector.features.get(normalize(title), [])
            best, best_m = None, float("inf")
            for feat in opts:
                dist = haversine_m(lon, lat, feat["lon"], feat["lat"])
                if dist < best_m:
                    best, best_m = feat, dist
            record = {"source_row": source_row, "title": title, "lat": lat, "lon": lon,
                      "osm_match": None}
            if best is not None and best_m <= max_match_m:
                stats["matched_candidates"] += 1
                record["osm_match"] = {"distance_m": round(best_m, 3), "name": best["name"],
                                       "osm_type": best["osm_type"], "osm_id": best["osm_id"],
                                       "tags": best["tags"], "category_values": best["category_values"]}
            else:
                stats["unmatched_candidates"] += 1
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
    stats["coverage"] = stats["matched_candidates"] / max(stats["candidate_count"], 1)
    return stats


def install_tag_index(jsonl_path: Path):
    import psycopg2
    from psycopg2.extras import execute_values

    conn = psycopg2.connect(host=os.getenv("DATABASE_HOST", "127.0.0.1"),
                            port=int(os.getenv("DATABASE_PORT", "5432")),
                            database=os.getenv("DATABASE_NAME", "spatialrag"),
                            user=os.getenv("DATABASE_USER", "spatialrag"),
                            password=os.getenv("DATABASE_PASSWORD", "spatialrag"))
    table = "mapqa_osm_entity_tags_20261124"
    try:
        with conn, conn.cursor() as cur:
            cur.execute(f"CREATE TABLE IF NOT EXISTS {table} (source_row INTEGER PRIMARY KEY, title TEXT NOT NULL, category_values TEXT[] NOT NULL, tags JSONB NOT NULL, osm_type TEXT, osm_id BIGINT, match_distance_m DOUBLE PRECISION)")
            cur.execute(f"SELECT COUNT(*) FROM {table}")
            if cur.fetchone()[0]:
                raise RuntimeError(f"Refusing to overwrite non-empty {table}")
            batch = []
            with jsonl_path.open(encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    match = row.get("osm_match") or {}
                    batch.append((row["source_row"], row["title"], match.get("category_values", []),
                                  json.dumps(match.get("tags", {})), match.get("osm_type"),
                                  match.get("osm_id"), match.get("distance_m")))
                    if len(batch) >= 2000:
                        execute_values(cur, f"INSERT INTO {table} VALUES %s", batch,
                                       template="(%s,%s,%s,%s::jsonb,%s,%s,%s)")
                        batch.clear()
            if batch:
                execute_values(cur, f"INSERT INTO {table} VALUES %s", batch,
                               template="(%s,%s,%s,%s::jsonb,%s,%s,%s)")
            cur.execute(f"CREATE INDEX {table}_values_gin ON {table} USING GIN(category_values)")
            cur.execute(f"ANALYZE {table}")
            cur.execute(f"SELECT COUNT(*), COUNT(*) FILTER (WHERE cardinality(category_values)>0) FROM {table}")
            total, tagged = cur.fetchone()
    finally:
        conn.close()
    return {"table": table, "rows": total, "tagged": tagged}


def coords_for_case(case: dict) -> list[tuple[float, float]]:
    return [(float(x["lon"]), float(x["lat"])) for x in case["input_coords"]]


@lru_cache(maxsize=1)
def entity_coordinate_grid() -> dict[tuple[int, int], list[tuple[int, float, float]]]:
    """Index released MapQA entity coordinates so a radius query can omit its anchor row."""
    grid: dict[tuple[int, int], list[tuple[int, float, float]]] = defaultdict(list)
    source = MAPQA / "llm/illinois_test/entities.csv"
    with source.open(encoding="utf-8-sig", newline="") as f:
        for source_row, row in enumerate(csv.DictReader(f), 1):
            lon, lat = float(row["Long"]), float(row["Lat"])
            grid[(round(lon * 100000), round(lat * 100000))].append((source_row, lon, lat))
    return grid


def anchor_entity_source_row(anchor: tuple[float, float] | None) -> int | None:
    """Find the released entity represented by query coordinates, without consulting labels."""
    if not anchor:
        return None
    lon, lat = anchor
    gx, gy = round(lon * 100000), round(lat * 100000)
    matches = []
    grid = entity_coordinate_grid()
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for source_row, entity_lon, entity_lat in grid.get((gx + dx, gy + dy), ()):
                distance = haversine_m(lon, lat, entity_lon, entity_lat)
                if distance <= 1.0:
                    matches.append((distance, source_row))
    return min(matches)[1] if matches else None


def parse_compare_names(question: str) -> tuple[str, list[str]]:
    match = re.search(
        r"(?:closer|nearer)(?:\s+in\s+distance)?\s+to\s+(.+?),\s*(.+?)\s+or\s+(.+?)[?.!]*$",
        question, re.I)
    if not match:
        raise ValueError("Could not parse the two alternatives from compare question")
    return match.group(1).strip(), [match.group(2).strip(), match.group(3).strip()]


def retrieve_case(case: dict, taxonomy: set[str], top_k: int = 50) -> tuple[list[dict], dict]:
    from app.database import db, format_embedding_for_pg
    from app.embeddings import embed_query

    question = case["question"]
    coords = coords_for_case(case)
    relation = parse_relation(question, case["source_file"])
    category, aliases = find_category(question, taxonomy)
    cat_values = category_values(category, aliases)
    radius_m, radius_source = parse_radius(question)
    anchor = coords[0] if coords else None
    anchor_source_row = anchor_entity_source_row(anchor) if relation == "radius" else None
    direction = direction_words(question) if relation == "direction_nearest" else set()
    if relation == "compare_closer":
        if len(coords) < 3:
            return [], {"relation": relation, "category": category, "input_coord_count": len(coords),
                        "error": "compare question needs anchor and two input entity coordinates"}
        _, alternatives = parse_compare_names(question)
        options = []
        for name, point in zip(alternatives, coords[1:3]):
            options.append({"name": name, "lon": point[0], "lat": point[1],
                            "distance_m": round(haversine_m(coords[0][0], coords[0][1], point[0], point[1]), 3)})
        options.sort(key=lambda x: (x["distance_m"], normalize(x["name"])))
        retrieved = [{"title": o["name"], "content": o["name"], "scores": {"semantic": None,
                      "spatial": 1.0 / (1.0 + o["distance_m"] / 1000.0), "hybrid": None},
                      "spatial_distance_m": o["distance_m"], "source": "query_input_entity_coordinate"}
                     for o in options[:top_k]]
        return retrieved, {"relation": relation, "category": category, "category_filter": cat_values,
                           "radius_m": None, "distance_order": True, "decision": "ranked two input alternatives by geodesic distance"}

    embedding = format_embedding_for_pg(embed_query(question))
    params: list = [embedding]
    distance_expr = "NULL::double precision"
    where = []
    if cat_values:
        where.append("t.category_values && %s::text[]")
        params.append(cat_values)
    elif relation != "at_location":
        # Unspecified amenity categories still require an actual OSM feature tag.
        where.append("cardinality(t.category_values) > 0")
    if anchor_source_row is not None:
        # A radius query asks for features around the referenced place. The
        # place at the query origin is not itself a nearby answer candidate.
        where.append("t.source_row <> %s")
    if anchor:
        distance_expr = "ST_Distance(sd.geom::geography, ST_SetSRID(ST_Point(%s,%s),4326)::geography)"
        params.extend([anchor[0], anchor[1]])
        if relation == "radius":
            where.append("ST_DWithin(sd.geom::geography, ST_SetSRID(ST_Point(%s,%s),4326)::geography, %s)")
            params.extend([anchor[0], anchor[1], radius_m])
        elif relation == "at_location":
            where.append("ST_DWithin(sd.geom::geography, ST_SetSRID(ST_Point(%s,%s),4326)::geography, 50)")
            params.extend([anchor[0], anchor[1]])
        if direction:
            # Coordinates are WGS84; direction is evaluated from the input anchor.
            if "north" in direction: where.append("ST_Y(sd.geom) > %s"); params.append(anchor[1])
            if "south" in direction: where.append("ST_Y(sd.geom) < %s"); params.append(anchor[1])
            if "east" in direction: where.append("ST_X(sd.geom) > %s"); params.append(anchor[0])
            if "west" in direction: where.append("ST_X(sd.geom) < %s"); params.append(anchor[0])
    elif relation in {"nearest", "direction_nearest", "radius"}:
        return [], {"relation": relation, "category": category, "input_coord_count": 0,
                    "decision": "missing valid input location coordinate"}
    where_sql = " AND ".join(where)
    score_sql = ("(0.7 * (1.0 - (sd.embedding <=> %s::vector)) + "
                 "0.3 * (1.0 / (1.0 + COALESCE(" + distance_expr + ", 1000000) / 1000.0)))")
    # One vector parameter is used in SELECT score; an identical vector is used in the score expression.
    params = [embedding, embedding, *params[1:]]
    if anchor:
        # distance_expr is evaluated both in SELECT and score; SQL needs two point parameter pairs.
        params.extend([anchor[0], anchor[1]])
    order_by = "hybrid_score DESC, spatial_distance_m ASC NULLS LAST, sd.title"
    if relation in {"nearest", "direction_nearest"}:
        order_by = "spatial_distance_m ASC NULLS LAST, hybrid_score DESC, sd.title"
    sql = f"""
        SELECT sd.id::text, sd.title, sd.content,
               (1.0 - (sd.embedding <=> %s::vector)) AS semantic_score,
               {distance_expr} AS spatial_distance_m,
               {score_sql} AS hybrid_score,
               t.tags AS osm_tags, t.osm_type, t.osm_id, t.match_distance_m
        FROM spatial_docs sd
        JOIN mapqa_osm_entity_tags_20261124 t
          ON t.source_row = (sd.metadata->>'source_row')::INTEGER
        WHERE {where_sql}
        ORDER BY {order_by}
        LIMIT %s
    """
    # Rebuild params in the exact placeholder order in SELECT then WHERE then LIMIT.
    vec = embedding
    query_params = [vec]
    if anchor:
        query_params.extend([anchor[0], anchor[1]])
    query_params.append(vec)
    if anchor:
        query_params.extend([anchor[0], anchor[1]])
    if cat_values:
        query_params.append(cat_values)
    if anchor_source_row is not None:
        query_params.append(anchor_source_row)
    if anchor and relation == "radius":
        query_params.extend([anchor[0], anchor[1], radius_m])
    elif anchor and relation == "at_location":
        query_params.extend([anchor[0], anchor[1]])
    if anchor and direction:
        if "north" in direction: query_params.append(anchor[1])
        if "south" in direction: query_params.append(anchor[1])
        if "east" in direction: query_params.append(anchor[0])
        if "west" in direction: query_params.append(anchor[0])
    query_params.append(top_k)
    rows = db.execute_query(sql, tuple(query_params))
    output = []
    for row in rows:
        d = row.get("spatial_distance_m")
        sem = float(row.get("semantic_score") or 0.0)
        spatial = 1.0 / (1.0 + float(d) / 1000.0) if d is not None else None
        output.append({"id": row["id"], "title": row["title"], "content": row["content"],
                       "scores": {"semantic": round(sem, 6), "spatial": round(spatial, 6) if spatial is not None else None,
                                  "hybrid": round(float(row.get("hybrid_score") or 0.0), 6)},
                       "spatial_distance_m": round(float(d), 3) if d is not None else None,
                       "osm_tags": row.get("osm_tags"), "osm_type": row.get("osm_type"),
                       "osm_id": row.get("osm_id"), "osm_match_distance_m": row.get("match_distance_m")})
    details = {"relation": relation, "category": category, "category_filter": cat_values,
               "radius_m": radius_m if relation == "radius" else None,
               "radius_source": radius_source if relation == "radius" else None,
               "anchor": {"lon": anchor[0], "lat": anchor[1]} if anchor else None,
               "direction": sorted(direction), "decision": "applied available category/spatial constraints, then ranked with BGE similarity and metric spatial score"}
    if anchor_source_row is not None:
        details["excluded_anchor_source_row"] = anchor_source_row
    if not rows:
        details["decision"] = "no candidate matched the real OSM category and spatial constraints"
    return output, details


def run(dataset: str, outdir: Path, top_k: int, resume: bool = False,
        scorer_mode: str = "python", scorer_url: str = "http://127.0.0.1:18090/v1/scorer"):
    from app.database import db

    taxonomy_path = MAPQA / "llm/illinois_test/amenities.csv"
    with taxonomy_path.open(encoding="utf-8-sig", newline="") as f:
        taxonomy = {row[0].strip().casefold() for row in csv.reader(f) if row and row[0].strip()}
    all_rows = load_source_rows(dataset)
    if dataset == "ame":
        # The AME set is the same public 231-question subset used in the prior table.
        public = json.loads((ROOT / "prepared/mapqa_raw_csv_v2/questions.public.json").read_text(encoding="utf-8"))
        ame_ids = {str(int(x["id"].split(":")[-1])) for x in public if x.get("dataset") == "MapQA-AME"}
        all_rows = [x for x in all_rows if x["question_id"] in ame_ids]
        if len(all_rows) != len(ame_ids):
            raise ValueError(f"Expected {len(ame_ids)} AME questions but loaded {len(all_rows)}")
    outdir.mkdir(parents=True, exist_ok=resume)
    case_dir = outdir / "cases"
    case_dir.mkdir(exist_ok=resume)
    results = []
    coord_crs = defaultdict(int)
    for ordinal, case in enumerate(all_rows, 1):
        for c in case["input_coords"]: coord_crs[c["crs"]] += 1
        case_path = case_dir / f"{ordinal:04d}.json"
        if resume and case_path.exists():
            previous = json.loads(case_path.read_text(encoding="utf-8"))
            if previous.get("status") == "ok":
                record = {k: v for k, v in previous.items()
                          if k not in {"metrics", "scoring_only_relevant_names"}}
                results.append(record)
                continue
        started = time.monotonic()
        record = {k: v for k, v in case.items() if not k.startswith("_")}
        try:
            retrieved, decision = retrieve_case(case, taxonomy, top_k)
            record.update(status="ok", retrieved=retrieved, decision=decision)
        except Exception as exc:
            record.update(status="error", error=f"{type(exc).__name__}: {exc}", retrieved=[], decision={})
        record["elapsed_seconds"] = round(time.monotonic() - started, 3)
        case_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        results.append(record)
        if ordinal % 25 == 0 or ordinal == len(all_rows):
            (outdir / "progress.json").write_text(json.dumps({"completed": ordinal, "total": len(all_rows),
                "failed": sum(x["status"] != "ok" for x in results), "coordinate_crs_counts": dict(coord_crs)}, indent=2) + "\n")
            print(json.dumps({"dataset": dataset, "completed": ordinal, "total": len(all_rows),
                              "failed": sum(x["status"] != "ok" for x in results)}), flush=True)

    # Read gold labels only after every query's retrieval output has been saved.
    gold_by_case = {}
    for path in sorted((MAPQA / "retrieval/illinois/test").glob("test_*.json")):
        if dataset == "ame" and path.name != "test_il_dpr_cased_amenities_around_specific.json":
            continue
        for source_row in json.loads(path.read_text(encoding="utf-8")):
            gold_by_case[f"{path.stem}_{source_row['id']}"] = sorted({
                str(x["title"]).strip() for x in source_row.get("positive_ctxs", []) if x.get("title")})
    from reproduce_spatialrag_mapqa import score_row, enrich_retrieval_metrics
    algorithms_root = Path(__file__).resolve().parents[2]
    if str(algorithms_root) not in sys.path:
        sys.path.insert(0, str(algorithms_root))
    from scoring.scoring_api_client import (aggregate_in_process, aggregate_run,
                                    score_in_process, score_one)
    score_call = (score_in_process if scorer_mode == "python"
                  else lambda payload: score_one(scorer_url, payload))
    aggregate_call = (aggregate_in_process if scorer_mode == "python"
                      else lambda payload: aggregate_run(scorer_url, payload))
    dataset_id = "mapqa_il" if dataset == "il" else "mapqa_ame"
    algorithm_name = "SpatialRAG-structured"
    api_rows = []
    legacy_scored_metrics = []
    for i, (case, record) in enumerate(zip(all_rows, results), 1):
        relevant = gold_by_case[case["case"]]
        record["scoring_only_relevant_names"] = relevant
        legacy_metrics = enrich_retrieval_metrics(
            score_row(record["retrieved"], relevant, ks=(1, 5, 10, 50)),
            record["retrieved"], relevant)
        if record.get("status") == "ok":
            question_id = case["case"]
            score_reply = score_call({
                "contract_version": "1.12.0", "algorithm": algorithm_name,
                "dataset": dataset_id, "question_id": question_id,
                "question": case["question"], "gold": relevant,
                "gold_record": {"case": question_id},
                "algorithm_response": {"algorithm": algorithm_name, "status": "ok",
                    "error": None, "result": {"candidates": record["retrieved"]}},
                "source_ref": {"question_set": {"dataset": dataset_id,
                    "question_id": question_id, "question_source": case["source_file"]},
                    "algorithm": {"method": "SpatialRAG structured OSM-enriched MapQA adaptation"}},
                "metric": "mapqa_spatialrag_retrieval",
                "metric_options": {"cutoffs": [1, 5, 10, 50],
                                    "precision10_mode": "returned_count"}})
            if score_reply.get("status") != "scored":
                raise RuntimeError(f"Scoring API could not score {question_id}: {score_reply}")
            api_metrics = score_reply["metrics"]
            for name, expected in legacy_metrics.items():
                actual = api_metrics.get(name)
                if not isinstance(actual, (int, float)) or not math.isclose(
                        float(actual), float(expected), rel_tol=0.0, abs_tol=1e-12):
                    raise RuntimeError(f"Scoring API mismatch for {question_id}/{name}: "
                                       f"api={actual}, retained={expected}")
            record["metrics"] = api_metrics
            record["scoring_api_per_question"] = score_reply
            api_rows.append({"algorithm": algorithm_name, "dataset": dataset_id,
                             "scoring_response": score_reply})
            legacy_scored_metrics.append(legacy_metrics)
        else:
            record["metrics"] = legacy_metrics
        (case_dir / f"{i:04d}.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    valid = [x for x in results if x["status"] == "ok"]
    scoring_aggregate = aggregate_call({
        "contract_version": "1.12.0", "algorithm": algorithm_name, "dataset": dataset_id,
        "rows": api_rows, "failure_policy": "scored_only", "aggregation": "macro",
        "source_ref": {"metric_profile": "mapqa_spatialrag_retrieval",
                       "method": "SpatialRAG structured OSM-enriched MapQA adaptation"}})
    names = ["recall@1", "recall@5", "recall@10", "recall@50", "hit@1", "hit@5", "hit@10", "mrr", "ndcg@10",
             "exact_set@10", "reference_name_hit", "precision@10", "query_recall@10", "precision@1"]
    expected_aggregate = ({name: sum(row[name] for row in legacy_scored_metrics) / len(legacy_scored_metrics)
                           for name in names} if legacy_scored_metrics else {name: 0.0 for name in names})
    total_pos = sum(row["positive_count"] for row in legacy_scored_metrics)
    expected_aggregate["micro_recall@10"] = (
        sum(row["matched@10"] for row in legacy_scored_metrics) / total_pos if total_pos else 0.0)
    expected_aggregate["mean_query_recall@10"] = expected_aggregate["query_recall@10"]
    expected_aggregate["mean_query_precision@10"] = expected_aggregate["precision@10"]
    for name, expected in expected_aggregate.items():
        actual = scoring_aggregate["metrics"].get(name)
        if legacy_scored_metrics and (not isinstance(actual, (int, float)) or not math.isclose(
                float(actual), float(expected), rel_tol=0.0, abs_tol=1e-12)):
            raise RuntimeError(f"Scoring API aggregate mismatch for {name}: api={actual}, retained={expected}")
    metrics = {name: float(scoring_aggregate["metrics"].get(name, 0.0)) for name in names}
    metrics["micro_recall@10"] = float(scoring_aggregate["metrics"].get("micro_recall@10", 0.0))
    metrics["mean_query_recall@10"] = float(scoring_aggregate["metrics"].get("mean_query_recall@10", 0.0))
    metrics["mean_query_precision@10"] = float(scoring_aggregate["metrics"].get("mean_query_precision@10", 0.0))
    tag_path = outdir.parent / "osm_entity_tags.jsonl"
    osm_pbf = outdir.parent / "osm" / "illinois-latest.osm.pbf"
    report = {"dataset": "MapQA Illinois DPR retrieval test" if dataset == "il" else "MapQA-AME",
        "method": "Spatial-RAG structured MapQA adaptation; BGE hybrid ranking over OSM-category-enriched released MapQA entities, excluding the query-origin entity from radius results",
        "question_count": len(results), "completed": len(valid), "failed": len(results)-len(valid),
        "candidate_count": 92415, "metrics": metrics, "scoring_api_aggregate": scoring_aggregate,
        "scoring_api": {"mode": scorer_mode, "url": scorer_url if scorer_mode == "http" else None,
                        "version": scoring_aggregate.get("scorer_version"),
                        "per_question_crosscheck_abs_tolerance": 1e-12},
        "coordinate_crs_counts": dict(coord_crs),
        "retrieval_parameters": {"alpha": 0.7, "beta": 0.3, "top_k": top_k, "default_radius_m": 1000,
            "distance_score_scale_m": 1000, "explicit_radius_enforced": True, "directional_half_plane": True,
            "nearest_ordering": "geodesic distance", "compare_closer": "distance between input-mentioned entities",
            "exclude_query_origin_entity_for_radius_queries": True,
            "category_source": "Geofabrik Illinois OSM tags, matched by normalized feature name and nearest coordinates",
            "max_osm_entity_match_m": 150, "gold_labels_used_for_retrieval": False},
        "osm_extract_url": "https://download.geofabrik.de/north-america/us/illinois-latest.osm.pbf",
        "osm_extract_sha256": sha256(osm_pbf) if osm_pbf.exists() else None,
        "osm_entity_match_index_sha256": sha256(tag_path) if tag_path.exists() else None,
        "mapqa_entities_sha256": sha256(MAPQA / "llm/illinois_test/entities.csv"),
        "completed_at_utc": datetime.now(timezone.utc).isoformat()}
    (outdir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (outdir / "manifest.json").write_text(json.dumps({**report,
        "input": "MapQA query text and input lat/lng arrays only; positive_ctxs read after retrieval for scoring",
        "embedding_model": "BAAI/bge-small-en-v1.5", "candidate_source": str(MAPQA / "llm/illinois_test/entities.csv")},
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    idx = sub.add_parser("index-osm")
    idx.add_argument("--pbf", type=Path, required=True)
    idx.add_argument("--output", type=Path, required=True)
    idx.add_argument("--max-match-m", type=float, default=150.0)
    inst = sub.add_parser("install-tags")
    inst.add_argument("--jsonl", type=Path, required=True)
    ev = sub.add_parser("evaluate")
    ev.add_argument("--dataset", choices=("il", "ame"), required=True)
    ev.add_argument("--run-dir", type=Path, required=True)
    ev.add_argument("--top-k", type=int, default=50)
    ev.add_argument("--scorer-mode", choices=("python", "http"), default="python",
                     help="Use the shared in-process scorer or the HTTP scoring API")
    ev.add_argument("--scorer-url", default=os.environ.get(
        "QTROUTE_SCORER_URL", "http://127.0.0.1:18090/v1/scorer"))
    ev.add_argument("--resume", action="store_true", help="Reuse saved successful cases and rerun only missing or failed cases")
    args = parser.parse_args()
    if args.command == "index-osm":
        print(json.dumps(build_tag_rows(args.pbf, args.output, args.max_match_m), ensure_ascii=False, indent=2))
    elif args.command == "install-tags":
        print(json.dumps(install_tag_index(args.jsonl), ensure_ascii=False, indent=2))
    else:
        run(args.dataset, args.run_dir, args.top_k, resume=args.resume,
            scorer_mode=args.scorer_mode, scorer_url=args.scorer_url)


if __name__ == "__main__":
    main()
