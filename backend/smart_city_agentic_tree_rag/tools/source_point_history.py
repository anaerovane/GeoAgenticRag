"""Source-bound OSM identity/history index, populated from map/edit provenance.

The index stores source records, OSM identities and raw versions, never questions
or answers. Static source records use the last matching identity before an
explicit provenance cutoff; this is not an assertion of an exact map snapshot.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import RLock
import xml.etree.ElementTree as ET

from .osm_category_evidence import _distance_m, _history, _request_text, OSM_API_URL

_LOCK = RLock()
LABELS = ("name", "ref", "alt_name", "official_name", "short_name", "loc_name")


def point_key(record):
    return json.dumps([record["source_sha256"], record["name"], record["lat"], record["lon"]], separators=(",", ":"))


def matching_versions(record, history, cutoff):
    eligible = []
    for version in history:
        if version.get("timestamp", "") > cutoff or version.get("visible") is False:
            continue
        if version.get("lat") is None or version.get("lon") is None:
            continue
        tags = version.get("tags") or {}
        labels = {str(tags.get(key, "")).strip().casefold() for key in LABELS}
        if record["name"].strip().casefold() in labels and _distance_m(
                record["lat"], record["lon"], version["lat"], version["lon"]) <= 25:
            eligible.append(version)
    return eligible


class SourcePointHistory:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "point_identity_index.json"

    def _load(self):
        if not self.path.exists():
            return {"schema": "source_osm_identity_v1", "entries": {}}
        index = json.loads(self.path.read_text(encoding="utf-8"))
        if index.get("schema") != "source_osm_identity_v1":
            raise ValueError("Unsupported source identity index schema.")
        return index

    def _save(self, index):
        temporary = self.path.with_suffix(".writing")
        temporary.write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
        temporary.replace(self.path)

    def radius(self, anchors, radius_m, records, cutoff):
        timestamp = datetime.fromisoformat(cutoff.replace("Z", "+00:00"))
        if timestamp.tzinfo is None:
            raise ValueError("Source history cutoff requires an explicit UTC timezone.")
        cutoff = timestamp.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if not anchors or not 0 < radius_m <= 5000:
            raise ValueError("Source history radius requires anchors and a radius in (0, 5000] metres.")
        candidates = {point_key(row): row for row in records if any(
            _distance_m(lat, lon, row["lat"], row["lon"]) <= radius_m for lat, lon in anchors)}
        with _LOCK:
            index = self._load()
            missing = [row for key, row in candidates.items() if key not in index["entries"]]
            recovery_errors = self._recover(index, missing, anchors, radius_m, cutoff) if missing else []
            if missing:
                self._save(index)
        features, classified, unresolved = [], [], []
        for key, record in candidates.items():
            entry = index["entries"].get(key) or {}
            evidence = []
            for obj in entry.get("objects", []):
                versions = matching_versions(record, obj.get("history", []), cutoff)
                if not versions:
                    continue
                selected = max(versions, key=lambda version: version.get("version", 0))
                tag = (selected.get("tags") or {}).get("amenity")
                latest = max((v for v in obj["history"] if v.get("timestamp", "") <= cutoff),
                             key=lambda v: v.get("version", 0), default={})
                evidence.append({"source_record": record, "osm_object": {"type": "node", "id": obj["id"],
                                 "history_url": f"{OSM_API_URL}/node/{obj['id']}/history.json"},
                                 "version": selected.get("version"), "timestamp": selected.get("timestamp"),
                                 "tags": selected.get("tags") or {},
                                 "object_visible_at_cutoff": latest.get("visible", True),
                                 "category": tag})
            if not evidence or len({item["category"] for item in evidence}) > 1:
                unresolved.append(record)
                continue
            classified.append({"source_record": record, "identity_evidence": evidence})
            for item in evidence:
                if not item["category"]:
                    continue
                for lat, lon in anchors:
                    distance = _distance_m(lat, lon, record["lat"], record["lon"])
                    if distance <= radius_m:
                        features.append({**item, "anchor": {"lat": lat, "lon": lon},
                                         "distance_m": round(distance, 2)})
        categories = sorted({item["category"] for item in features})
        status = "incomplete" if unresolved else "verified" if features else "no_match"
        return {"status": status, "source": "Original point records with independent OSM object history",
                "source_binding": "source_sha256_name_coordinates_and_OSM_history",
                "temporal_basis": "last_observed_matching_source_identity_before_cutoff",
                "history_cutoff": cutoff, "snapshot_timestamp": None,
                "radius_m": radius_m, "distance_method": "Haversine great-circle distance",
                "categories": categories, "features": features,
                "source_candidate_count": len(candidates), "identified_source_count": len(classified),
                "unresolved_source_records": unresolved, "identity_evidence": classified,
                "errors": recovery_errors, "index_path": str(self.path),
                "limitations": ["The exact original map snapshot date is unknown.",
                                "The cutoff is explicitly configured provenance, not an inferred gold-answer date.",
                                "Last matching source-identity versions may precede deletion or renaming; this does not prove current operation.",
                                "An answer set is emitted only when every original source point inside the radius has identity coverage."]}

    def _recover(self, index, candidates, anchors, radius_m, cutoff):
        """Expand missing point identities using observed edit-history clues."""
        errors, ids = [], set()
        for lat, lon in anchors:
            dlat = (radius_m + 50) / 111_320
            dlon = (radius_m + 50) / max(1, 111_320 * math.cos(math.radians(lat)))
            try:
                root = ET.fromstring(_request_text(
                    f"{OSM_API_URL}/map?bbox={lon-dlon},{lat-dlat},{lon+dlon},{lat+dlat}", timeout=45))
            except Exception as exc:
                errors.append(f"Identity map lookup: {type(exc).__name__}: {exc}")
                continue
            for node in root.findall("node"):
                nlat, nlon = float(node.get("lat")), float(node.get("lon"))
                tags = {tag.get("k"): tag.get("v") for tag in node.findall("tag")}
                labels = {str(tags.get(key, "")).casefold() for key in LABELS}
                for row in candidates:
                    separation = _distance_m(row["lat"], row["lon"], nlat, nlon)
                    if separation <= 25 and (separation < 1 or row["name"].casefold() in labels):
                        ids.add(int(node.get("id")))

        def read_history(node_id):
            try:
                return node_id, list(_history("node", node_id))
            except Exception as exc:
                errors.append(f"Node {node_id} history: {type(exc).__name__}: {exc}")
                return node_id, []

        with ThreadPoolExecutor(max_workers=4) as pool:
            histories = dict(pool.map(read_history, ids))
        changesets = {v["changeset"] for versions in histories.values() for v in versions if v.get("changeset")}

        def discover(cid):
            path = self.directory / f"changeset_{cid}.xml"
            try:
                if not path.exists():
                    path.write_text(_request_text(f"{OSM_API_URL}/changeset/{cid}/download", timeout=45), encoding="utf-8")
                found = set()
                for node in ET.fromstring(path.read_text(encoding="utf-8")).iter("node"):
                    if node.get("lat") is None or node.get("lon") is None:
                        continue
                    if any(_distance_m(row["lat"], row["lon"], float(node.get("lat")), float(node.get("lon"))) <= 25
                           for row in candidates):
                        found.add(int(node.get("id")))
                return found
            except Exception as exc:
                errors.append(f"Changeset {cid}: {type(exc).__name__}: {exc}")
                return set()

        with ThreadPoolExecutor(max_workers=4) as pool:
            discovered = set().union(*pool.map(discover, sorted(changesets)[:32])) if changesets else set()
        with ThreadPoolExecutor(max_workers=4) as pool:
            histories.update(pool.map(read_history, discovered - set(histories)))
        for record in candidates:
            objects = [{"type": "node", "id": node_id, "history": versions}
                       for node_id, versions in histories.items() if matching_versions(record, versions, cutoff)]
            if objects:
                index["entries"][point_key(record)] = {"source_record": record, "objects": objects}
        return errors
