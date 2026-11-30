"""Read attributes of named OSM objects without a neighborhood search."""
import sqlite3
from pathlib import Path

from .osm_category_evidence import _local_osm_index_path


def lookup_object_tag(selector, value, tag):
    """Group real snapshot objects by tag and keep representative source IDs."""
    path = _local_osm_index_path()
    if not path:
        raise ValueError("No local OSM snapshot matches this dataset region.")
    value, tag = value.strip(), tag.strip()
    if not value or not tag:
        raise ValueError("Provide an object name or ID and a tag key.")
    if selector == "name":
        condition = "name = ? COLLATE NOCASE"
        params = (value,)
    elif selector == "object_id":
        kind, _, number = value.partition("/")
        if kind not in {"node", "way", "relation"} or not number.isdecimal() or len(number) > 18:
            raise ValueError("Use an OSM object ID such as node/123.")
        condition = "osm_type = ? AND osm_id = ?"
        params = (kind, int(number))
    else:
        raise ValueError("Unsupported object selector.")
    with sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True) as db:
        groups = db.execute(f"""
            SELECT t.value, COUNT(*), MIN(f.osm_type || '/' || f.osm_id)
            FROM features f
            LEFT JOIN json_each(f.tags_json) t ON t.key = ?
            WHERE {condition}
            GROUP BY t.value
            ORDER BY COUNT(*) DESC, t.value
        """, (tag, *params)).fetchall()
    total = sum(count for _, count, _ in groups)
    observed = [{"value": observed_value, "count": count, "example_osm_id": example}
                for observed_value, count, example in groups if observed_value is not None]
    summary = (f"OSM snapshot matched {total} object(s) using {selector}={value!r}. "
               f"Found {len(observed)} distinct values for the object's own {tag!r} tag.")
    return {
        "tool_used": "osm_object_tag", "summary": summary, "conclusion": summary,
        "status": "completed" if observed else ("incomplete" if total else "no_match"),
        "data": {"source": "regional OpenStreetMap snapshot", "attribution": "© OpenStreetMap contributors",
                 "selector": selector, "value": value, "tag": tag, "matched_objects": total,
                 "missing_tag": sum(count for val, count, _ in groups if val is None),
                 "tag_values": observed},
    }


def summarize_nearby_amenities(latitude, longitude, radius_m, category):
    """Summarize real OSM features around one evidence-backed coordinate."""
    from math import isfinite
    from .osm_category_evidence import nearby_amenity_tags

    if not all(isfinite(v) for v in (latitude, longitude, radius_m)):
        raise ValueError("Coordinates and radius must be finite.")
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise ValueError("Latitude or longitude is outside its valid range.")
    if not _local_osm_index_path():
        raise ValueError("No local OSM snapshot matches this dataset region.")
    category = category.strip()
    evidence = nearby_amenity_tags(
        [(latitude, longitude)], radius_m=radius_m,
        predicates=[("amenity", category)] if category else None,
    )
    groups = {}
    for item in evidence["features"]:
        key = (item["category"], item.get("category_status", "active"))
        feature = item["feature"]
        group = groups.setdefault(key, {
            "category": key[0], "category_status": key[1], "count": 0,
            "example_osm_id": f"{feature['type']}/{feature['id']}",
        })
        group["count"] += 1
    count = len(evidence["features"])
    summary = f"Found {count} mapped amenity features within {radius_m} m of the supplied point."
    return {
        "tool_used": "nearby_osm_amenities", "status": "incomplete" if evidence.get("errors") else "completed",
        "summary": summary, "conclusion": summary, "evidence_gaps": evidence.get("errors", []),
        "data": {"latitude": latitude, "longitude": longitude, "radius_m": radius_m,
                 "amenity_filter": category, "count": count, "groups": list(groups.values()),
                 "source": evidence.get("source"), "limitations": evidence.get("limitations", [])},
    }
