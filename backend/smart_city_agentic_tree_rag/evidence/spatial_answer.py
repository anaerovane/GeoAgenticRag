"""Resolve a single nearest-POI answer from measured, category-verified rankings."""
from __future__ import annotations

import math
import re


def extract_direction_predicate(question: str) -> str | None:
    """Read a direction only when it forms a spatial relation, not a place name.

    Requiring ``<direction> of`` (or ``<direction> side of``) avoids treating
    road names such as ``North Ave`` and ``East Lake Street`` as constraints.
    """
    for direction in ("east", "west", "north", "south"):
        if re.search(rf"\b{direction}\s+(?:side\s+)?of\b", question, re.I):
            return direction
    return None


def resolve_nearest_answer(question: str, data: dict) -> dict | None:
    """Return a name only when all measured anchors have the same unique winner.

    Source SQL distances remain authoritative. OSM metre distances link objects
    and document separation; they must not change a source query's ranking metric.
    Undated static-corpus questions use historically observed category tags;
    current/open-now questions require the latest object version to be active.
    """
    if not re.search(r"\b(nearest|closest|close to|next to|right by|adjacent to|neighbors?|neighbours?)\b", question, re.I):
        return None
    if len(re.findall(r"\?", question)) > 1 or re.search(r"\b(?:19|20)\d{2}\b", question):
        return None
    verification = data.get("category_verification") or {}
    if verification.get("status") != "verified" or verification.get("errors"):
        return None
    requested_labels = {item.get("label") for item in verification.get("requested_categories", [])}
    if len(requested_labels) != 1:
        return None
    # A global LIMIT ordered by anchor can omit entire anchors. Require a
    # partitioned source ranking before declaring cross-anchor agreement.
    sqls = [table.get("sql", "") or "" for table in data.get("tables", [])]
    if not sqls or not all(re.search(r"\bROW_NUMBER\s*\(\s*\)\s*OVER\s*\(\s*PARTITION\s+BY\b", sql, re.I)
                           for sql in sqls):
        return None
    anchors = {(float(anchor["lat"]), float(anchor["lon"]))
               for anchor in verification.get("anchors", [])}
    if not anchors or len(anchors) != verification.get("anchor_count"):
        return None
    require_current = bool(re.search(r"\b(current(?:ly)?|today|now|open|operating|still)\b", question, re.I))
    eligibility = "currently_active_category" if require_current else "historically_active_category"
    requested_direction = extract_direction_predicate(question)
    groups = {anchor: [] for anchor in anchors}
    for match in verification.get("matches", []):
        if not match.get(eligibility):
            continue
        anchor = (float(match["anchor"]["lat"]), float(match["anchor"]["lon"]))
        if anchor not in groups:
            return None
        candidate = match["candidate_coordinates"]
        directions = {
            "east": float(candidate["lon"]) > anchor[1],
            "west": float(candidate["lon"]) < anchor[1],
            "north": float(candidate["lat"]) > anchor[0],
            "south": float(candidate["lat"]) < anchor[0],
        }
        if requested_direction and not directions[requested_direction]:
            continue
        if abs(float(candidate["lat"]) - anchor[0]) < 1e-12 and abs(float(candidate["lon"]) - anchor[1]) < 1e-12:
            continue
        distance = match.get("source_distance")
        if not isinstance(distance, (int, float)) or not math.isfinite(distance) or distance < 0:
            return None
        groups[anchor].append(match)
    winners = []
    for anchor, matches in sorted(groups.items()):
        if not matches:
            return None
        fields = {match.get("source_distance_field") for match in matches}
        if len(fields) != 1 or None in fields:
            return None
        matches.sort(key=lambda match: match["source_distance"])
        nearest = matches[0]
        tied_names = {match["candidate_name"].casefold() for match in matches
                      if math.isclose(match["source_distance"], nearest["source_distance"], rel_tol=1e-12, abs_tol=1e-15)}
        if len(tied_names) != 1:
            return None
        winners.append({"anchor": {"lat": anchor[0], "lon": anchor[1]},
                        "candidate_name": nearest["candidate_name"],
                        "source_distance": nearest["source_distance"],
                        "source_distance_field": nearest["source_distance_field"],
                        "supplemental_distance_m": nearest["distance_from_anchor_m"],
                        "osm_object": nearest["osm_object"]})
    if len({winner["candidate_name"].casefold() for winner in winners}) != 1:
        return None
    return {"answer": winners[0]["candidate_name"], "resolution": "all_anchor_rankings_agree",
            "temporal_basis": "latest_active_category" if require_current else "historically_observed_category",
            "ranking_basis": "executed_source_SQL_distance", "nearest_by_anchor": winners,
            "distance_metrics": sorted({table.get("distance_metric", "declared_by_source_SQL")
                                         for table in data.get("tables", [])}),
            "limitations": verification.get("limitations", []) + [
                "The source query interprets the requested spatial relation as nearest by its declared metric.",
                "Historical category evidence does not establish that a business is currently operating."
            ]}
