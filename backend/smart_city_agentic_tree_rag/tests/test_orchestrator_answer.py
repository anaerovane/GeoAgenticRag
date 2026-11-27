import json
import unittest

from smart_city_agentic_tree_rag.agent.orchestrator import (
    Orchestrator, _deterministic_anchor_resolution,
)
from smart_city_agentic_tree_rag.llm_mode import ANSWER_FORMAT


class OrchestratorRankedAnswerTests(unittest.TestCase):
    def setUp(self):
        self.orchestrator = Orchestrator.__new__(Orchestrator)
        self.orchestrator.main_agent = type("Agent", (), {"llm": object()})()
        self.token = ANSWER_FORMAT.set("ranked_pois")

    def tearDown(self):
        ANSWER_FORMAT.reset(self.token)

    def _answer(self, data):
        node = {"node_id": "n1", "query": "What bars are within 50m of Anchor?",
                "result": {"tool_used": "table", "summary": "measured", "data": data}}
        return json.loads(self.orchestrator._generate_answer(
            "What bars are within 50m of Anchor?", None, [node]))

    def test_radius_answer_excludes_nearby_candidate_without_category_evidence(self):
        answer = self._answer({"resolved_spatial_answer": {
            "answer": "Unverified CSV Candidate; Verified OSM Bar", "radius_m": 50,
            "feature_evidence": [{"category": "bar", "feature": {"name": "Verified OSM Bar"}}],
            "source_entity_candidates": [{"candidate_name": "Unverified CSV Candidate",
                                           "category_status": "not_verified_by_osm"}],
        }})
        self.assertEqual(answer["ranked_poi_names"], ["Verified OSM Bar"])

    def test_category_verification_match_is_rendered_as_result(self):
        answer = self._answer({"category_verification": {
            "status": "verified", "matches": [{"candidate_name": "Verified Bar",
                                                    "currently_active_category": True}],
        }})
        self.assertEqual(answer["ranked_poi_names"], ["Verified Bar"])


class DeterministicAnchorResolutionTests(unittest.TestCase):
    def _node(self, rows):
        return {
            "query": "From the anchor lookup result, classify the distinct coordinate pairs as unique, ambiguous, or unresolved.",
            "input_results": [{"node_id": "anchor", "query": "Exact-name anchor lookup in entities.csv",
                               "result": {"data": {"rows": rows,
                                                   "lookup": {"column": "Name",
                                                              "operator": "exact_casefold_match",
                                                              "value": "Anchor"},
                                                   "coordinate_source": "entities.csv"}}}],
        }

    def test_unique_anchor_uses_the_coordinate_in_the_source_rows(self):
        result = _deterministic_anchor_resolution(self._node([
            {"Name": "Anchor", "Lat": 41.0, "Long": -87.0},
        ]))
        self.assertEqual(result["data"]["anchor_resolution"]["status"], "unique")
        self.assertEqual(result["data"]["anchor_resolution"]["coordinate_count"], 1)

    def test_duplicate_rows_with_two_points_are_ambiguous(self):
        result = _deterministic_anchor_resolution(self._node([
            {"Name": "Anchor", "Lat": 41.0, "Long": -87.0},
            {"Name": "Anchor", "Lat": 42.0, "Long": -88.0},
        ]))
        self.assertEqual(result["data"]["anchor_resolution"]["status"], "ambiguous")
        self.assertEqual(result["data"]["anchor_resolution"]["coordinate_count"], 2)

    def test_missing_coordinates_are_unresolved(self):
        result = _deterministic_anchor_resolution(self._node([
            {"Name": "Anchor", "Lat": None, "Long": -87.0},
        ]))
        self.assertEqual(result["data"]["anchor_resolution"]["status"], "unresolved")


if __name__ == "__main__":
    unittest.main()
