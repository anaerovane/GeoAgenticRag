import unittest

from smart_city_agentic_tree_rag.evidence.spatial_answer import (
    extract_direction_predicate, resolve_nearest_answer,
)


def measured_data():
    anchors = [{"lat": 40.0, "lon": -88.0}, {"lat": 40.001, "lon": -88.0}]
    matches = []
    for anchor in anchors:
        for name, distance, metres in (("Example Alpha", 0.001, 110), ("Example Beta", 0.0011, 90)):
            matches.append({"anchor": anchor, "candidate_name": name,
                            "candidate_coordinates": {"lat": 40.0005, "lon": -88.001},
                            "source_distance": distance, "source_distance_field": "distance",
                            "distance_from_anchor_m": metres, "osm_object": {"type": "node", "id": len(matches)},
                            "historically_active_category": True, "currently_active_category": name.endswith("Beta")})
    return {"tables": [{"sql": "SELECT ROW_NUMBER() OVER (PARTITION BY anchor_lat, anchor_lon ORDER BY distance) FROM source_1"}],
            "category_verification": {"status": "verified", "errors": [], "anchors": anchors,
                                      "anchor_count": 2, "requested_categories": [{"label": "cafe"}],
                                      "matches": matches, "limitations": []}}


class SpatialAnswerTests(unittest.TestCase):
    def test_close_to_uses_verified_nearest_resolution(self):
        result = resolve_nearest_answer("What cafe is close to Example Stop?", measured_data())
        self.assertEqual(result["answer"], "Example Alpha")

    def test_cardinal_direction_inside_road_name_is_not_a_direction_constraint(self):
        question = "What restaurant is right by North Ave & Oakley WB?"
        self.assertIsNone(extract_direction_predicate(question))
        self.assertEqual(resolve_nearest_answer(question, measured_data())["answer"], "Example Alpha")

    def test_explicit_direction_relation_is_still_enforced(self):
        self.assertEqual(extract_direction_predicate("nearest cinema located east of Downers Grove"), "east")

    def test_east_request_rejects_western_verified_candidates(self):
        self.assertIsNone(resolve_nearest_answer("What is the nearest cafe east of Example Stop?", measured_data()))

    def test_preserves_source_metric_when_metre_distance_would_reverse_answer(self):
        answer = resolve_nearest_answer("What cafe is next to Example Stop?", measured_data())
        self.assertEqual(answer["answer"], "Example Alpha")
        self.assertEqual(answer["resolution"], "all_anchor_rankings_agree")
        self.assertEqual(len(answer["nearest_by_anchor"]), 2)

    def test_current_question_requires_latest_active_category(self):
        answer = resolve_nearest_answer("What cafe is currently nearest to Example Stop?", measured_data())
        self.assertEqual(answer["answer"], "Example Beta")
        self.assertEqual(answer["temporal_basis"], "latest_active_category")

    def test_different_winners_remain_unresolved(self):
        data = measured_data()
        data["category_verification"]["matches"][3]["source_distance"] = 0.0009
        self.assertIsNone(resolve_nearest_answer("What cafe is next to Example Stop?", data))

    def test_missing_anchor_and_global_limit_cannot_claim_consensus(self):
        data = measured_data()
        data["category_verification"]["matches"] = data["category_verification"]["matches"][:2]
        self.assertIsNone(resolve_nearest_answer("What cafe is next to Example Stop?", data))
        data = measured_data()
        data["tables"][0]["sql"] = "SELECT * FROM source_1 ORDER BY distance LIMIT 2000"
        self.assertIsNone(resolve_nearest_answer("What cafe is next to Example Stop?", data))

    def test_tie_and_non_spatial_question_cannot_return_one_name(self):
        data = measured_data()
        data["category_verification"]["matches"][1]["source_distance"] = 0.001
        self.assertIsNone(resolve_nearest_answer("What cafe is next to Example Stop?", data))
        self.assertIsNone(resolve_nearest_answer("How many cafes are in the dataset?", measured_data()))


if __name__ == "__main__":
    unittest.main()
