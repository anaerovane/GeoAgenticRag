import unittest
from urllib.parse import parse_qs
from unittest.mock import Mock, patch

from smart_city_agentic_tree_rag.tools.osm_category_evidence import (
    _category_terms, _road_intersection_name_key, nearby_amenity_tags,
    nearest_category_features, verify_ranked_candidates,
)
from smart_city_agentic_tree_rag.tools.table_tool import TableTool


class OSMCategoryEvidenceTests(unittest.TestCase):
    def test_road_intersection_normalization_preserves_road_class(self):
        self.assertEqual(_road_intersection_name_key("West 103rd St"),
                         _road_intersection_name_key("103rd Street"))
        self.assertNotEqual(_road_intersection_name_key("104th Avenue"),
                            _road_intersection_name_key("104th Street"))
        self.assertNotEqual(_road_intersection_name_key("IL 103"),
                            _road_intersection_name_key("103rd Street"))

    def test_dentist_maps_to_both_supported_osm_tag_schemes(self):
        self.assertEqual(set(_category_terms("What dentist neighbors Catfish?")), {
            ("dentist", ("amenity", "dentist")),
            ("dentist", ("healthcare", "dentist")),
        })

    def test_dataset_style_underscore_category_maps_to_osm_amenity_value(self):
        self.assertIn(("money_transfer", ("amenity", "money_transfer")),
                      _category_terms("Which money_transfer is closest to this intersection?"))

    def test_north_in_road_name_does_not_filter_direct_category_search(self):
        payload = {"elements": [
            {"type": "node", "id": 1, "lat": 40.0, "lon": -88.0002,
             "tags": {"name": "Nearest Restaurant", "amenity": "restaurant"}},
        ]}
        with patch("smart_city_agentic_tree_rag.tools.osm_category_evidence._request_json", return_value=payload):
            result = nearest_category_features(
                "What restaurant is right by North Ave & Oakley WB?", [(40.0, -88.0)])
        self.assertIsNone(result["direction_predicate"])
        self.assertEqual(result["answer"], "Nearest Restaurant")

    def test_radius_query_returns_distinct_measured_amenity_tags(self):
        payload = {"elements": [
            {"type": "node", "id": 1, "lat": 41.9775, "lon": -87.8985,
             "tags": {"amenity": "cafe", "name": "Cafe One"}},
            {"type": "node", "id": 2, "lat": 41.9776, "lon": -87.8985,
             "tags": {"amenity": "cafe", "name": "Cafe Two"}},
            {"type": "node", "id": 3, "lat": 41.9800, "lon": -87.8985,
             "tags": {"amenity": "atm"}},
        ]}
        with patch("smart_city_agentic_tree_rag.tools.osm_category_evidence._request_json",
                   return_value=payload):
            result = nearby_amenity_tags([(41.977341, -87.898496)], 100)
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["categories"], ["cafe"])
        self.assertEqual(len(result["features"]), 2)
        self.assertTrue(all(item["distance_m"] <= 100 for item in result["features"]))
        self.assertEqual(result["features"][0]["feature"]["tags"]["amenity"], "cafe")

    def test_radius_query_preserves_disused_amenity_as_historical_evidence(self):
        payload = {"elements": [
            {"type": "node", "id": 9, "lat": 41.9775, "lon": -87.8985,
             "tags": {"disused:amenity": "cinema", "name": "Former Picture House"}},
        ]}
        with patch("smart_city_agentic_tree_rag.tools.osm_category_evidence._request_json",
                   return_value=payload) as request:
            result = nearby_amenity_tags([(41.977341, -87.898496)], 25)
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["categories"], ["cinema"])
        self.assertEqual(result["features"][0]["category_status"], "disused")
        query = parse_qs(request.call_args.kwargs["data"].decode())["data"][0]
        self.assertIn("[disused:amenity]", query)

    def test_multiple_named_anchors_are_batched_and_bound_to_exact_osm_name(self):
        payload = {"elements": [
            {"type": "node", "id": 41, "lat": 40.0, "lon": -88.0,
             "tags": {"name": "BP", "amenity": "fuel"}},
        ]}
        records = [
            {"name": "BP", "lat": 40.0, "lon": -88.0},
            {"name": "BP", "lat": 40.01, "lon": -88.0},
        ]
        anchors = [(row["lat"], row["lon"]) for row in records]
        with patch("smart_city_agentic_tree_rag.tools.osm_category_evidence._request_json",
                   return_value=payload) as request:
            result = nearby_amenity_tags(anchors, 25, source_records=records)
        self.assertEqual(request.call_count, 1)
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["categories"], ["fuel"])
        self.assertEqual(result["source_binding"], "exact_name_and_25m_coordinate_match")
        query = parse_qs(request.call_args.kwargs["data"].decode())["data"][0]
        self.assertIn("40.00000000,-88.00000000", query)
        self.assertIn("40.01000000,-88.00000000", query)

    def test_named_amenity_question_uses_source_bound_osm_evidence(self):
        question = "What amenity can be found at BP?"
        records = [{"name": "BP", "lat": 40.0, "lon": -88.0, "source_file": "/data/entities.csv"}]
        evidence = {"status": "verified", "categories": ["fuel"], "features": [
                        {"category": "fuel", "distance_m": 0,
                         "feature": {"type": "node", "id": 1, "name": "BP", "lat": 40.0, "lon": -88.0}}
                    ],
                    "errors": [], "source": "OpenStreetMap", "source_binding": "exact_name_and_25m_coordinate_match"}
        with patch("smart_city_agentic_tree_rag.tools.point_sources.load_point_records", return_value=records), \
             patch("smart_city_agentic_tree_rag.tools.osm_category_evidence.nearby_amenity_tags",
                   return_value=evidence) as lookup:
            result = TableTool().execute(question, "Name", [{"path": "/data/entities.csv"}],
                                         original_query=question)
        lookup.assert_called_once_with([(40.0, -88.0)], 25, source_records=records)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["data"]["resolved_spatial_answer"]["answer"], "fuel")

    def test_query_tree_source_lookup_branch_is_not_replaced_by_osm_lookup(self):
        question = "What amenity is available in BP?"
        query = (f"Original request: {question}\nBranch task: Retrieve the exact BP row and coordinates.\n"
                 "Target: entities.csv")
        execution = {"status": "completed", "summary": "Found BP coordinates.",
                     "conclusion": "Found BP coordinates.", "data": {"rows": []}, "evidence_gaps": []}
        with patch("smart_city_agentic_tree_rag.tools.point_sources.load_point_records", return_value=[]), \
             patch("smart_city_agentic_tree_rag.tools.text2sql.Text2SQLExecutor",
                   return_value=Mock(execute=Mock(return_value=execution))), \
             patch("smart_city_agentic_tree_rag.tools.osm_category_evidence.nearby_amenity_tags") as lookup:
            result = TableTool().execute(query, "entities.csv", [{"path": "/data/entities.csv"}],
                                         llm_client=object(), original_query=question, task_kind="retrieve")
        lookup.assert_not_called()
        self.assertEqual(result["summary"], "Found BP coordinates.")

    def test_query_tree_osm_branch_runs_prompt_association_on_candidates(self):
        question = "What amenity is available in BP?"
        query = (f"Original request: {question}\nBranch task: Use OSM/OpenStreetMap amenity lookup for BP.\n"
                 "Target: entities.csv")
        records = [{"name": "BP", "lat": 40.0, "lon": -88.0, "source_file": "/data/entities.csv"}]
        candidate = {"status": "verified", "categories": ["fuel"], "features": [], "errors": []}
        resolved = {"status": "verified", "categories": ["fuel"], "features": [
            {"category": "fuel", "category_status": "active", "distance_m": 2.1,
             "feature": {"type": "node", "id": 8, "name": "BP Fuel", "lat": 40.00002, "lon": -88.0}}
        ], "errors": [], "source_binding": "prompt_assessed_osm_entity_association"}
        with patch("smart_city_agentic_tree_rag.tools.point_sources.load_point_records", return_value=records), \
             patch("smart_city_agentic_tree_rag.tools.osm_category_evidence.nearby_amenity_tags",
                   return_value=candidate) as lookup, \
             patch.object(TableTool, "_prompt_scope_amenity_evidence", return_value=resolved) as judge:
            result = TableTool().execute(query, "entities.csv", [{"path": "/data/entities.csv"}],
                                         llm_client=object(), original_query=question, task_kind="retrieve")
        lookup.assert_called_once_with([(40.0, -88.0)], 25)
        judge.assert_called_once()
        self.assertEqual(result["data"]["resolved_spatial_answer"]["answer"], "fuel")

    def test_planner_requires_osm_branch_for_named_amenity_request(self):
        from smart_city_agentic_tree_rag.query_tree.planner import Planner
        from smart_city_agentic_tree_rag.query_tree.query_tree import QueryTree

        question = "What amenity is available in BP?"
        missing = QueryTree(question)
        missing.add_node("Retrieve exact BP anchor coordinates.", target="entities.csv", expected_tool="table",
                         metadata={"planner_key": "n1", "inputs": [], "execution_policy": "always"})
        with self.assertRaisesRegex(ValueError, "requires a conditional OSM evidence branch"):
            Planner._validate_required_osm_amenity(missing, question)

        complete = QueryTree(question)
        anchor_id = complete.add_node("Retrieve exact BP anchor coordinates.", target="entities.csv",
                                      expected_tool="table",
                                      metadata={"planner_key": "n1", "inputs": [],
                                                "execution_policy": "always"})
        complete.add_node("Use OSM/OpenStreetMap amenity lookup for BP.", target="entities.csv",
                          parent_id=anchor_id, expected_tool="table",
                          metadata={"planner_key": "n1.1", "inputs": ["n1"],
                                    "execution_policy": "conditional", "activation_route_ids": ["r1"]})
        Planner._validate_required_osm_amenity(complete, question)

    def test_ambiguous_osm_association_uses_prompt_evidence_without_distance_cutoff(self):
        evidence = {"status": "verified", "categories": ["restaurant"], "errors": [], "features": [
            {"category": "restaurant", "category_status": "active", "distance_m": 2.22,
             "feature": {"type": "node", "id": 13, "name": "Current Restaurant",
                         "lat": 40.00002, "lon": -88.0,
                         "tags": {"amenity": "restaurant", "name": "Current Restaurant"}}}
        ]}
        response = Mock(tool_calls=[{
            "id": "association-1", "name": "submit_osm_association",
            "args": {"selected_feature_refs": ["node/13"], "abstain": False,
                     "reason": "The restaurant is co-located with the named source point."},
        }], response_metadata={})
        with patch("smart_city_agentic_tree_rag.llm_mode.invoke_llm", return_value=response) as invoke:
            result = TableTool._prompt_scope_amenity_evidence(
                evidence, "What amenity is at Former Restaurant?", "Former Restaurant",
                [(40.0, -88.0)], object())
        prompt = invoke.call_args.args[1]
        self.assertIn("not a hard cutoff", prompt)
        self.assertIn("2.22", prompt)
        self.assertEqual(result["categories"], ["restaurant"])
        self.assertEqual(result["association_review"]["method"],
                         "prompt_judgment_using_names_tags_context_and_measured_distances")

    def test_unlisted_compound_osm_category_uses_general_category_verification(self):
        question = "What is the nearest vending_machine west of Berwyn?"
        rows = [{"anchor_lat": 41.84, "anchor_lon": -87.79,
                 "candidate_name": "Example Stop", "candidate_lat": 41.84,
                 "candidate_lon": -87.80, "distance": 0.01}]
        direct = {"status": "verified", "answer": "Example Stop", "matches": [
            {"candidate_name": "Example Stop", "distance_m": 800, "feature": {"id": 7}}
        ], "search_radius_m": 50000, "direction_predicate": "west",
            "source": "OpenStreetMap", "source_binding": "live_map_only",
            "snapshot_timestamp": None, "coverage_note": "bounded search"}
        execution = {"status": "completed", "summary": "Ranked candidate rows.",
                     "conclusion": "Ranked candidate rows.", "data": {"rows": rows},
                     "evidence_gaps": []}
        with patch("smart_city_agentic_tree_rag.tools.text2sql.Text2SQLExecutor",
                   return_value=Mock(execute=Mock(return_value=execution))), \
             patch("smart_city_agentic_tree_rag.tools.osm_category_evidence.verify_ranked_candidates",
                   return_value={"status": "incomplete", "matches": [], "errors": ["map timeout"]}), \
             patch("smart_city_agentic_tree_rag.tools.osm_category_evidence.nearest_category_features",
                   return_value=direct) as lookup, \
             patch("smart_city_agentic_tree_rag.tools.point_sources.load_point_records", return_value=[]):
            result = TableTool().execute(question, "Name", [{"path": "/data/entities.csv"}],
                                         original_query=question)
        lookup.assert_called_once()
        self.assertEqual(lookup.call_args.args[0], question)
        self.assertIn(("vending_machine", ("amenity", "vending_machine")), _category_terms(question))
        self.assertEqual(result["data"]["resolved_spatial_answer"]["answer"], "Example Stop")

    def test_nearest_category_search_resolves_exact_source_anchor_without_planner_rows(self):
        question = "What is the nearest prep_school situated west of Cherry Valley?"
        records = [{"name": "Cherry Valley", "lat": 42.0, "lon": -89.0,
                    "source_file": "/data/entities.csv", "source_sha256": "source"}]
        evidence = {"status": "verified", "answer": "Sylvan", "matches": [
            {"candidate_name": "Sylvan", "distance_m": 1000, "feature": {"id": 17}}
        ], "search_radius_m": 50000, "direction_predicate": "west",
            "source": "OpenStreetMap", "source_binding": "exact_name_and_25m_coordinate_match",
            "snapshot_timestamp": None, "coverage_note": "bounded search"}
        with patch("smart_city_agentic_tree_rag.tools.point_sources.load_point_records",
                   return_value=records), \
             patch("smart_city_agentic_tree_rag.tools.text2sql.Text2SQLExecutor",
                   return_value=Mock(execute=Mock(return_value={"status": "completed", "summary": "SQL fallback", "conclusion": "SQL fallback", "data": {"rows": []}, "evidence_gaps": []}))), \
             patch("smart_city_agentic_tree_rag.tools.osm_category_evidence.nearest_category_features",
                   return_value=evidence) as lookup:
            result = TableTool().execute(question, "entities.csv", [{"path": "/data/entities.csv"}],
                                         original_query=question, task_kind="compute")
        lookup.assert_called_once_with(question, [(42.0, -89.0)], radius_m=50000,
                                       source_records=records)
        self.assertEqual(result["data"]["resolved_spatial_answer"]["answer"], "Sylvan")

    def test_radius_api_failure_is_incomplete_not_empty_success(self):
        with patch("smart_city_agentic_tree_rag.tools.osm_category_evidence._request_json",
                   side_effect=OSError("network unavailable")):
            result = nearby_amenity_tags([(41.977341, -87.898496)], 100)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["categories"], [])
        self.assertTrue(result["errors"])

    def test_sparse_category_search_applies_direction_and_ranks_by_metres(self):
        payload = {"elements": [
            {"type": "node", "id": 1, "lat": 40.0, "lon": -88.1,
             "tags": {"amenity": "cinema", "name": "West Cinema"}},
            {"type": "node", "id": 2, "lat": 40.0, "lon": -87.99,
             "tags": {"amenity": "cinema", "name": "East Cinema"}},
        ]}
        with patch("smart_city_agentic_tree_rag.tools.osm_category_evidence._request_json",
                   return_value=payload) as request:
            result = nearest_category_features(
                "What is the nearest cinema located east of the anchor?", [(40.0, -88.0)])
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["answer"], "East Cinema")
        self.assertEqual(result["matches"][0]["feature"]["id"], 2)
        self.assertEqual(result["direction_predicate"], "east")
        query = parse_qs(request.call_args.kwargs["data"].decode())["data"][0]
        self.assertIn("amenity=cinema", query)

    def test_shared_map_failure_is_incomplete_for_all_anchors(self):
        with patch("smart_city_agentic_tree_rag.tools.osm_category_evidence._request_json",
                   side_effect=OSError("HTTP 502")) as request:
            result = nearest_category_features(
                "What is the nearest cinema located east of the anchors?",
                [(40.0, -88.0), (40.0, -88.001)])
        self.assertEqual(result["status"], "incomplete")
        self.assertIsNone(result["answer"])
        self.assertEqual(len(result["matches"]), 0)
        self.assertTrue(result["errors"])
        self.assertEqual(request.call_count, 1)

    def test_live_feature_outside_source_cannot_become_nearest_answer(self):
        payload = {"elements": [
            {"type": "way", "id": 1, "center": {"lat": 40, "lon": -87.999},
             "tags": {"name": "Live Only Cinema", "amenity": "cinema"}},
            {"type": "node", "id": 2, "lat": 40, "lon": -87.9,
             "tags": {"name": "Corpus Cinema", "amenity": "cinema"}}]}
        records = [{"name": "Corpus Cinema", "lat": 40, "lon": -87.9,
                    "source_file": "arbitrary_points.csv"}]
        with patch("smart_city_agentic_tree_rag.tools.osm_category_evidence._request_json", return_value=payload):
            result = nearest_category_features("nearest cinema east of anchor", [(40, -88)],
                                               source_records=records)
        self.assertEqual(result["answer"], "Corpus Cinema")
        self.assertEqual(result["outside_source_features_rejected"], 1)
        self.assertEqual(result["matches"][0]["source_record"]["source_file"], "arbitrary_points.csv")

    def test_radius_categories_require_matching_original_source_identity(self):
        payload = {"elements": [
            {"type": "node", "id": 1, "lat": 40, "lon": -88.0001,
             "tags": {"name": "Source Cafe", "amenity": "cafe"}},
            {"type": "node", "id": 2, "lat": 40, "lon": -88.0002,
             "tags": {"amenity": "toilets"}}]}
        records = [{"name": "Source Cafe", "lat": 40, "lon": -88.0001,
                    "source_file": "places.csv"}]
        with patch("smart_city_agentic_tree_rag.tools.osm_category_evidence._request_json", return_value=payload):
            result = nearby_amenity_tags([(40, -88)], 100, source_records=records)
        self.assertEqual(result["categories"], ["cafe"])
        self.assertEqual(result["outside_source_features_rejected"], 1)

    def test_radius_categories_can_include_features_not_present_in_source_snapshot(self):
        payload = {"elements": [
            {"type": "node", "id": 1, "lat": 40, "lon": -88.0001,
             "tags": {"name": "Map Only Post Box", "amenity": "post_box"}},
        ]}
        with patch("smart_city_agentic_tree_rag.tools.osm_category_evidence._request_json", return_value=payload):
            result = nearby_amenity_tags([(40, -88)], 100)
        self.assertEqual(result["categories"], ["post_box"])
        self.assertIsNone(result["features"][0]["source_record"])

    def test_sql_order_is_not_replaced_by_metre_distance(self):
        rows = [{"anchor_lat": 40.0, "anchor_lon": -88.0, "candidate_name": name,
                 "cand_lat": lat, "cand_lon": -88.0, "distance": distance}
                for name, lat, distance in (("Example Alpha", 40.0002, 0.001),
                                             ("Example Beta", 40.00001, 0.002))]
        objects = [{"type": "node", "id": index, "lat": row["cand_lat"], "lon": -88.0,
                    "tags": {"name": row["candidate_name"], "amenity": "cafe"}}
                   for index, row in enumerate(rows, 1)]
        def history(kind, osm_id):
            return ({"version": 1, "timestamp": "2022-01-01T00:00:00Z",
                     "tags": objects[osm_id - 1]["tags"]},)
        with patch("smart_city_agentic_tree_rag.tools.osm_category_evidence._map_elements", return_value=objects), patch(
            "smart_city_agentic_tree_rag.tools.osm_category_evidence._history", side_effect=history
        ):
            result = verify_ranked_candidates("What cafe is next to Example Stop?", rows)
        self.assertEqual([match["candidate_name"] for match in result["matches"]],
                         ["Example Alpha", "Example Beta"])
        self.assertGreater(result["matches"][0]["distance_from_anchor_m"],
                           result["matches"][1]["distance_from_anchor_m"])

    def test_matches_source_candidates_by_name_and_coordinates_for_each_anchor(self):
        rows = [
            {"anchor_lat": 40.0, "anchor_lon": -88.0, "candidate_name": "Sample Cafe",
             "candidate_lat": 40.0001, "candidate_lon": -88.0},
            {"anchor_lat": 40.0002, "anchor_lon": -88.0, "candidate_name": "Sample Cafe",
             "candidate_lat": 40.0001, "candidate_lon": -88.0},
        ]
        object_data = {"type": "node", "id": 17, "lat": 40.0001, "lon": -88.0,
                       "tags": {"amenity": "cafe", "name": "Sample Cafe"}}
        history = (
            {"version": 1, "timestamp": "2022-01-01T00:00:00Z",
             "tags": {"amenity": "cafe", "name": "Sample Cafe"}},
            {"version": 2, "timestamp": "2023-01-01T00:00:00Z",
             "tags": {"disused:amenity": "cafe", "name": "Sample Cafe"}},
            {"version": 3, "timestamp": "2024-01-01T00:00:00Z",
             "tags": {"amenity": "cafe", "name": "Replacement Cafe"}},
        )
        with patch("smart_city_agentic_tree_rag.tools.osm_category_evidence._map_elements",
                   return_value=[object_data]), patch(
            "smart_city_agentic_tree_rag.tools.osm_category_evidence._history", return_value=history
        ):
            result = verify_ranked_candidates("What cafe is nearby?", rows)

        self.assertEqual(result["status"], "verified")
        self.assertEqual(len(result["matches"]), 2)
        self.assertEqual({item["candidate_name"] for item in result["matches"]}, {"Sample Cafe"})
        self.assertEqual({item["category_rank_for_anchor"] for item in result["matches"]}, {1})
        self.assertEqual(
            {version["lifecycle_status"] for version in result["matches"][0]["history_versions"]},
            {"active", "disused"},
        )

    def test_no_unverified_name_based_category_when_api_fails(self):
        rows = [{"anchor_lat": 40.0, "anchor_long": -88.0, "candidate_name": "Sample Cafe",
                 "candidate_lat": 40.0001, "candidate_long": -88.0}]
        with patch("smart_city_agentic_tree_rag.tools.osm_category_evidence._map_elements",
                   side_effect=TimeoutError("test timeout")):
            result = verify_ranked_candidates("What cafe is nearby?", rows)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["matches"], [])
        self.assertIn("No category was inferred", result["limitations"][1])


if __name__ == "__main__":
    unittest.main()
