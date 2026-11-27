import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from smart_city_agentic_tree_rag.tools.text2sql import Text2SQLExecutor


class Text2SQLRepairTests(unittest.TestCase):
    def test_literal_haversine_reference_requires_an_explicit_coordinate_pair(self):
        sql = ("SELECT haversine_m(CAST(Lat AS DOUBLE), CAST(Long AS DOUBLE), "
               "41.7080, -87.6540) FROM source_1")
        self.assertTrue(Text2SQLExecutor._has_unstated_haversine_reference(
            sql, "junction of 103rd Street and 104th Street"))
        self.assertFalse(Text2SQLExecutor._has_unstated_haversine_reference(
            sql, "use coordinates 41.7080, -87.6540"))
        self.assertTrue(Text2SQLExecutor._has_unstated_haversine_reference(
            sql, "coordinates 41.7080 and -87.6540"))

    def test_source_bound_haversine_reference_is_not_treated_as_a_literal(self):
        sql = "SELECT haversine_m(a.Lat, a.Long, b.Lat, b.Long) FROM source_1 a JOIN source_1 b ON true"
        self.assertFalse(Text2SQLExecutor._has_unstated_haversine_reference(
            sql, "find the nearest point to a named anchor"))

    def test_unstated_haversine_reference_never_reaches_duckdb(self):
        sql = ("SELECT Name, Lat, Long FROM source_1 ORDER BY "
               "haversine_m(CAST(Lat AS DOUBLE), CAST(Long AS DOUBLE), 41.7080, -87.6540) LIMIT 1")
        response = SimpleNamespace(content=json.dumps(
            {"operation": "query", "sql": sql, "reason": "Rank nearest candidates."}))
        with TemporaryDirectory() as directory, patch.dict(os.environ, {
                "CITY_DATA_DIR": directory, "CITY_TEXT2SQL_MAX_REPAIRS": "0"}):
            source = Path(directory) / "points.csv"
            source.write_text("Name,Lat,Long\nExample College,41.7,-87.6\n", encoding="utf-8")
            with patch("smart_city_agentic_tree_rag.tools.text2sql.invoke_llm", return_value=response):
                result = Text2SQLExecutor(object()).execute(
                    "Branch task: Rank nearest candidates by Haversine distance.", "points.csv",
                    [{"path": str(source)}],
                    original_query="Which college is nearest to the junction of 103rd Street and 104th Street?")
        self.assertEqual(result["status"], "unsupported_operation")
        self.assertEqual(result["data"]["row_count"], 0)
        self.assertIn("not stated by the user", result["data"]["tables"][0]["reason"])

    def test_source_column_select_without_from_is_bound_to_original_csv(self):
        generated = SimpleNamespace(content=json.dumps(
            {"operation": "query", "sql": "SELECT DISTINCT amenity", "reason": "List observed labels."}))
        with TemporaryDirectory() as directory, patch.dict(os.environ, {"CITY_DATA_DIR": directory}):
            source = Path(directory) / "labels.csv"
            source.write_text("amenity\ncafe\natm\ncafe\n", encoding="utf-8")
            with patch("smart_city_agentic_tree_rag.tools.text2sql.invoke_llm", return_value=generated) as llm:
                result = Text2SQLExecutor(object()).execute(
                    "List distinct amenity labels.", "labels.csv", [{"path": str(source)}])
        self.assertEqual(result["status"], "completed", result)
        self.assertEqual({row["amenity"] for row in result["data"]["rows"]}, {"cafe", "atm"})
        self.assertEqual(llm.call_count, 1)

    def test_query_without_bound_source_reference_is_repaired(self):
        response = lambda sql: SimpleNamespace(content=json.dumps(
            {"operation": "query", "sql": sql, "reason": "Measure cafe label rows."}))
        with TemporaryDirectory() as directory, patch.dict(os.environ, {"CITY_DATA_DIR": directory,
                                                                        "CITY_TEXT2SQL_MAX_REPAIRS": "1"}):
            source = Path(directory) / "labels.csv"
            source.write_text("amenity\ncafe\natm\n", encoding="utf-8")
            with patch("smart_city_agentic_tree_rag.tools.text2sql.invoke_llm",
                       side_effect=[response("SELECT 0 AS cafe_count"),
                                    response("SELECT COUNT(*) AS cafe_count FROM source_1 WHERE amenity='cafe'")]) as llm:
                result = Text2SQLExecutor(object()).execute(
                    "Count rows labeled cafe.", "labels.csv", [{"path": str(source)}])
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["data"]["rows"][0]["cafe_count"], 1)
        self.assertEqual(llm.call_count, 2)
        self.assertIn("did not read the bound CSV source", llm.call_args.args[1])

    def test_mixed_schema_and_value_inspection_is_repaired_as_a_data_query(self):
        inspected = SimpleNamespace(content=json.dumps(
            {"operation": "inspect", "sql": None, "reason": "Inspect columns and labels."}))
        queried = SimpleNamespace(content=json.dumps(
            {"operation": "query", "sql": "SELECT COUNT(*) AS matching_labels FROM source_1 WHERE LOWER(amenity) = 'cafe'",
             "reason": "Measure whether the requested label occurs."}))
        with TemporaryDirectory() as directory, patch.dict(os.environ, {"CITY_DATA_DIR": directory}):
            source = Path(directory) / "labels.csv"
            source.write_text("amenity\ncafe\natm\n", encoding="utf-8")
            with patch("smart_city_agentic_tree_rag.tools.text2sql.invoke_llm",
                       side_effect=[inspected, queried]) as llm:
                result = Text2SQLExecutor(object()).execute(
                    "Inspect labels.csv: report columns and whether 'cafe' occurs among values.",
                    "labels.csv", [{"path": str(source)}])
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["data"]["rows"][0]["matching_labels"], 1)
        self.assertEqual(llm.call_count, 2)
        self.assertIn("both source/schema facts and an observed value", llm.call_args.args[1])

    def test_oversized_spatial_candidate_request_repairs_to_bounded_sql(self):
        unsupported = SimpleNamespace(content=json.dumps(
            {"operation": "unsupported", "sql": None, "reason": "The full source exceeds the result cap."}))
        sql = (
            "WITH anchors AS (SELECT Name AS anchor_name, CAST(Lat AS DOUBLE) AS anchor_lat, "
            "CAST(Long AS DOUBLE) AS anchor_lon FROM source_1 WHERE Name='Example Stop'), ranked AS ("
            "SELECT a.anchor_name,a.anchor_lat,a.anchor_lon,c.Name AS candidate_name,"
            "CAST(c.Lat AS DOUBLE) AS candidate_lat,CAST(c.Long AS DOUBLE) AS candidate_lon,"
            "SQRT(POWER(CAST(c.Lat AS DOUBLE)-a.anchor_lat,2)+"
            "POWER(CAST(c.Long AS DOUBLE)-a.anchor_lon,2)) AS distance "
            "FROM anchors a CROSS JOIN source_1 c WHERE c.Name<>a.anchor_name "
            "QUALIFY ROW_NUMBER() OVER (PARTITION BY a.anchor_lat,a.anchor_lon ORDER BY distance)<=100) "
            "SELECT * FROM ranked ORDER BY anchor_lat,anchor_lon,distance"
        )
        corrected = SimpleNamespace(content=json.dumps(
            {"operation": "query", "sql": sql, "reason": "Return bounded nearest candidates."}))
        with TemporaryDirectory() as directory, patch.dict(os.environ, {"CITY_DATA_DIR": directory,
                                                                        "CITY_TEXT2SQL_MAX_REPAIRS": "1"}):
            source = Path(directory) / "points.csv"
            source.write_text("Name,Lat,Long\nExample Stop,40,-88\nExample Cafe,40.0001,-88\n",
                              encoding="utf-8")
            with patch("smart_city_agentic_tree_rag.tools.text2sql.invoke_llm",
                       side_effect=[unsupported, corrected]) as llm:
                result = Text2SQLExecutor(object()).execute(
                    "Retrieve coordinate-bearing candidates around Example Stop so they can be ranked by distance.",
                    "points.csv", [{"path": str(source)}],
                    original_query="What is the nearest cafe to Example Stop?")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["data"]["rows"][0]["candidate_name"], "Example Cafe")
        self.assertEqual(llm.call_count, 2)
        self.assertIn("Do not retrieve the entire source as rows", llm.call_args.args[1])

    def test_anchor_identity_predicate_is_repaired_before_returning_empty_candidates(self):
        bad_sql = (
            "WITH anchors AS (SELECT Name AS anchor_name, CAST(Lat AS DOUBLE) AS anchor_lat, "
            "CAST(Long AS DOUBLE) AS anchor_lon FROM source_1 WHERE Name='Example Stop'), "
            "candidates AS (SELECT Name AS candidate_name, CAST(Lat AS DOUBLE) AS candidate_lat, "
            "CAST(Long AS DOUBLE) AS candidate_lon FROM source_1) "
            "SELECT * FROM anchors a CROSS JOIN candidates c "
            "WHERE c.candidate_name IS NOT DISTINCT FROM a.anchor_name")
        good_sql = bad_sql.replace("c.candidate_name IS NOT DISTINCT FROM a.anchor_name",
                                   "c.candidate_name IS DISTINCT FROM a.anchor_name")
        response = lambda sql: SimpleNamespace(content=json.dumps(
            {"operation": "query", "sql": sql, "reason": "Rank coordinate candidates."}))
        with TemporaryDirectory() as directory, patch.dict(os.environ, {
                "CITY_DATA_DIR": directory, "CITY_TEXT2SQL_MAX_REPAIRS": "1"}):
            source = Path(directory) / "points.csv"
            source.write_text("Name,Lat,Long\nExample Stop,40,-88\nExample Cafe,40.0001,-88\n",
                              encoding="utf-8")
            with patch("smart_city_agentic_tree_rag.tools.text2sql.invoke_llm",
                       side_effect=[response(bad_sql), response(good_sql)]) as llm:
                result = Text2SQLExecutor(object()).execute(
                    "Find nearest candidates around Example Stop.", "points.csv", [{"path": str(source)}])
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["data"]["rows"][0]["candidate_name"], "Example Cafe")
        self.assertEqual(llm.call_count, 2)
        self.assertIn("Candidate-name equality to the anchor selects the anchor row itself", llm.call_args.args[1])

    def test_execution_error_keeps_retry_budget_after_semantic_correction(self):
        response = lambda operation, sql, reason: SimpleNamespace(content=json.dumps(
            {"operation": operation, "sql": sql, "reason": reason}))
        with TemporaryDirectory() as directory, patch.dict(os.environ, {
                "CITY_DATA_DIR": directory, "CITY_TEXT2SQL_MAX_REPAIRS": "1"}):
            source = Path(directory) / "points.csv"
            source.write_text("Name,Lat,Long\nExample Stop,40,-88\n", encoding="utf-8")
            with patch("smart_city_agentic_tree_rag.tools.text2sql.invoke_llm", side_effect=[
                    response("unsupported", None, "Initial spatial SQL needs correction."),
                    response("query", "SELECT 1 AS result", "Spatial calculation."),
                    response("query", "SELECT Name FROM source_1", "Read from the bound CSV.")]) as llm:
                result = Text2SQLExecutor(object()).execute(
                    "Find the nearest candidate to Example Stop.", "points.csv", [{"path": str(source)}])
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["data"]["rows"][0]["Name"], "Example Stop")
        self.assertEqual(llm.call_count, 3)

    def test_spatial_parent_context_does_not_turn_non_coordinate_vocabulary_inspection_into_spatial_sql(self):
        inspected = SimpleNamespace(content=json.dumps(
            {"operation": "inspect", "sql": None, "reason": "Inspect the vocabulary schema."}))
        queried = SimpleNamespace(content=json.dumps(
            {"operation": "query", "sql": "SELECT COUNT(DISTINCT amenity) AS distinct_label_count FROM source_1",
             "reason": "Count the observed category labels."}))
        with TemporaryDirectory() as directory, patch.dict(os.environ, {"CITY_DATA_DIR": directory}):
            source = Path(directory) / "amenities.csv"
            source.write_text("amenity\ncafe\natm\n", encoding="utf-8")
            with patch("smart_city_agentic_tree_rag.tools.text2sql.invoke_llm",
                       side_effect=[inspected, queried]) as llm:
                result = Text2SQLExecutor(object()).execute(
                    "Inspect amenities.csv: list columns and distinct label count.", "amenities.csv",
                    [{"path": str(source)}],
                    original_query="What are the amenities within 100m of L1A?")
        prompt = llm.call_args.args[1]
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["data"]["rows"][0]["distinct_label_count"], 2)
        self.assertNotIn("haversine_m", result["data"]["sql_by_table"]["amenities.csv"])
        self.assertIn("Branch operation: Inspect amenities.csv", prompt)
        self.assertNotIn("candidate_name", prompt)
        self.assertNotIn("rank up to 100", prompt)

    def test_invented_anchor_coordinates_are_returned_to_longcat_for_repair(self):
        valid = ("SELECT a.Name AS anchor_name, CAST(a.Lat AS DOUBLE) AS anchor_lat, "
                 "CAST(a.Long AS DOUBLE) AS anchor_lon, c.Name AS candidate_name, "
                 "CAST(c.Lat AS DOUBLE) AS candidate_lat, CAST(c.Long AS DOUBLE) AS candidate_lon, "
                 "abs(CAST(c.Lat AS DOUBLE)-CAST(a.Lat AS DOUBLE)) AS distance "
                 "FROM source_1 a CROSS JOIN source_1 c WHERE a.Name='Example Stop' AND c.Name<>a.Name")
        invalid = valid.replace("CAST(a.Lat AS DOUBLE) AS anchor_lat", "40.5 AS anchor_lat")
        response = lambda sql: SimpleNamespace(content=json.dumps(
            {"operation": "query", "sql": sql, "reason": "Nearby candidates"}))
        with TemporaryDirectory() as directory, patch.dict(os.environ, {"CITY_DATA_DIR": directory,
                                                                        "CITY_TEXT2SQL_MAX_REPAIRS": "3"}):
            source = Path(directory) / "points.csv"
            source.write_text("Name,Lat,Long\nExample Stop,40,-88\nExample Cafe,40.0001,-88\n", encoding="utf-8")
            with patch("smart_city_agentic_tree_rag.tools.text2sql.invoke_llm",
                       side_effect=[response(invalid), response(valid)]) as llm:
                result = Text2SQLExecutor(object()).execute(
                    "What cafe is nearest to Example Stop?", "points.csv", [{"path": str(source)}])
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["data"]["rows"][0]["anchor_lat"], 40)
        self.assertEqual(llm.call_count, 2)
        self.assertIn("Coordinate provenance:", llm.call_args.args[1])

    def test_category_name_candidate_filter_is_repaired_using_original_spatial_request(self):
        initial_sql = "SELECT Name, Lat, Long FROM source_1 WHERE LOWER(Name) LIKE '%dentist%'"
        response = lambda operation, sql, reason: SimpleNamespace(content=json.dumps(
            {"operation": operation, "sql": sql, "reason": reason}))
        repaired_sql = (
            "WITH anchors AS (SELECT Name AS anchor_name, Lat AS anchor_lat, Long AS anchor_lon "
            "FROM source_1 WHERE Name='Catfish'), ranked AS (SELECT a.anchor_name,a.anchor_lat,a.anchor_lon, "
            "c.Name AS candidate_name,c.Lat AS candidate_lat,c.Long AS candidate_lon, "
            "SQRT(POWER(CAST(c.Lat AS DOUBLE)-CAST(a.anchor_lat AS DOUBLE),2)+"
            "POWER(CAST(c.Long AS DOUBLE)-CAST(a.anchor_lon AS DOUBLE),2)) AS distance "
            "FROM anchors a CROSS JOIN source_1 c WHERE c.Name <> a.anchor_name "
            "QUALIFY ROW_NUMBER() OVER (PARTITION BY a.anchor_lat,a.anchor_lon ORDER BY distance)<=100) "
            "SELECT * FROM ranked ORDER BY anchor_lat,anchor_lon,distance"
        )
        with TemporaryDirectory() as directory, patch.dict(os.environ, {"CITY_DATA_DIR": directory,
                                                                        "CITY_TEXT2SQL_MAX_REPAIRS": "3"}):
            source = Path(directory) / "points.csv"
            source.write_text('Name,Lat,Long\nCatfish,41.7186861,-87.945732\n"Ausrine Schneider, DDS",41.7185067,-87.9457775\n',
                              encoding="utf-8")
            with patch("smart_city_agentic_tree_rag.tools.text2sql.invoke_llm",
                       side_effect=[response("query", initial_sql, "Name lookup"),
                                    response("query", repaired_sql, "Coordinate-ranked candidates")]) as llm:
                result = Text2SQLExecutor(object()).execute(
                    "SELECT Name, Lat, Long FROM source_1 WHERE LOWER(Name) LIKE '%dentist%'",
                    "points.csv", [{"path": str(source)}],
                    original_query="What dentist neighbors Catfish?")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["data"]["rows"][0]["candidate_name"], "Ausrine Schneider, DDS")
        self.assertEqual(llm.call_count, 2)
        self.assertIn("What dentist neighbors Catfish?", llm.call_args_list[0].args[1])

    def test_missing_category_does_not_block_measured_coordinate_candidates(self):
        unsupported = SimpleNamespace(content=json.dumps({"operation": "unsupported", "sql": None,
                                                          "reason": "No category column exists."}))
        sql = ("WITH anchors AS (SELECT * FROM source_1 WHERE Name='Example Stop') "
               "SELECT a.Name AS anchor_name, a.Lat AS anchor_lat, a.Long AS anchor_lon, "
               "c.Name AS candidate_name, c.Lat AS candidate_lat, c.Long AS candidate_lon, "
               "abs(cast(c.Lat AS DOUBLE)-cast(a.Lat AS DOUBLE)) AS distance "
               "FROM anchors a CROSS JOIN source_1 c WHERE c.Name <> a.Name "
               "QUALIFY ROW_NUMBER() OVER (PARTITION BY a.Lat,a.Long ORDER BY distance)<=100")
        corrected = SimpleNamespace(content=json.dumps({"operation": "query", "sql": sql,
                                                        "reason": "Coordinate candidates for independent category verification."}))
        with TemporaryDirectory() as directory, patch.dict(os.environ, {"CITY_DATA_DIR": directory,
                                                                        "CITY_TEXT2SQL_MAX_REPAIRS": "3"}):
            source = Path(directory) / "points.csv"
            source.write_text("Name,Lat,Long\nExample Stop,40,-88\nExample Alpha,40.0001,-88\n", encoding="utf-8")
            with patch("smart_city_agentic_tree_rag.tools.text2sql.invoke_llm",
                       side_effect=[unsupported, corrected]) as llm:
                result = Text2SQLExecutor(object()).execute(
                    "What cafe is next to Example Stop?", "points.csv", [{"path": str(source)}])
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["data"]["rows"][0]["candidate_name"], "Example Alpha")
        self.assertEqual(llm.call_count, 2)

    def test_zero_match_spatial_anchor_lookup_is_rewritten_against_source_names(self):
        response = lambda sql: SimpleNamespace(content=json.dumps(
            {"operation": "query", "sql": sql, "reason": "Resolve anchor from observed names."}))
        exact_sql = ("SELECT Name AS anchor_name, CAST(Lat AS DOUBLE) AS anchor_lat, "
                     "CAST(Long AS DOUBLE) AS anchor_lon FROM source_1 WHERE Name='Example Road & Main'")
        normalized_sql = ("SELECT Name AS anchor_name, CAST(Lat AS DOUBLE) AS anchor_lat, "
                          "CAST(Long AS DOUBLE) AS anchor_lon FROM source_1 "
                          "WHERE LOWER(Name) LIKE '%main street and example road%'")
        with TemporaryDirectory() as directory, patch.dict(os.environ, {
                "CITY_DATA_DIR": directory, "CITY_TEXT2SQL_MAX_REPAIRS": "2"}):
            source = Path(directory) / "points.csv"
            source.write_text("Name,Lat,Long\nMain Street and Example Road,40,-88\n", encoding="utf-8")
            with patch("smart_city_agentic_tree_rag.tools.text2sql.invoke_llm",
                       side_effect=[response(exact_sql), response(normalized_sql)]) as llm:
                result = Text2SQLExecutor(object()).execute(
                    "Resolve the coordinates of the intersection Example Road and Main Street.",
                    "points.csv", [{"path": str(source)}],
                    original_query="Which cafe is closest to the intersection of Example Road and Main Street?")
        self.assertEqual(result["status"], "completed", result)
        self.assertEqual(result["data"]["rows"][0]["anchor_name"], "Main Street and Example Road")
        self.assertEqual(llm.call_count, 2)
        self.assertIn("returned zero rows", llm.call_args_list[1].args[1])

    def test_semantic_repairs_are_limited_to_three(self):
        unsupported = SimpleNamespace(content=json.dumps({"operation": "unsupported", "sql": None,
                                                          "reason": "No category column exists."}))
        with TemporaryDirectory() as directory, patch.dict(os.environ, {"CITY_DATA_DIR": directory,
                                                                        "CITY_TEXT2SQL_MAX_REPAIRS": "3"}):
            source = Path(directory) / "points.csv"
            source.write_text("Name,Lat,Long\nExample Stop,40,-88\n", encoding="utf-8")
            with patch("smart_city_agentic_tree_rag.tools.text2sql.invoke_llm", return_value=unsupported) as llm:
                result = Text2SQLExecutor(object()).execute(
                    "What cafe is next to Example Stop?", "points.csv", [{"path": str(source)}])
        self.assertEqual(result["status"], "unsupported_operation")
        self.assertEqual(llm.call_count, 4)  # initial generation plus three corrections

    def test_parser_preflight_error_enters_same_provider_repair_loop(self):
        invalid_sql = ("WITH anchors AS (SELECT * FROM source_1 WHERE Name='Example Stop') "
                       "SELECT a.Name AS anchor_name, a.Lat AS anchor_lat, a.Long AS anchor_lon, "
                       "c.Name AS candidate_name, c.Lat AS candidate_lat, c.Long AS candidate_lon, "
                       "abs(cast(c.Lat AS DOUBLE)-cast(a.Lat AS DOUBLE)) AS distance "
                       "FROM anchors a CROSS JOIN source_1 c WHERE c.Name <> a.Name "
                       "QUALIFY ROW_NUMBER() OVER (PART BY a.Lat,a.Long ORDER BY distance)<=100")
        corrected_sql = invalid_sql.replace("OVER (PART BY", "OVER (PARTITION BY")
        def response(sql, reason):
            return SimpleNamespace(content=json.dumps({"operation": "query", "sql": sql, "reason": reason}))
        with TemporaryDirectory() as directory, patch.dict(os.environ, {"CITY_DATA_DIR": directory,
                                                                        "CITY_TEXT2SQL_MAX_REPAIRS": "3"}):
            source = Path(directory) / "points.csv"
            source.write_text("Name,Lat,Long\nExample Stop,40,-88\nExample Alpha,40.0001,-88\n", encoding="utf-8")
            with patch("smart_city_agentic_tree_rag.tools.text2sql.invoke_llm",
                       side_effect=[response(invalid_sql, "Initial SQL"), response(corrected_sql, "Syntax repaired")]) as llm:
                result = Text2SQLExecutor(object()).execute(
                    "Find nearest candidates east of Example Stop", "points.csv", [{"path": str(source)}])
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["data"]["rows"][0]["candidate_name"], "Example Alpha")
        self.assertEqual(llm.call_count, 2)


if __name__ == "__main__":
    unittest.main()






