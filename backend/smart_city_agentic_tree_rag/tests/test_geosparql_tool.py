"""Source-bound query execution and planner/agent integration regressions."""
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from smart_city_agentic_tree_rag.agent.main_agent import MainAgent
from smart_city_agentic_tree_rag.query_tree.planner import Planner
from smart_city_agentic_tree_rag.query_tree.query_tree import QueryTree
from smart_city_agentic_tree_rag.tools.geosparql_tool import GeoSPARQLTool
from smart_city_agentic_tree_rag.tools.registry import ToolRegistry


class GeoSPARQLTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.source = root / "entities.csv"
        self.source.write_text("Name,Lat,Long\nX,1,2\n")
        self.manifest = {"endpoint": "http://127.0.0.1:3031/benchmark/sparql",
            "status": "loaded", "engine": "Apache Jena", "graph_iri": "urn:test:source",
            "geometry_crs": None, "predicate_schema": {"urn:test:name": "raw source name"},
            "sources": [{"path": str(self.source),
                         "sha256": hashlib.sha256(self.source.read_bytes()).hexdigest()}]}
        self.path = root / "manifest.json"
        self.save_manifest()
        self.pointers = [{"type": "geosparql", "path": str(self.source), "geosparql_manifest": str(self.path)}]
        self.tool = GeoSPARQLTool(self.manifest["endpoint"], max_rows=1)
        self.query = "SELECT ?name WHERE {?s <urn:test:name> ?name} LIMIT 1"

    def save_manifest(self):
        self.path.write_text(json.dumps(self.manifest))

    def test_graph_scope_overrides_and_updates_are_rejected(self):
        for query in (
            "INSERT DATA {<urn:a> <urn:b> <urn:c>}",
            "SELECT * WHERE {SERVICE <http://elsewhere/> {?s ?p ?o}}",
            "SELECT * FROM <urn:other> WHERE {?s ?p ?o}",
            "SELECT * WHERE {GRAPH <urn:other> {?s ?p ?o}}",
        ):
            with self.subTest(query=query), self.assertRaises(Exception):
                self.tool.validate_query(query, self.manifest)

    def test_keyword_inside_string_does_not_trigger_false_rejection(self):
        self.assertEqual(self.tool.validate_query(
            'SELECT ?label WHERE { BIND("SERVICE FROM GRAPH" AS ?label) }', self.manifest), "SelectQuery")

    def test_unverified_crs_blocks_spatial_function(self):
        query = "PREFIX geof:<http://www.opengis.net/def/function/geosparql/> SELECT (geof:distance(?a,?b,?unit) AS ?d) WHERE {?s ?p ?a}"
        with self.assertRaisesRegex(ValueError, "verified geometry CRS"):
            self.tool.validate_query(query, self.manifest)
        self.manifest["geometry_crs"] = "http://www.opengis.net/def/crs/OGC/1.3/CRS84"
        self.assertEqual(self.tool.validate_query(query, self.manifest), "SelectQuery")

    def test_arbitrary_extension_function_is_rejected(self):
        with self.assertRaises(PermissionError):
            self.tool.validate_query("SELECT (<java:evil>(?s) AS ?x) WHERE {?s ?p ?o}", self.manifest)

    def test_source_drift_is_rejected(self):
        self.source.write_text("Changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.tool.binding(self.pointers)

    def test_manifest_cannot_bind_another_retrieved_source(self):
        other = [{**self.pointers[0], "path": str(self.source.parent / "another.csv")}]
        with self.assertRaisesRegex(ValueError, "provenance differs"):
            self.tool.binding(other)

    def test_empty_select_and_false_ask_are_distinct_domain_results(self):
        with patch("smart_city_agentic_tree_rag.tools.geosparql_tool.urlopen",
                   return_value=io.BytesIO(json.dumps({"results": {"bindings": []}}).encode())):
            self.assertEqual(self.tool.execute_sparql(self.query, self.pointers)["status"], "no_match")
        with patch("smart_city_agentic_tree_rag.tools.geosparql_tool.urlopen",
                   return_value=io.BytesIO(b'{"boolean":false}')):
            result = self.tool.execute_sparql("ASK {?s ?p ?o}", self.pointers)
            self.assertEqual(result["status"], "completed")
            self.assertFalse(result["data"]["sparql_result"]["boolean"])

    def test_oversized_result_fails_instead_of_returning_partial_rows(self):
        response = {"results": {"bindings": [{"name": {"value": "A"}}, {"name": {"value": "B"}}]}}
        with patch("smart_city_agentic_tree_rag.tools.geosparql_tool.urlopen",
                   return_value=io.BytesIO(json.dumps(response).encode())):
            with self.assertRaisesRegex(ValueError, "row limit"):
                self.tool.execute_sparql(self.query, self.pointers)

    def test_main_agent_calls_registered_tool_with_declared_binding(self):
        registry = ToolRegistry()
        registry.register(self.tool)
        from smart_city_agentic_tree_rag.tools.table_tool import TableTool
        registry.register(TableTool())
        agent = MainAgent(registry, llm_client=object())
        node = {"node_id": "q1", "query": "Read the source name", "target": self.source.name,
                "expected_tool": "geosparql", "task_kind": "retrieve", "inputs": []}
        retrieved = {"retrieved_sources": [{"node_id": "d1", "pointers": self.pointers}]}
        response = {"results": {"bindings": [{"name": {"type": "literal", "value": "X"}}]}}
        spec = {"operation": "select", "select_predicates": ["urn:test:name"], "filters": [],
                "reference_filters": [], "reference_subject": "", "exclude_reference": False,
                "limit": 1, "reason": "Read the observed name predicate."}
        with patch("smart_city_agentic_tree_rag.llm_mode.invoke_llm",
                   return_value=SimpleNamespace(content=json.dumps(spec))), \
             patch("smart_city_agentic_tree_rag.tools.geosparql_tool.urlopen",
                   return_value=io.BytesIO(json.dumps(response).encode())) as http:
            result = agent.execute_tool("Read the source name", node, retrieved)
        self.assertEqual(result["tool_used"], "geosparql")
        self.assertEqual(result["data"]["rows"], [{"name": "X"}])
        self.assertIn(b"default-graph-uri=urn%3Atest%3Asource", http.call_args.args[0].data)

    def test_metric_radius_routing_respects_planner_tool_choice(self):
        geometry = "http://www.opengis.net/ont/geosparql#asWKT"
        self.manifest["geometry_crs"] = "http://www.opengis.net/def/crs/OGC/1.3/CRS84"
        self.manifest["predicate_schema"][geometry] = "explicit WKT geometry"
        self.save_manifest()
        registry = ToolRegistry()
        registry.register(self.tool)
        from smart_city_agentic_tree_rag.tools.table_tool import TableTool
        registry.register(TableTool())
        agent = MainAgent(registry, llm_client=object())
        node = {"query": "Compute candidate distance and retain points within 100 metres.",
                "expected_tool": "table",
                "target": self.source.name}
        sources = [{"pointers": self.pointers}]
        with patch.dict("os.environ", {"CITY_GEOSPARQL_ENDPOINT": self.manifest["endpoint"]}):
            selected = agent._select_tool(
                "Which places are within 100m of X?", node, sources)
        self.assertEqual(selected, "table")

    def test_structured_compiler_quotes_literals_without_query_injection(self):
        spec = {"operation": "select", "select_predicates": ["urn:test:name"],
                "filters": [{"predicate": "urn:test:name", "value": 'X" } SERVICE <http://elsewhere/> {',
                             "value_kind": "literal"}],
                "reference_filters": [], "reference_subject": "", "exclude_reference": False,
                "limit": 1, "reason": "An exact source string lookup."}
        sparql = self.tool.compile_spec(spec, self.manifest)
        self.assertEqual(self.tool.validate_query(sparql, self.manifest), "SelectQuery")

    def test_metric_radius_is_compiled_as_a_metre_filter(self):
        self.manifest["geometry_crs"] = "http://www.opengis.net/def/crs/OGC/1.3/CRS84"
        self.manifest["predicate_schema"]["http://www.opengis.net/ont/geosparql#asWKT"] = "explicit WKT geometry"
        spec = {"operation": "distance", "select_predicates": ["urn:test:name"], "filters": [],
                "reference_filters": [{"predicate": "urn:test:name", "value": "X", "value_kind": "literal"}],
                "reference_subject": "", "exclude_reference": True, "limit": 1,
                "reason": "Find records within the requested radius.", "max_distance_metres": 100}
        sparql = self.tool.compile_spec(spec, self.manifest)
        self.assertIn("FILTER(?distance_metres <= 100)", sparql)
        self.assertEqual(self.tool.validate_query(sparql, self.manifest), "SelectQuery")

    def test_metric_radius_prefilters_large_point_graph_before_exact_distance(self):
        geo = "http://www.opengis.net/ont/geosparql#asWKT"
        self.manifest["geometry_crs"] = "http://www.opengis.net/def/crs/OGC/1.3/CRS84"
        self.manifest["geometry_columns"] = ["Lat", "Long"]
        self.manifest["geometry_extent"] = {"min_lat": 40, "max_lat": 45,
                                             "min_lon": -90, "max_lon": -85}
        self.manifest["predicate_schema"].update({
            geo: "explicit WKT geometry",
            "urn:ioc:column:Lat": "original Lat column, string",
            "urn:ioc:column:Long": "original Long column, string",
        })
        self.save_manifest()
        spec = {"operation": "distance", "select_predicates": ["urn:test:name"], "filters": [],
                "reference_filters": [{"predicate": "urn:test:name", "value": "X", "value_kind": "literal"}],
                "reference_subject": "", "exclude_reference": True, "limit": 1,
                "reason": "Find records within the requested radius.", "max_distance_metres": 100}
        sparql = self.tool.compile_spec(spec, self.manifest)
        self.assertIn("SELECT ?row ?wkt ?reference_wkt ?field_0 WHERE", sparql)
        self.assertIn("FILTER(ABS(?candidate_lat - ?reference_lat)", sparql)
        self.assertIn("FILTER(ABS(?candidate_lon - ?reference_lon)", sparql)
        self.assertIn("FILTER(?distance_metres <= 100)", sparql)
        self.assertEqual(self.tool.validate_query(sparql, self.manifest), "SelectQuery")

    def test_structured_compiler_rejects_invented_predicates(self):
        spec = {"operation": "select", "select_predicates": ["urn:invented:category"], "filters": [],
                "reference_filters": [], "reference_subject": "", "exclude_reference": False,
                "limit": 1, "reason": "Invalid source schema."}
        with self.assertRaises(Exception):
            self.tool.compile_spec(spec, self.manifest)

    def test_planner_schemas_and_query_nodes_accept_geosparql(self):
        for schema in (Planner._fast_plan_json_schema(), Planner._report_plan_json_schema()):
            self.assertIn("geosparql", schema["properties"]["nodes"]["items"]["properties"]["expected_tool"]["enum"])
        tree = QueryTree("Read mapped RDF")
        node_id = tree.add_node("Read mapped RDF", expected_tool="geosparql", parent_id=tree.root_id)
        self.assertEqual(tree.get_node(node_id).expected_tool, "geosparql")


if __name__ == "__main__":
    unittest.main()
