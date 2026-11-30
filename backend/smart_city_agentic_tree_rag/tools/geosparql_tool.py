"""Read-only, source-bound SPARQL queries executed by GeoSPARQL Fuseki.

RDFLib parses queries locally; Apache Jena executes them. No Python spatial
substitute or inferred CRS/category facts are introduced by this adapter.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import socket
import time
from pathlib import Path
from threading import Lock
from urllib.parse import quote, urlencode, urlsplit
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .registry import ToolInterface


GEOF = "http://www.opengis.net/def/function/geosparql/"
FUNCTIONS = {GEOF + name for name in (
    "sfWithin", "sfContains", "sfIntersects", "sfDisjoint", "sfEquals", "sfTouches",
    "sfOverlaps", "sfCrosses", "distance", "getSRID", "isEmpty", "isSimple",
)}
_PARSE_LOCK = Lock()


class GeoSPARQLTool(ToolInterface):
    name = "geosparql"
    description = ("Query an explicitly mapped RDF source through Apache Jena GeoSPARQL: "
                   "read-only SELECT/ASK, semantic relations, and verified-CRS WKT spatial functions.")
    input_contract = {"pointer_type": "geosparql", "binding": "geosparql_manifest",
                      "source_scope": "exactly one verified RDF graph", "query": "branch task"}
    output_contract = {"data": "SPARQL rows/boolean, query, graph, source provenance", "status": "completed|no_match"}

    def __init__(self, endpoint: str, timeout: float = 60, max_rows: int = 2000):
        from rdflib.plugins.sparql.parser import parseQuery  # Fail at configuration time if absent.
        parsed = urlsplit(endpoint)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.query or parsed.fragment:
            raise ValueError("GeoSPARQL requires an explicit HTTP query endpoint without query/fragment.")
        if not 1 <= timeout <= 300 or not 1 <= max_rows <= 10000:
            raise ValueError("Invalid GeoSPARQL timeout/result limit.")
        self.endpoint, self.timeout, self.max_rows = endpoint, timeout, max_rows

    def binding(self, pointers: list[dict]) -> dict:
        manifests = {pointer["geosparql_manifest"] for pointer in pointers
                     if pointer.get("type") == "geosparql" and pointer.get("geosparql_manifest")}
        if len(manifests) != 1:
            raise ValueError("GeoSPARQL requires exactly one explicit source graph binding.")
        manifest = json.loads(Path(manifests.pop()).read_text(encoding="utf-8"))
        pointer_paths = {str(Path(pointer["path"]).resolve()) for pointer in pointers
                         if pointer.get("type") == "geosparql"}
        manifest_paths = {str(Path(source["path"]).resolve()) for source in manifest["sources"]}
        if pointer_paths != manifest_paths:
            raise ValueError("GeoSPARQL graph provenance differs from its retrieved source pointers.")
        if manifest["endpoint"] != self.endpoint:
            raise ValueError("GeoSPARQL source endpoint differs from the configured endpoint.")
        for source in manifest["sources"]:
            if hashlib.sha256(Path(source["path"]).read_bytes()).hexdigest() != source["sha256"]:
                raise ValueError("GeoSPARQL source changed since explicit RDF conversion.")
        if not manifest["sources"] or not manifest["graph_iri"]:
            raise ValueError("GeoSPARQL manifest lacks source provenance or graph scope.")
        if manifest.get("status") != "loaded":
            raise ValueError("GeoSPARQL RDF graph has not been explicitly loaded and verified.")
        return manifest

    @staticmethod
    def validate_query(sparql: str, manifest: dict) -> str:
        from rdflib.plugins.sparql import algebra, parser
        from rdflib.plugins.sparql.parserutils import CompValue
        # Keep RDFLib's shared parser state out of concurrent branch calls;
        # network/engine execution remains concurrent after this short section.
        with _PARSE_LOCK:
            query = algebra.translateQuery(parser.parseQuery(sparql)).algebra
        if query.name not in {"SelectQuery", "AskQuery"}:
            raise PermissionError("GeoSPARQL permits only SELECT or ASK.")

        def visit(value):
            if isinstance(value, CompValue):
                if value.name in {"Graph", "ServiceGraphPattern"}:
                    raise PermissionError("GeoSPARQL GRAPH/SERVICE overrides are forbidden; use the bound source graph.")
                if "datasetClause" in value and value["datasetClause"]:
                    raise PermissionError("GeoSPARQL FROM overrides are forbidden.")
                if value.name == "Function":
                    iri = str(value["iri"])
                    if iri.startswith(GEOF):
                        if iri not in FUNCTIONS:
                            raise ValueError(f"Unsupported GeoSPARQL function: {iri}")
                        if not manifest.get("geometry_crs"):
                            raise ValueError("GeoSPARQL spatial functions require an explicitly verified geometry CRS.")
                    elif not iri.startswith("http://www.w3.org/2001/XMLSchema#"):
                        raise PermissionError(f"Unapproved SPARQL extension function: {iri}")
                for item in value.values():
                    visit(item)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    visit(item)
        visit(query)
        return query.name

    def execute_sparql(self, sparql: str, pointers: list[dict]) -> dict:
        manifest = self.binding(pointers)
        query_type = self.validate_query(sparql, manifest)
        body = urlencode({"query": sparql, "default-graph-uri": manifest["graph_iri"],
                          "timeout": int(self.timeout * 1000)}).encode()
        request = Request(self.endpoint, data=body, headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/sparql-results+json"})
        raw = None
        last_error = None
        for attempt in range(2):
            try:
                with urlopen(request, timeout=self.timeout + 5) as response:
                    raw = response.read(16 * 1024 * 1024 + 1)
                break
            except HTTPError as exc:
                if not 500 <= exc.code < 600:
                    raise
                last_error = exc
            except (TimeoutError, socket.timeout, URLError) as exc:
                last_error = exc
            if attempt == 0:
                time.sleep(0.25)
        if raw is None:
            detail = f"{type(last_error).__name__}: {last_error}" if last_error else "unknown transport failure"
            summary = ("Apache Jena GeoSPARQL did not complete after one retry; "
                       f"this branch is incomplete ({detail}).")
            return {"tool_used": self.name, "status": "incomplete", "summary": summary,
                    "conclusion": summary,
                    "data": {"rows": [], "row_count": 0, "sparql": sparql,
                             "graph_iri": manifest["graph_iri"], "engine": manifest["engine"],
                             "sources": manifest["sources"],
                             "geometry_crs": manifest.get("geometry_crs"),
                             "limitations": manifest.get("limitations", []),
                             "transport_error": detail, "attempts": 2},
                    "evidence_gaps": [summary], "pointers": pointers}
        if len(raw) > 16 * 1024 * 1024:
            raise ValueError("GeoSPARQL response exceeds its configured byte limit; no partial answer accepted.")
        result = json.loads(raw)
        if query_type == "AskQuery":
            if not isinstance(result.get("boolean"), bool):
                raise ValueError("GeoSPARQL ASK response lacks an explicit boolean.")
            rows, status = [], "completed"
        else:
            bindings = result["results"]["bindings"]
            if len(bindings) > self.max_rows:
                raise ValueError("GeoSPARQL result exceeds its row limit; no partial answer accepted.")
            rows = [{key: value["value"] for key, value in row.items()} for row in bindings]
            status = "completed" if rows else "no_match"
        summary = (f"Apache Jena GeoSPARQL returned {len(rows)} row(s) from {manifest['graph_iri']}."
                   if query_type == "SelectQuery" else f"Apache Jena GeoSPARQL ASK returned {result['boolean']}.")
        return {"tool_used": self.name, "status": status, "summary": summary, "conclusion": summary,
                "data": {"rows": rows, "row_count": len(rows), "sparql": sparql,
                         "sparql_result": result, "graph_iri": manifest["graph_iri"],
                         "engine": manifest["engine"], "sources": manifest["sources"],
                         "geometry_crs": manifest.get("geometry_crs"),
                         "limitations": manifest.get("limitations", [])},
                "evidence_gaps": [] if status == "completed" else ["The bound RDF graph matched no rows."],
                "pointers": pointers}

    def query_spec_schema(self, manifest: dict) -> dict:
        """Constrain natural-language generation to observed predicates/operations."""
        predicates = list(manifest["predicate_schema"])
        term = {"type": "object", "additionalProperties": False, "properties": {
            "predicate": {"type": "string", "enum": predicates},
            "value": {"type": "string"}, "value_kind": {"type": "string", "enum": ["literal", "iri"]}},
            "required": ["predicate", "value", "value_kind"]}
        properties = {
            "operation": {"type": "string", "enum": ["select", "within", "intersects", "distance", "unsupported"]},
            "select_predicates": {"type": "array", "items": {"type": "string", "enum": predicates},
                                  "minItems": 1, "maxItems": len(predicates), "uniqueItems": True},
            "filters": {"type": "array", "items": term, "maxItems": 16},
            "reference_filters": {"type": "array", "items": term, "maxItems": 16},
            "reference_subject": {"type": "string"},
            "exclude_reference": {"type": "boolean"},
            "limit": {"type": "integer", "minimum": 1, "maximum": self.max_rows},
            "reason": {"type": "string", "minLength": 1},
        }
        return {"type": "object", "additionalProperties": False,
                "properties": properties, "required": list(properties)}

    def compile_spec(self, spec: dict, manifest: dict) -> str:
        """Compile the declared query method; never repair malformed free-text SQL/SPARQL."""
        from jsonschema import validate
        from rdflib import Literal, URIRef
        spec = dict(spec)
        radius_threshold = spec.pop("max_distance_metres", None)
        validate(spec, self.query_spec_schema(manifest))
        if spec["operation"] == "unsupported":
            raise ValueError(f"GeoSPARQL source/operator contract cannot answer this task: {spec['reason']}")

        def iri(value):
            if not re.match(r"^(?:https?://|urn:)", value) or re.search(r'[\s<>"{}|^`\\]', value):
                raise ValueError("Invalid IRI in GeoSPARQL structured query.")
            return URIRef(value).n3()

        geo = "http://www.opengis.net/ont/geosparql#"
        operation = spec["operation"]
        projection_patterns = []
        projected_fields = []
        for index, predicate in enumerate(spec["select_predicates"]):
            if operation != "select" and predicate == geo + "asWKT":
                # Geometry literals are an internal operand for spatial
                # functions; projecting them adds a duplicate geometry join.
                continue
            if predicate == geo + "asWKT":
                projection_patterns.append(
                    f"?row <{geo}hasGeometry> ?projection_geometry_{index} . "
                    f"?projection_geometry_{index} <{geo}asWKT> ?field_{index} ."
                )
            else:
                projection_patterns.append(f"?row {iri(predicate)} ?field_{index} .")
            projected_fields.append(f"?field_{index}")

        def filters(subject, values):
            return [f"{subject} {iri(item['predicate'])} "
                    + (iri(item["value"]) if item["value_kind"] == "iri" else Literal(item["value"]).n3())
                    + " ." for item in values]

        # An arbitrary anchor point (for example an intersection coordinate)
        # is not necessarily a feature in the CSV graph. Treat a GeoSPARQL
        # WKT reference filter as a geometry literal, not as a predicate on
        # the reference feature. The old form emitted
        # `?reference geo:asWKT ...`, although this graph stores asWKT on the
        # linked geometry node, and consequently every such query returned
        # zero rows.
        wkt_predicate = geo + "asWKT"
        reference_wkt = [item for item in spec["reference_filters"]
                         if item["predicate"] == wkt_predicate
                         and item["value_kind"] == "literal"]
        row_reference_filters = [item for item in spec["reference_filters"]
                                 if item not in reference_wkt]

        def wkt_literal(item):
            value = str(item["value"]).strip()
            crs = manifest.get("geometry_crs")
            # Source geometries are materialized with an explicit CRS prefix.
            # GeoSPARQL's default for a prefix-free WKT is CRS84; add that
            # same prefix so RDF-term matching is lexical and datatype exact.
            if crs and not value.startswith("<"):
                value = f"<{crs}> {value}"
            return Literal(value, datatype=URIRef(wkt_predicate.replace("/ont/", "/ont/" )
                                                  .replace("#asWKT", "#wktLiteral"))).n3()

        projection = list(projected_fields)
        patterns = filters("?row", spec["filters"])
        if operation != "select":
            geometry = "http://www.opengis.net/ont/geosparql#asWKT"
            if not manifest.get("geometry_crs") or geometry not in manifest["predicate_schema"]:
                raise ValueError("GeoSPARQL spatial operators require verified CRS-backed asWKT geometry.")
            if not spec["reference_subject"] and not spec["reference_filters"]:
                raise ValueError("GeoSPARQL spatial operator requires an explicit reference geometry selector.")
            has_geometry = "http://www.opengis.net/ont/geosparql#hasGeometry"
            patterns.extend([
                f"?row <{has_geometry}> ?geometry . ?geometry <{geometry}> ?wkt .",
                f"?reference <{has_geometry}> ?reference_geometry . "
                f"?reference_geometry <{geometry}> ?reference_wkt .",
            ])
            if spec["reference_subject"]:
                patterns.append(f"VALUES ?reference {{ {iri(spec['reference_subject'])} }}")
            if reference_wkt:
                # A supplied WKT is the reference geometry itself; it need
                # not have a corresponding source row in the graph.
                patterns = [p for p in patterns if "?reference <" + has_geometry + ">" not in p]
                patterns.append(f"BIND({wkt_literal(reference_wkt[0])} AS ?reference_wkt)")
            patterns.extend(filters("?reference", row_reference_filters))
            if spec["exclude_reference"]:
                patterns.append("FILTER(?row != ?reference)")
            if operation == "distance":
                distance_binding = (f"BIND(<{GEOF}distance>(?wkt, ?reference_wkt, "
                                    "<http://www.opengis.net/def/uom/OGC/1.0/metre>) AS ?distance_metres)")
                projection.append("?distance_metres")
                threshold = radius_threshold
                distance_filter = None
                if threshold is not None:
                    try:
                        threshold = float(threshold)
                    except (TypeError, ValueError) as exc:
                        raise ValueError("GeoSPARQL radius threshold must be a finite positive metre value.") from exc
                    if not math.isfinite(threshold) or threshold <= 0:
                        raise ValueError("GeoSPARQL radius threshold must be a finite positive metre value.")
                    distance_filter = f"FILTER(?distance_metres <= {threshold:.15g})"
                    # A distance predicate alone makes Jena evaluate the
                    # GeoSPARQL function against every point in a large graph.
                    # When the source manifest records the original latitude
                    # column, use a conservative latitude band in a subquery
                    # before computing exact GeoSPARQL distances. Any point
                    # within r metres must differ in latitude by at most
                    # r/110 km per degree; the deliberately low divisor keeps
                    # this prefilter wider than the true spherical bound.
                    geometry_columns = manifest.get("geometry_columns") or []
                    if len(geometry_columns) == 2:
                        latitude_column = "urn:ioc:column:" + quote(geometry_columns[0], safe="")
                        longitude_column = "urn:ioc:column:" + quote(geometry_columns[1], safe="")
                        if (latitude_column in manifest["predicate_schema"]
                                and longitude_column in manifest["predicate_schema"]):
                            patterns.extend([
                                f"?reference {iri(latitude_column)} ?reference_lat_raw .",
                                f"?row {iri(latitude_column)} ?candidate_lat_raw .",
                                f"?reference {iri(longitude_column)} ?reference_lon_raw .",
                                f"?row {iri(longitude_column)} ?candidate_lon_raw .",
                                "BIND(<http://www.w3.org/2001/XMLSchema#double>(?reference_lat_raw) AS ?reference_lat) ",
                                "BIND(<http://www.w3.org/2001/XMLSchema#double>(?candidate_lat_raw) AS ?candidate_lat) ",
                                "BIND(<http://www.w3.org/2001/XMLSchema#double>(?reference_lon_raw) AS ?reference_lon) ",
                                "BIND(<http://www.w3.org/2001/XMLSchema#double>(?candidate_lon_raw) AS ?candidate_lon) ",
                                f"FILTER(ABS(?candidate_lat - ?reference_lat) <= {threshold / 110000.0:.15g})",
                            ])
                            extent = manifest.get("geometry_extent") or {}
                            try:
                                max_abs_lat = max(abs(float(extent["min_lat"])),
                                                  abs(float(extent["max_lat"])))
                            except (KeyError, TypeError, ValueError):
                                max_abs_lat = None
                            if max_abs_lat is not None and max_abs_lat < 89.0:
                                # Extent bounds come from the exact source rows.
                                # This is a conservative circular-longitude
                                # envelope; geof:distance remains authoritative.
                                envelope_lat = min(89.0, max_abs_lat + threshold / 110000.0)
                                longitude_delta = threshold / (110000.0 * math.cos(math.radians(envelope_lat)))
                                patterns.append(
                                    "FILTER(ABS(?candidate_lon - ?reference_lon) <= "
                                    f"{longitude_delta:.15g} || "
                                    f"360 - ABS(?candidate_lon - ?reference_lon) <= {longitude_delta:.15g})")
                            inner_projection = " ".join(["?row", "?wkt", "?reference_wkt", *projected_fields])
                            inner_query = (f"{{ SELECT {inner_projection} WHERE {{ "
                                           + " ".join(projection_patterns + patterns)
                                           + " } }")
                            return (f"SELECT {' '.join(projection)} WHERE {{ " + inner_query
                                    + f" {distance_binding} {distance_filter} "
                                    + f"}} ORDER BY ?distance_metres LIMIT {spec['limit']}")
                patterns.append(distance_binding)
                if distance_filter:
                    patterns.append(distance_filter)
                return (f"SELECT {' '.join(projection)} WHERE {{ "
                        + " ".join(projection_patterns + patterns)
                        + f" }} ORDER BY ?distance_metres LIMIT {spec['limit']}")
            else:
                function = "sfWithin" if operation == "within" else "sfIntersects"
                patterns.append(f"FILTER(<{GEOF + function}>(?wkt, ?reference_wkt))")
        elif spec["reference_subject"] or spec["reference_filters"] or spec["exclude_reference"]:
            raise ValueError("A select lookup cannot silently ignore spatial reference parameters.")
        patterns = projection_patterns + patterns
        return f"SELECT {' '.join(projection)} WHERE {{ {' '.join(patterns)} }} LIMIT {spec['limit']}"

    def _execute_bounded_distance(self, spec: dict, manifest: dict, pointers: list[dict]) -> dict:
        """Use an RDF coordinate envelope to bound candidates, then exact GeoSPARQL distance."""
        from rdflib import Literal

        geometry_columns = manifest["geometry_columns"]
        latitude_predicate = "urn:ioc:column:" + quote(geometry_columns[0], safe="")
        longitude_predicate = "urn:ioc:column:" + quote(geometry_columns[1], safe="")

        def iri(value):
            if not re.match(r"^(?:https?://|urn:)", value) or re.search(r'[\s<>"{}|^`\\]', value):
                raise ValueError("Invalid IRI in GeoSPARQL structured query.")
            from rdflib import URIRef
            return URIRef(value).n3()

        def triples(subject, terms):
            return [f"{subject} {iri(term['predicate'])} "
                    + (iri(term["value"]) if term["value_kind"] == "iri"
                       else Literal(term["value"]).n3()) + " ." for term in terms]

        extent = manifest["geometry_extent"]
        radius = float(spec["max_distance_metres"])
        latitude_delta = radius / 110000.0
        envelope_lat = min(89.0, max(abs(float(extent["min_lat"])), abs(float(extent["max_lat"])))
                           + latitude_delta)
        longitude_delta = (radius / (110000.0 * math.cos(math.radians(envelope_lat)))
                           if envelope_lat < 89.0 else 180.0)
        candidate_patterns = [
            *triples("?reference", spec["reference_filters"]),
            f"?reference {iri(latitude_predicate)} ?reference_lat_raw .",
            f"?reference {iri(longitude_predicate)} ?reference_lon_raw .",
            f"?row {iri(latitude_predicate)} ?candidate_lat_raw .",
            f"?row {iri(longitude_predicate)} ?candidate_lon_raw .",
            *triples("?row", spec["filters"]),
        ]
        if spec["reference_subject"]:
            candidate_patterns.append(f"VALUES ?reference {{ {iri(spec['reference_subject'])} }}")
        if spec["exclude_reference"]:
            candidate_patterns.append("FILTER(?row != ?reference)")
        xsd_double = "<http://www.w3.org/2001/XMLSchema#double>"
        candidate_patterns.extend([
            f"BIND({xsd_double}(?reference_lat_raw) AS ?reference_lat)",
            f"BIND({xsd_double}(?candidate_lat_raw) AS ?candidate_lat)",
            f"BIND({xsd_double}(?reference_lon_raw) AS ?reference_lon)",
            f"BIND({xsd_double}(?candidate_lon_raw) AS ?candidate_lon)",
            f"FILTER(ABS(?candidate_lat - ?reference_lat) <= {latitude_delta:.15g})",
            "FILTER(ABS(?candidate_lon - ?reference_lon) <= "
            f"{longitude_delta:.15g} || 360 - ABS(?candidate_lon - ?reference_lon) <= "
            f"{longitude_delta:.15g})",
        ])
        candidate_query = ("SELECT DISTINCT ?row WHERE { " + " ".join(candidate_patterns)
                           + f" }} LIMIT {self.max_rows + 1}")
        candidate_result = self.execute_sparql(candidate_query, pointers)
        if candidate_result.get("status") == "incomplete":
            return candidate_result
        candidate_rows = candidate_result["data"]["rows"]
        if len(candidate_rows) > self.max_rows:
            raise ValueError("GeoSPARQL radius envelope exceeds its candidate row limit; no partial answer accepted.")

        geo = "http://www.opengis.net/ont/geosparql#"
        fields = []
        output_patterns = []
        projected = []
        for index, predicate in enumerate(spec["select_predicates"]):
            if predicate == geo + "asWKT":
                continue
            variable = f"?field_{index}"
            output_patterns.append(f"?row {iri(predicate)} {variable} .")
            projected.append(variable)
        distance_var = "?distance_metres"
        exact_patterns = []
        subjects = [iri(row["row"]) for row in candidate_rows]
        if subjects:
            exact_patterns.append("VALUES ?row { " + " ".join(subjects) + " }")
        else:
            exact_patterns.append("FILTER(false)")
        exact_patterns.extend(output_patterns)
        exact_patterns.extend([
            f"?row <{geo}hasGeometry> ?geometry . ?geometry <{geo}asWKT> ?wkt .",
            f"?reference <{geo}hasGeometry> ?reference_geometry . "
            f"?reference_geometry <{geo}asWKT> ?reference_wkt .",
            *triples("?reference", spec["reference_filters"]),
        ])
        if spec["reference_subject"]:
            exact_patterns.append(f"VALUES ?reference {{ {iri(spec['reference_subject'])} }}")
        if spec["exclude_reference"]:
            exact_patterns.append("FILTER(?row != ?reference)")
        exact_patterns.extend([
            f"BIND(<{GEOF}distance>(?wkt, ?reference_wkt, "
            "<http://www.opengis.net/def/uom/OGC/1.0/metre>) AS ?distance_metres)",
            f"FILTER(?distance_metres <= {radius:.15g})",
        ])
        projection = " ".join(projected + [distance_var])
        exact_query = (f"SELECT {projection} WHERE {{ " + " ".join(exact_patterns)
                       + f" }} ORDER BY ?distance_metres LIMIT {spec['limit']}")
        result = self.execute_sparql(exact_query, pointers)
        if result.get("status") == "incomplete":
            return result
        result["data"]["candidate_prefilter"] = {
            "method": "source-coordinate latitude/longitude envelope followed by exact GeoSPARQL distance",
            "candidate_count": len(candidate_rows), "radius_metres": radius,
            "latitude_delta_degrees": latitude_delta, "longitude_delta_degrees": longitude_delta,
            "candidate_query": candidate_query,
        }
        return result

    @staticmethod
    def _osm_candidate_anchor_pairs(input_results: list[dict]) -> list[dict]:
        """Read only explicit candidate/anchor pairs emitted by the OSM tool."""
        pairs = {}
        containers = {"category_feature_evidence", "direct_category_search", "matches",
                      "candidate_matches", "osm_candidate_anchor_pairs"}

        def visit(value):
            if isinstance(value, dict):
                candidate = value.get("candidate_name")
                anchor = value.get("anchor")
                if (isinstance(candidate, str) and isinstance(anchor, dict)
                        and anchor.get("lat") is not None and anchor.get("lon") is not None):
                    try:
                        lat, lon = float(anchor["lat"]), float(anchor["lon"])
                    except (TypeError, ValueError):
                        pass
                    else:
                        if math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180:
                            key = (candidate.strip(), lat, lon)
                            rank = value.get("rank_for_anchor")
                            distance = value.get("distance_m", value.get("distance_metres"))
                            try:
                                rank = int(rank) if rank is not None else None
                            except (TypeError, ValueError):
                                rank = None
                            try:
                                distance = float(distance) if distance is not None else None
                            except (TypeError, ValueError):
                                distance = None
                            pairs[key] = {"candidate_name": candidate.strip(),
                                          "anchor": {"lat": lat, "lon": lon},
                                          "rank_for_anchor": rank, "osm_distance_m": distance}
                # OSM results can include full map features and geometry
                # histories. Traverse only the documented result containers;
                # candidate records themselves are consumed above without
                # descending into their feature/tag payloads.
                for key in containers:
                    child = value.get(key)
                    if child is not None:
                        visit(child)
            elif isinstance(value, list):
                for child in value:
                    if isinstance(child, dict) and ("candidate_name" in child or any(key in child for key in containers)):
                        visit(child)

        for item in input_results or []:
            visit(item.get("data", {}))
        # This branch answers a nearest-place request. GeoSPARQL needs to
        # cross-check OSM's explicit per-anchor winner(s), not rerun an
        # unbounded Cartesian product over every map feature in the OSM dump.
        by_anchor = {}
        for pair in pairs.values():
            anchor_key = (pair["anchor"]["lat"], pair["anchor"]["lon"])
            by_anchor.setdefault(anchor_key, []).append(pair)
        winners = []
        for candidates in by_anchor.values():
            ranked = [item for item in candidates if item["rank_for_anchor"] is not None]
            if ranked:
                best_rank = min(item["rank_for_anchor"] for item in ranked)
                winners.extend(item for item in ranked if item["rank_for_anchor"] == best_rank)
                continue
            measured = [item for item in candidates if item["osm_distance_m"] is not None]
            if measured:
                best_distance = min(item["osm_distance_m"] for item in measured)
                winners.extend(item for item in measured if item["osm_distance_m"] == best_distance)
            else:
                winners.extend(candidates)
        return [{"candidate_name": item["candidate_name"], "anchor": item["anchor"]}
                for item in winners]

    def _execute_osm_candidate_distances(self, query: str, pointers: list[dict],
                                         input_results: list[dict], manifest: dict) -> dict | None:
        """Measure OSM candidates against each supplied anchor using the bound RDF graph."""
        if not re.search(r"\b(?:nearest|closest)\b", query, re.IGNORECASE):
            return None
        pairs = self._osm_candidate_anchor_pairs(input_results)
        if not pairs:
            return None
        label = "http://www.w3.org/2000/01/rdf-schema#label"
        columns = manifest.get("geometry_columns") or []
        latitude = "urn:ioc:column:" + quote(columns[0], safe="") if len(columns) == 2 else None
        longitude = "urn:ioc:column:" + quote(columns[1], safe="") if len(columns) == 2 else None
        predicates = [item for item in (label, latitude, longitude)
                      if item and item in manifest.get("predicate_schema", {})]
        rows = []
        for pair in pairs:
            anchor = pair["anchor"]
            reference = f"POINT({anchor['lon']:.15g} {anchor['lat']:.15g})"
            spec = {
                "operation": "distance",
                "filters": [{"predicate": label, "value": pair["candidate_name"], "value_kind": "literal"}],
                "reference_filters": [{"predicate": "http://www.opengis.net/ont/geosparql#asWKT",
                                       "value": reference, "value_kind": "literal"}],
                "reference_subject": "", "exclude_reference": False,
                "select_predicates": predicates, "limit": min(self.max_rows, 25),
                "reason": "Measure an OSM candidate label against a source-bound OSM anchor point.",
            }
            result = self.execute_sparql(self.compile_spec(spec, manifest), pointers)
            if result.get("status") == "incomplete":
                rows.append({**pair, "status": "incomplete", "source_rows": []})
                continue
            row_results = []
            for raw in result.get("data", {}).get("rows", []):
                row_results.append({
                    "source_label": raw.get("field_0"),
                    "source_latitude": raw.get(f"field_{predicates.index(latitude)}") if latitude in predicates else None,
                    "source_longitude": raw.get(f"field_{predicates.index(longitude)}") if longitude in predicates else None,
                    "distance_metres": raw.get("distance_metres"),
                })
            rows.append({**pair, "status": "matched" if row_results else "no_exact_source_label_match",
                         "source_rows": row_results})
        summary = (f"GeoSPARQL measured {len(pairs)} OSM candidate/anchor pair(s) against the bound source graph; "
                   f"{sum(bool(row['source_rows']) for row in rows)} pair(s) had an exact source-label match. "
                   "An absent CSV label is unjoined cross-source evidence, not proof that the OSM feature is absent.")
        return {"tool_used": self.name, "status": "completed", "summary": summary, "conclusion": summary,
                "data": {"rows": rows, "row_count": len(rows), "graph_iri": manifest["graph_iri"],
                         "engine": manifest["engine"], "sources": manifest["sources"],
                         "geometry_crs": manifest.get("geometry_crs"),
                         "operation": "per_osm_candidate_per_osm_anchor_distance",
                         "candidate_pair_count": len(pairs)},
                "evidence_gaps": [], "pointers": pointers}

    def execute(self, query: str, target: str, pointers: list[dict], llm_client=None,
                input_results: list[dict] | None = None) -> dict:
        from ..agent.tool_calls import invoke_operation
        manifest = self.binding(pointers)
        osm_result = self._execute_osm_candidate_distances(query, pointers, input_results or [], manifest)
        if osm_result is not None:
            return osm_result
        if llm_client is None:
            raise RuntimeError("GeoSPARQL query generation requires the configured LLM.")
        schema = self.query_spec_schema(manifest)
        prompt = (
            "Select a STRUCTURED GeoSPARQL query specification, not executable code. Return only schema-valid JSON. "
            "The adapter compiles this specification into SPARQL and Jena executes it on the bound source graph. "
            "select projects observed predicates; filters are exact RDF triple matches with literal or IRI values. "
            "For an ordinary name/coordinate lookup use operation=select, reference_filters=[], reference_subject=empty "
            "string, exclude_reference=false. Put the name value in filters as a plain JSON string, e.g. "
            '{"predicate":"http://www.w3.org/2000/01/rdf-schema#label","value":"Example place","value_kind":"literal"}. '
            "Spatial within/intersects/distance require geometry_crs and an observed geo:asWKT predicate. A task asking "
            "for features within a metre/kilometre radius MUST use operation=distance (never select or unsupported). "
            "Put the reference entity's observed label in reference_filters, using the exact observed label predicate; "
            "put candidate-only category predicates in filters only when the graph actually contains those predicates. "
            "Set select_predicates to observed label and requested observed fields, exclude the reference when it is not "
            "part of the requested candidate population, and use a sufficient limit. The adapter enforces the requested "
            "radius in the generated SPARQL distance filter. For example, a radius around an observed named anchor uses "
            "operation=distance, reference_filters=[{predicate:rdfs:label,value:<anchor name>,value_kind:literal}], "
            "filters=[], and exclude_reference=true. "
            "Their reference is identified by reference_subject IRI and/or reference_filters; distance is in metres. "
            "Do not choose distance when the requested metric differs. Names do not prove category membership. "
            "Do not invent predicates, classes, CRS or source relationships. If this initial operator set cannot "
            "express the requested operation, select unsupported and explain the limitation; never substitute a task.\n"
            f"Task: {query}\nTarget: {target}\nBinding manifest: {json.dumps(manifest, ensure_ascii=False)}\n"
            f"Output schema: {json.dumps(schema)}"
        )
        response = invoke_operation(llm_client, prompt, max_tokens=4096, response_format={
            "type": "json_schema", "json_schema": {"name": "source_bound_geosparql_spec", "strict": True,
                "schema": schema}})
        if (getattr(response, "response_metadata", {}) or {}).get("finish_reason") == "length":
            raise ValueError("GeoSPARQL query generation reached its token limit.")
        spec = json.loads(response.content)
        if spec.get("operation") == "unsupported":
            # A missing anchor or unmapped predicate is a branch-level
            # evidence gap, not a tool/server failure. Returning an explicit
            # incomplete result lets independent branches (such as OSM
            # category verification) finish without turning the whole query
            # into HTTP 500.
            summary = ("GeoSPARQL branch is incomplete: "
                       + str(spec.get("reason") or "the requested spatial operation is not supported by its evidence."))
            return {"tool_used": self.name, "status": "incomplete", "summary": summary,
                    "conclusion": summary,
                    "data": {"rows": [], "row_count": 0, "graph_iri": manifest["graph_iri"],
                             "engine": manifest["engine"], "sources": manifest["sources"],
                             "geometry_crs": manifest.get("geometry_crs"),
                             "query_spec": spec, "reason": "source_or_anchor_evidence_unavailable"},
                    "evidence_gaps": [summary], "pointers": pointers}
        radius_match = re.search(
            r"\bwithin\s+(\d+(?:\.\d+)?)\s*(kilometers?|kilometres?|km|meters?|metres?|m)(?![a-z])",
            query, re.IGNORECASE)
        if radius_match:
            radius_metres = float(radius_match.group(1))
            if radius_match.group(2).casefold() in {"km", "kilometer", "kilometers", "kilometre", "kilometres"}:
                radius_metres *= 1000
            if spec.get("operation") != "distance":
                correction_prompt = (
                    prompt + "\n\nCORRECTION REQUIRED: Your previous structured specification used "
                    f"operation={spec.get('operation')!r}, but the task explicitly requests a {radius_metres:g}-metre "
                    "radius. Return a corrected specification with operation='distance', the named anchor in "
                    "reference_filters or reference_subject, exclude_reference=true, and the observed label and "
                    "coordinate predicates in select_predicates. Keep only predicates present in the manifest."
                )
                corrected = invoke_operation(llm_client, correction_prompt, max_tokens=4096, response_format={
                    "type": "json_schema", "json_schema": {"name": "source_bound_geosparql_spec", "strict": True,
                        "schema": schema}})
                if (getattr(corrected, "response_metadata", {}) or {}).get("finish_reason") == "length":
                    raise ValueError("GeoSPARQL radius-specification correction reached its token limit.")
                corrected_spec = json.loads(corrected.content)
                if corrected_spec.get("operation") != "distance":
                    summary = ("GeoSPARQL could not form the required distance operator after one model correction; "
                               "this branch is incomplete and no substitute operator was executed.")
                    return {"tool_used": self.name, "status": "incomplete", "summary": summary,
                            "conclusion": summary,
                            "data": {"rows": [], "row_count": 0, "graph_iri": manifest["graph_iri"],
                                     "engine": manifest["engine"], "sources": manifest["sources"],
                                     "geometry_crs": manifest.get("geometry_crs"),
                                     "requested_radius_metres": radius_metres,
                                     "rejected_specification": spec,
                                     "corrected_specification": corrected_spec},
                            "evidence_gaps": [summary], "pointers": pointers}
                spec = corrected_spec
            spec["max_distance_metres"] = radius_metres
        if (spec.get("operation") == "distance" and spec.get("max_distance_metres") is not None
                and len(manifest.get("geometry_columns") or []) == 2
                and manifest.get("geometry_extent")
                and all("urn:ioc:column:" + quote(name, safe="") in manifest["predicate_schema"]
                        for name in manifest["geometry_columns"])):
            result = self._execute_bounded_distance(spec, manifest, pointers)
        elif (spec.get("operation") == "distance" and spec.get("reference_filters")
              and not any(item.get("predicate") == "http://www.opengis.net/ont/geosparql#asWKT"
                          for item in spec["reference_filters"])):
            # A nearest query without a radius used to make Jena calculate a
            # distance against every source geometry, even when the named
            # anchor was absent. Verify the exact reference selector first so
            # unresolved anchors fail quickly instead of timing out on a
            # pointless all-pairs spatial join.
            label_predicate = "http://www.w3.org/2000/01/rdf-schema#label"
            if label_predicate not in manifest["predicate_schema"]:
                label_predicate = next(iter(manifest["predicate_schema"]))
            preflight_spec = {
                "operation": "select", "filters": spec["reference_filters"],
                "reference_filters": [], "reference_subject": "", "exclude_reference": False,
                "select_predicates": [label_predicate], "limit": 1, "reason": "validate distance anchor",
            }
            preflight = self.execute_sparql(self.compile_spec(preflight_spec, manifest), pointers)
            if preflight.get("status") == "incomplete":
                result = preflight
            elif not preflight.get("data", {}).get("rows"):
                summary = ("GeoSPARQL distance was not run: the declared reference selector has no matching "
                           "feature in the bound source graph.")
                result = {"tool_used": self.name, "status": "no_match", "summary": summary,
                          "conclusion": summary,
                          "data": {"rows": [], "row_count": 0,
                                   "reference_preflight": preflight.get("data", {}),
                                   "reason": "reference_feature_not_in_source_graph"},
                          "evidence_gaps": [summary], "pointers": pointers}
            else:
                result = self.execute_sparql(self.compile_spec(spec, manifest), pointers)
        else:
            result = self.execute_sparql(self.compile_spec(spec, manifest), pointers)
        if spec["operation"] == "distance" and any("distance_metres" not in row for row in result["data"]["rows"]):
            raise ValueError("Jena did not bind the requested distance; refusing an incomplete spatial result.")
        result["data"]["query_spec"] = spec
        result["data"]["projection_predicates"] = {f"field_{i}": predicate
            for i, predicate in enumerate(spec["select_predicates"])}
        result["data"]["query_generation"] = "structured_spec_to_sparql_v1"
        return result
