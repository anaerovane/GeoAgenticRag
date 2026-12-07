"""LongCat SQL over original CSV files through a persistent DuckDB catalog."""
from __future__ import annotations

import csv
import json
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pathlib import Path
from threading import Lock, Timer

import duckdb

from ..agent.tool_calls import invoke_operation

logger = logging.getLogger(__name__)
_CATALOG_LOCK = Lock()


class Text2SQLExecutor:
    def __init__(self, llm_client):
        if llm_client is None:
            raise RuntimeError("Text2SQL requires the configured API LLM.")
        self.llm = llm_client
        runtime = os.environ.get("CITY_DATA_DIR")
        if not runtime:
            raise RuntimeError("CITY_DATA_DIR is required for the persistent DuckDB catalog.")
        self.catalog = Path(runtime) / "table_sources.duckdb"
        with _CATALOG_LOCK:
            if not self.catalog.exists():
                with duckdb.connect(str(self.catalog)) as connection:
                    connection.execute("CREATE TABLE catalog_metadata(version INTEGER)")
                    connection.execute("INSERT INTO catalog_metadata VALUES (1)")

    @staticmethod
    def _branch_operation(query: str) -> str:
        """Classify the branch operation without leaking root-task keywords into it."""
        match = re.search(r"(?ims)^Branch task:\s*(.*?)(?=^Target:|\Z)", str(query))
        return match.group(1).strip() if match else str(query).strip()

    @staticmethod
    def _literal_haversine_references(sql: str) -> list[tuple[str, str]]:
        """Return literal latitude/longitude argument pairs passed to Haversine."""
        references = []
        for match in re.finditer(r"\bhaversine_m\s*\(", sql, re.I):
            start = match.end()
            depth, end = 1, start
            while end < len(sql) and depth:
                if sql[end] == "(":
                    depth += 1
                elif sql[end] == ")":
                    depth -= 1
                end += 1
            if depth:
                continue
            body = sql[start:end - 1]
            args, arg_start, nested = [], 0, 0
            for index, char in enumerate(body):
                if char == "(":
                    nested += 1
                elif char == ")":
                    nested -= 1
                elif char == "," and nested == 0:
                    args.append(body[arg_start:index].strip())
                    arg_start = index + 1
            args.append(body[arg_start:].strip())
            if len(args) != 4:
                continue
            number = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
            if re.fullmatch(number, args[2]) and re.fullmatch(number, args[3]):
                references.append((args[2], args[3]))
        return references

    @classmethod
    def _has_literal_haversine_reference(cls, sql: str) -> bool:
        return bool(cls._literal_haversine_references(sql))

    @classmethod
    def _has_unstated_haversine_reference(cls, sql: str, request: str) -> bool:
        number = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
        stated_pairs = {
            (float(match.group(1)), float(match.group(2)))
            for match in re.finditer(rf"(?<![A-Za-z0-9_])({number})\s*,\s*({number})(?![A-Za-z0-9_])",
                                     request)
        }
        return any((float(lat), float(lon)) not in stated_pairs
                   for lat, lon in cls._literal_haversine_references(sql))

    def execute(self, query, target, pointers, original_query=None):
        if not pointers:
            raise ValueError("Text2SQL received no CSV/TSV pointers.")
        unique = {}
        for pointer in pointers:
            path = Path(pointer.get("path", ""))
            if not path.is_file() or path.suffix.lower() not in {".csv", ".tsv"}:
                raise ValueError(f"Unavailable or unsupported table source: {path}")
            unique.setdefault(str(path.resolve()), path)
        workers = int(os.getenv("CITY_TEXT2SQL_MAX_PARALLEL_TABLES", "5"))
        if not 1 <= workers <= 10:
            raise ValueError("CITY_TEXT2SQL_MAX_PARALLEL_TABLES must be between 1 and 10.")
        with ThreadPoolExecutor(max_workers=min(workers, len(unique))) as pool:
            # ContextVars carry fast mode into SQL generation threads.
            futures = [pool.submit(copy_context().run, self._execute_single, query, target, path, original_query)
                       for path in unique.values()]
            results = [future.result() for future in futures]
        unsupported = [result for result in results if result.get("operation") == "unsupported"]
        if unsupported:
            gaps = [f"{item['file']}: {item['reason']}" for item in unsupported]
            summary = "The requested table operation is unsupported by the observed source schema. " + " ".join(gaps)
            return {
                "summary": summary, "conclusion": summary, "tool_used": "table",
                "status": "unsupported_operation", "evidence_gaps": gaps,
                "data": {"rows": [], "row_count": 0, "tables": [
                    {key: value for key, value in item.items() if key != "rows"} for item in results
                ], "source_files_used": [item["file"] for item in results]},
                "trace": ["DuckDB execution stopped before running semantically unsupported SQL."],
            }
        rows = [{**row, "source_file": result["file"]}
                for result in results for row in result["rows"]]
        sql_by_table = {result["file"]: result["sql"] for result in results}
        summary = (f"DuckDB queried {len(results)} original file(s) directly; returned {len(rows)} rows. "
                   f"SQL: {json.dumps(sql_by_table, ensure_ascii=False)}.")
        has_more = any(item.get("has_more") for item in results)
        gap = "Only a prefix of the SQL result was retained. The total row count is unknown."
        if has_more:
            summary += " " + gap
        return {
            "summary": summary, "conclusion": summary, "tool_used": "table",
            "status": "incomplete" if has_more else ("completed" if rows else "no_match"),
            "evidence_gaps": [gap] if has_more else ([] if rows else ["The generated query matched no rows."]),
            "data": {"sql_by_table": sql_by_table, "rows": rows, "row_count": len(rows),
                     "has_more": has_more,
                     "minimum_row_count": sum(item.get("minimum_row_count", item["row_count"]) for item in results),
                     "tables": [{key: value for key, value in item.items() if key != "rows"}
                                for item in results],
                     "source_files_used": [item["file"] for item in results]},
            "trace": ["Persistent DuckDB catalog; original CSV scanned directly; no source data imported."]
                     + [f"{item['file']}: {item['sql']}" for item in results],
        }

    @staticmethod
    def _profile(path):
        delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
        source = str(path.resolve()).replace("'", "''")
        # Use the same serial DuckDB CSV reader for profiling and execution.
        # It supports quoted multiline fields and pads short rows consistently;
        # Python's strict csv.reader rejects valid MapQA records with quoted newlines.
        with duckdb.connect(":memory:") as connection:
            connection.execute(
                "CREATE TEMP VIEW source_1 AS SELECT * FROM read_csv_auto('" + source + "', "
                f"header=true, delim='{delimiter}', sample_size=-1, null_padding=true, "
                "parallel=false, all_varchar=true)"
            )
            schema_rows = connection.execute("DESCRIBE SELECT * FROM source_1").fetchall()
            columns = [row[0] for row in schema_rows]
            if not columns:
                raise ValueError(f"CSV has no header: {path}")
            count = connection.execute("SELECT COUNT(*) FROM source_1").fetchone()[0]
            # Pin the CSV escape dialect using strict full-file scans. MapQA
            # sources are not consistent: some use apostrophe escaping while
            # others use DuckDB's default double-quote escaping. Never skip or
            # coerce malformed records to make a candidate dialect pass.
            literal = lambda value: "'" + str(value).replace("'", "''") + "'"
            column_spec = "{" + ",".join(f"{literal(col)}:'VARCHAR'" for col in columns) + "}"
            escape = None
            candidates = [None, "'", '"', ""]
            for candidate in candidates:
                escape_option = "" if candidate is None else f", escape={literal(candidate)}"
                source = (f"SELECT COUNT(*) FROM read_csv({literal(str(path.resolve()))}, header=true, "
                          f"delim={literal(delimiter)}, columns={column_spec}, auto_detect=false, "
                          f"strict_mode=true, null_padding=true, parallel=false, all_varchar=true{escape_option})")
                try:
                    parsed_count = connection.execute(source).fetchone()[0]
                except duckdb.Error:
                    continue
                if parsed_count == count:
                    escape = candidate
                    break
            else:
                raise ValueError(f"No strict CSV dialect reproduced the profiled row count for {path}.")
        return {"table": "source_1", "file": path.name, "path": str(path.resolve()),
                "columns": columns, "row_count": count, "delimiter": delimiter, "escape": escape}

    def _execute_single(self, query, target, path, original_query=None):
        spec = self._profile(path)
        task_context = str(original_query or query)
        branch_operation = self._branch_operation(query)
        configured_limit = int(os.getenv("CITY_TEXT2SQL_MAX_RESULT_ROWS", "100"))
        # A deployment may choose a smaller cap, but never expand SQL evidence
        # into thousands of rows that are later copied into model contexts.
        limit = min(configured_limit, 100)
        timeout = float(os.getenv("CITY_TEXT2SQL_TIMEOUT_SECONDS", "60"))
        # Reserve enough retries for sequential failure modes: an oversized
        # query may first need a bounded rewrite, and that rewritten SQL can
        # independently need syntax/binding repair before execution.
        configured_repairs = int(os.getenv("CITY_TEXT2SQL_MAX_REPAIRS", "2"))
        max_repairs = min(configured_repairs, 3)
        if not 1 <= configured_limit <= 10000 or not 1 <= timeout <= 300:
            raise ValueError("Invalid Text2SQL row or timeout limit.")
        if not 0 <= configured_repairs <= 5:
            raise ValueError("CITY_TEXT2SQL_MAX_REPAIRS must be between 0 and 5.")
        distance_metric = os.getenv("CITY_SPATIAL_DISTANCE_METRIC", "haversine_m").strip()
        if distance_metric not in {"", "euclidean_degrees", "haversine_m"}:
            raise ValueError("Unsupported configured spatial distance metric.")
        column_names = {str(column).casefold() for column in spec["columns"]}
        coordinate_source = (bool(column_names & {"lat", "latitude"})
                             and bool(column_names & {"long", "lon", "lng", "longitude"})
                             and bool(column_names & {"name", "title", "label"}))
        spatial_request = coordinate_source and bool(re.search(
            r"\b(nearest|closest|next to|right by|adjacent|nearby|distance|within|neighbors?|neighbours?|close to)\b",
            task_context, re.I))
        comparison_operation = bool(re.search(
            r"\b(compare|which\s+one\s+is\s+closer|closer\s+to|farther\s+from|further\s+from)\b",
            task_context, re.I))
        radius_match = re.search(r"\bwithin\s+(\d+(?:\.\d+)?)\s*(?:m|meters?|metres?)\b",
                                 task_context, re.I)
        request_radius_guidance = (
            f"The original request specifies a {float(radius_match.group(1)):g} metre radius. "
            f"Apply the configured Haversine distance <= {float(radius_match.group(1)):g} metres before "
            "ranking or limiting candidates; do not turn this into a full-table output or substitute another "
            "radius. " if radius_match and distance_metric == "haversine_m" else ""
        )
        candidate_operation = bool(re.search(
            r"\b(nearest|closest|nearby|distance|rank|candidate|within|compare|east|west|north|south)\b",
            branch_operation, re.I))
        schema_operation = bool(re.search(
            r"\b(inspect|schema|columns?|data types?|row count)\b", branch_operation, re.I))
        schema_data_request = bool(re.search(
            r"\b(retrieve|find|return|select|values?|distinct labels?|matching records?|coordinates?|nearest|distance|rank)\b",
            branch_operation, re.I))
        if schema_operation and not schema_data_request:
            # Source profiling is measured locally and is authoritative for
            # schema-only branches. Do not ask the LLM to synthesize SQL
            # constants or open a guessed relative CSV path for metadata.
            return {"file": path.name, "path": spec["path"], "sql": None,
                    "columns": ["columns", "source_row_count"],
                    "rows": [{"columns": spec["columns"], "source_row_count": spec["row_count"]}],
                    "row_count": 1, "operation": "inspect", "engine": "direct_csv_profile"}
        anchor_lookup = coordinate_source and spatial_request and not candidate_operation and not schema_operation
        metric_instruction = (
            "The configured ranking metric is euclidean_degrees: use SQRT(POWER(candidate_lat-anchor_lat,2) "
            "+ POWER(candidate_lon-anchor_lon,2)) on source coordinates. Do not substitute Haversine, cosine "
            "rescaling, projected or metre distances. " if spatial_request and distance_metric == "euclidean_degrees" else
            "The configured ranking metric is haversine_m. A DuckDB scalar function is available as "
            "haversine_m(latitude_1, longitude_1, latitude_2, longitude_2); pass decimal-degree latitude "
            "first and longitude second, cast all four inputs to DOUBLE, and use its metre result for ranking. "
            if spatial_request and distance_metric == "haversine_m" else ""
        )
        spatial_guidance = ""
        if spatial_request:
            spatial_guidance = (
                "A POI name is not a verified amenity category; never replace a requested category filter with "
                "a name substring when no category attribute exists. A missing category column does not block "
                "coordinate candidate retrieval; the independent category-evidence stage verifies candidates. "
            )
            if schema_operation:
                spatial_guidance += (
                    "For a schema-inspection branch, report measured columns and row count only; do not perform "
                    "the original question's spatial calculation in this file. "
                )
            elif candidate_operation:
                spatial_guidance += (
                    "Return explicit anchor and candidate names/coordinates. Use aliases anchor_name, anchor_lat, "
                    "anchor_lon, candidate_name, candidate_lat, candidate_lon, distance. For category-constrained "
                    "spatial results, rank up to 20 nearby candidates per anchor with QUALIFY ROW_NUMBER() "
                    "OVER (PARTITION BY anchor coordinates ORDER BY distance) <= 20, while keeping the total "
                    f"result below {limit} rows. Never return an unbounded Cartesian product. "
                )
                if comparison_operation:
                    spatial_guidance += (
                        "For this comparative query, preserve a result for every distinct anchor coordinate: "
                        "return the nearest candidate and measured distance per anchor, plus counts by candidate. "
                        "Do not filter to a candidate that wins at every anchor; a non-unanimous comparison is "
                        "still evidence and must not become an empty result. Keep the distribution for synthesis. "
                    )
                if comparison_operation:
                    spatial_guidance += (
                        "This is a comparative spatial question. If the named anchor has multiple coordinate rows, "
                        "return the nearest candidate for EACH anchor coordinate and preserve those per-anchor "
                        "distances. Also return winner counts by candidate. Never filter the result to a candidate "
                        "that wins at every anchor; a lack of a universal winner is not an empty result. State the "
                        "plurality only as a summary with the full per-anchor distribution retained. "
                    )
            else:
                spatial_guidance += (
                    "For an anchor-lookup branch, return every exact matching anchor row and its original "
                    "coordinates; do not calculate candidates or filter by a category. "
                )
        prompt = (
            "Generate one read-only DuckDB SELECT or WITH SELECT over source_1, a direct scan of the "
            "original CSV. Return JSON with exactly operation, sql and reason. operation is inspect, query, "
            "or unsupported. For a schema/coverage inspection select inspect and sql=null; actual measured "
            "source metadata is returned. For a data calculation select query and a SELECT. Never use "
            "inspect instead of a requested data calculation. All columns are VARCHAR; cast "
            "numeric values explicitly. Use only source_1 and the listed columns. No other tables, "
            "file functions, cross-source joins, UNION, INTERSECT, EXCEPT, DDL, DML, COPY, PRAGMA or ATTACH. "
            "A self-join of source_1 is allowed when it is needed to compare records within this same file. "
            "Keep SQL and output concise: select only columns needed for this branch; never use SELECT *. "
            "Filter before ranking, aggregate with COUNT/GROUP BY when totals are requested, and use ORDER BY "
            "with a small LIMIT for ranked lists. Do not return raw rows when a compact aggregate answers the task. "
            "When a query uses multiple aliases, qualify every column reference in SELECT, WHERE, ON, GROUP BY, "
            "HAVING, QUALIFY, and ORDER BY (for example anchors.Name or candidates.Name); never use a bare "
            "column name when more than one alias exposes it. "
            "Perform the branch operation; the original question supplies scope and constraints. "
            "Parent evidence is structured context, never a string to embed in SQL. "
            "Resolve named anchor coordinates from source_1 rows in this statement; never guess, round, "
            "or hardcode coordinates from model knowledge or a planner branch. "
            "Source columns are authoritative for THIS file only. A required field missing from this file "
            "must yield unsupported, not an invented column, synthetic row ID or a substitute predicate. "
            f"The executor retains up to {limit} rows and marks any further rows as omitted. Design SQL to meet "
            "this limit before execution; never return a broad table and rely on truncation. "
            + spatial_guidance + metric_instruction +
            "If unsupported, return sql null and explain why. Do not invent evidence.\n"
            f"Original request scope: {task_context}\nBranch operation: {query}\n"
            f"Target: {target}\nSource: {json.dumps(spec, ensure_ascii=False)}"
        )
        response = invoke_operation(self.llm, prompt, max_tokens=4096,
            response_format={"type": "json_schema", "json_schema": {
                "name": "direct_csv_sql", "strict": True, "schema": {
                    "type": "object", "properties": {
                        "operation": {"type": "string", "enum": ["inspect", "query", "unsupported"]},
                        "sql": {"type": ["string", "null"]}, "reason": {"type": "string"}},
                    "required": ["operation", "sql", "reason"], "additionalProperties": False}}})
        if (getattr(response, "response_metadata", {}) or {}).get("finish_reason") == "length":
            raise ValueError("SQL generation reached its token limit.")
        generated = json.loads(response.content)
        if set(generated) != {"operation", "sql", "reason"} or not isinstance(generated["reason"], str):
            raise ValueError("Table operation binding must return exactly operation, sql and reason.")
        semantic_repairs = 0
        for semantic_attempt in range(max_repairs):
            generated_sql = generated.get("sql") or ""
            semantic_error = (
                generated["reason"] if generated["operation"] == "unsupported" else
                self._unsupported_name_as_category(generated.get("sql") or "", task_context, spec["columns"])
                if generated["operation"] == "query" and not anchor_lookup else ""
            )
            if generated["operation"] == "query" and not semantic_error:
                semantic_error = self._unsupported_metric(generated.get("sql") or "", distance_metric)
            if generated["operation"] == "query" and coordinate_source and candidate_operation:
                # Name equality in the candidate WHERE clause selects the
                # anchor itself, the inverse of the intended self-exclusion.
                self_only = re.search(
                    r"\bWHERE\b[\s\S]*?\b(?:candidate|cand)_name\s+IS\s+NOT\s+DISTINCT\s+FROM\s+"
                    r"(?:anchor|a)(?:_name)?\b",
                    generated_sql, re.I)
                if self_only:
                    semantic_error = (
                        "Candidate-name equality to the anchor selects the anchor row itself; this branch must "
                        "exclude the anchor record and retain other named coordinate-bearing rows."
                    )
                if (comparison_operation and re.search(
                        r"\b(?:anchor_count|anchors_count)\b\s*=\s*(?:[\w.]+\.)?total_anchors\b",
                        generated_sql, re.I)):
                    semantic_error = (
                        "This comparative SQL returns a row only when one candidate wins at every anchor, which "
                        "discards valid per-anchor results. Return each anchor's nearest candidate and distance, "
                        "plus winner counts. Do not require unanimity or return only an overall-winner row."
                    )
                if (comparison_operation and re.search(
                        r"\b(?:anchor_count|anchors_count)\b\s*=\s*(?:[\w.]+\.)?total_anchors\b",
                        generated_sql, re.I)):
                    semantic_error = (
                        "The SQL filters to a candidate that wins at every anchor, discarding valid per-anchor "
                        "comparison evidence. Return one nearest winner per anchor coordinate and counts by "
                        "candidate; do not require unanimity or return an empty overall-only result."
                    )
            if (generated["operation"] == "query"
                    and self._has_unstated_haversine_reference(generated_sql, task_context)):
                semantic_error = (
                    "This SQL hardcodes a Haversine reference coordinate pair that the user did not provide. "
                    "Bind the reference from verified source records; if no anchor row or OSM coordinate exists, "
                    "return unsupported. Never substitute a guessed coordinate."
                )
            unstated_reference = (
                generated["operation"] == "query"
                and self._has_unstated_haversine_reference(generated_sql, task_context)
            )
            if unstated_reference:
                semantic_error = (
                    "This SQL hardcodes a Haversine reference coordinate pair that the user did not provide. "
                    "Bind the reference from verified source records; if no anchor row or OSM coordinate exists, "
                    "return unsupported. Never substitute a guessed coordinate."
                )
            if not (semantic_error and ((coordinate_source and spatial_request) or unstated_reference)):
                break
            repair_guidance = ""
            if candidate_operation:
                repair_guidance = (
                    "This branch is a bounded candidate retrieval for a spatial ranking task. Do not retrieve "
                    "the entire source as rows and do not return unsupported merely because the unfiltered "
                    "source exceeds the row cap. Use a read-only CTE/self-join over source_1 to bind every "
                    "matching anchor row to coordinate-bearing candidates, compute the configured distance, "
                    "and return at most 20 nearest candidates per anchor with QUALIFY ROW_NUMBER() OVER "
                    "(PARTITION BY anchor coordinates ORDER BY distance) <= 20, keeping the total below the row cap. "
                    "The SQL must scan the original "
                    "CSV directly and return full-precision source names and coordinates. If this branch asks "
                    "for all candidate rows only to support a downstream adjacency/nearest/category step, that "
                    "means return the bounded nearest candidates needed for that step; it does not require the "
                    "unbounded Cartesian candidate set. When the prior operation is unsupported because of the "
                    "row cap, you must return operation=query with the bounded candidate SQL instead of repeating "
                    "unsupported. "
                )
                if comparison_operation:
                    repair_guidance += (
                        "For this comparison, return each anchor's nearest candidate and measured distance, then "
                        "include winner counts by candidate. Do not add a HAVING/WHERE condition requiring the "
                        "same candidate to win at every anchor. Preserve the per-anchor result rows. "
                    )
                if comparison_operation:
                    repair_guidance += (
                        "For this comparison, return every anchor's nearest candidate and its measured distance, "
                        "then include counts by candidate. Do not add a HAVING/WHERE clause requiring a winner "
                        "at every anchor; preserve per-anchor results even when winners differ. "
                    )
            corrected = invoke_operation(self.llm,
                prompt + "\n\nThe preceding operation failed semantic validation. Correct it using this same "
                "source and original request, without changing source data. A missing category field blocks "
                "direct category filtering but does not block anchor lookup or coordinate-based candidate "
                "retrieval. Remove the unsupported category-name substring predicate. If this branch locates "
                "the anchor, retrieve all exact named-anchor rows. If it calculates nearby candidates, compare "
                "every exact anchor row with all named coordinate rows, exclude the anchor itself using a "
                "correct inequality or record-identity predicate (never candidate_name = anchor_name), and return "
                "at most 20 candidates per anchor using ROW_NUMBER() OVER (PARTITION BY anchor coordinates ORDER BY "
                "the declared distance), keeping the total below the row cap. Alias fields anchor_name, anchor_lat, anchor_lon, candidate_name, "
                "candidate_lat, candidate_lon, distance. The table tool will verify requested categories "
                "independently using OSM history. " + repair_guidance +
                "Return the corrected operation/sql/reason JSON.\n"
                f"Semantic failure: {semantic_error}\nOriginal request scope: {task_context}\n"
                f"Branch operation: {query}\nPrevious operation: {json.dumps(generated)}",
                max_tokens=4096, response_format={"type": "json_schema", "json_schema": {
                    "name": "repair_semantic_csv_sql", "strict": True, "schema": {
                        "type": "object", "properties": {
                            "operation": {"type": "string", "enum": ["query", "unsupported"]},
                            "sql": {"type": ["string", "null"]}, "reason": {"type": "string"}},
                        "required": ["operation", "sql", "reason"], "additionalProperties": False}}})
            generated = json.loads(corrected.content)
            semantic_repairs += 1
            if set(generated) != {"operation", "sql", "reason"}:
                raise ValueError("LongCat semantic SQL repair returned an invalid operation contract.")
            logger.warning("LongCat semantic SQL correction %s/%s for %s", semantic_attempt + 1, max_repairs, path.name)
        if (generated["operation"] == "query"
                and self._has_unstated_haversine_reference(generated.get("sql") or "", task_context)):
            generated = {"operation": "unsupported", "sql": None,
                         "reason": "The SQL used a reference coordinate not stated by the user; no verified anchor is available."}
        if generated["operation"] == "inspect" and self._inspection_cannot_satisfy_task(branch_operation):
            # A mixed schema/value task cannot be completed by a metadata-only
            # profile. Ask for a data query while keeping schema facts sourced
            # from the measured CSV profile above; never mark the whole branch
            # unsupported merely because LongCat selected the inspect mode.
            repair_prompt = (
                prompt + "\n\nThe task asks for both source/schema facts and an observed value or record. "
                "Schema metadata is measured separately from the CSV. Return operation=query with one read-only "
                "SELECT that measures the requested value/record condition from source_1, such as a count, a "
                "distinct observed label, or matching source rows. Do not return inspect or unsupported when "
                "the requested data can be queried from the listed columns. Use only observed columns and do "
                "not invent a category field. Return exactly the required JSON contract."
            )
            repaired_response = invoke_operation(self.llm, repair_prompt, max_tokens=4096,
                response_format={"type": "json_schema", "json_schema": {
                    "name": "repair_mixed_schema_value_csv_task", "strict": True, "schema": {
                        "type": "object", "properties": {
                            "operation": {"type": "string", "enum": ["query", "unsupported"]},
                            "sql": {"type": ["string", "null"]}, "reason": {"type": "string"}},
                        "required": ["operation", "sql", "reason"], "additionalProperties": False}}})
            generated = json.loads(repaired_response.content)
            if (set(generated) != {"operation", "sql", "reason"}
                    or generated["operation"] != "query"
                    or not isinstance(generated["sql"], str) or not generated["sql"].strip()):
                return {"file": path.name, "path": spec["path"], "sql": None,
                        "columns": [], "rows": [], "row_count": 0,
                        "operation": "unsupported", "reason": generated.get("reason", "No data query returned."),
                        "engine": "duckdb_direct_csv"}
        if generated["operation"] == "inspect":
            if generated["sql"] is not None:
                # Inspection is answered from the measured CSV profile. An
                # accidental SQL payload on that operation is never executed;
                # mixed data requests have already taken the explicit repair
                # path above.
                logger.warning("Discarding SQL attached to metadata-only inspection for %s", path.name)
            return {"file": path.name, "path": spec["path"], "sql": None,
                    "columns": ["columns", "source_row_count"],
                    "rows": [{"columns": spec["columns"], "source_row_count": spec["row_count"]}],
                    "row_count": 1, "operation": "inspect", "engine": "direct_csv_profile"}
        if generated["operation"] != "query":
            if generated["operation"] == "unsupported":
                return {"file": path.name, "path": spec["path"], "sql": None,
                        "columns": [], "rows": [], "row_count": 0,
                        "operation": "unsupported", "reason": generated["reason"],
                        "engine": "duckdb_direct_csv"}
            raise ValueError(f"Unsupported table operation: {generated['reason']}")
        sql = generated["sql"]
        if not isinstance(sql, str) or not sql.strip():
            raise ValueError(f"Source does not support the requested SQL: {generated['reason']}")
        semantic_gap = (self._unsupported_name_as_category(sql, query, spec["columns"])
                        if not anchor_lookup else "")
        if semantic_gap:
            return {"file": path.name, "path": spec["path"], "sql": None,
                    "columns": [], "rows": [], "row_count": 0,
                    "operation": "unsupported", "reason": semantic_gap,
                    "engine": "duckdb_direct_csv"}
        metric_gap = self._unsupported_metric(sql, distance_metric)
        if metric_gap:
            raise ValueError(metric_gap)
        with duckdb.connect(str(self.catalog), read_only=True) as connection:
            connection.execute(
                "CREATE TEMP MACRO haversine_m(lat1, lon1, lat2, lon2) AS ("
                "6371008.8 * 2 * asin(sqrt(least(1.0, greatest(0.0, "
                "power(sin(radians((lat2-lat1)/2)), 2) + "
                "cos(radians(lat1)) * cos(radians(lat2)) * "
                "power(sin(radians((lon2-lon1)/2)), 2))))))"
            )
            literal = lambda value: "'" + str(value).replace("'", "''") + "'"
            column_spec = "{" + ",".join(f"{literal(col)}:'VARCHAR'" for col in spec["columns"]) + "}"
            escape_option = ("" if spec["escape"] is None
                             else f", escape={literal(spec['escape'])}")
            source = (f"SELECT * FROM read_csv({literal(spec['path'])}, header=true, "
                      f"delim={literal(spec['delimiter'])}, columns={column_spec}, "
                      f"auto_detect=false{escape_option}, strict_mode=true, null_padding=true, "
                      "parallel=false, all_varchar=true)")
            # Semantic corrections (unsupported metric/category/anchor logic)
            # and execution corrections (SQL binding, syntax, row cap) address
            # different failure stages. Exhausting one budget must not disable
            # retries for an SQL error discovered later during execution.
            execution_repair_budget = max_repairs
            empty_anchor_repair_used = False
            for attempt in range(execution_repair_budget + 1):
                try:
                    statements = connection.extract_statements(sql)
                except duckdb.ParserException as exc:
                    if attempt >= execution_repair_budget:
                        raise
                    repaired = self._repair_parse_error(query, target, spec["columns"], sql, exc)
                    if repaired["operation"] == "unsupported":
                        return {"file": path.name, "path": spec["path"], "sql": None,
                                "columns": [], "rows": [], "row_count": 0,
                                "operation": "unsupported", "reason": repaired["reason"],
                                "engine": "duckdb_direct_csv"}
                    sql = repaired["sql"]
                    continue
                if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
                    raise PermissionError("Only a single SELECT statement is allowed.")
                if re.search(r"\b(?:read_\w+|glob|query|query_table|httpfs|sqlite_scan|postgres_scan)\s*\(", sql, re.I):
                    if attempt >= execution_repair_budget:
                        raise PermissionError("Generated SQL cannot open files or execute indirect SQL.")
                    repaired = self._repair_source_reference(
                        query, target, spec["columns"], sql, {"indirect_file_function"}
                    )
                    if repaired["operation"] == "unsupported":
                        return {"file": path.name, "path": spec["path"], "sql": None,
                                "columns": [], "rows": [], "row_count": 0,
                                "operation": "unsupported", "reason": repaired["reason"],
                                "engine": "duckdb_direct_csv"}
                    sql = repaired["sql"]
                    continue
                try:
                    tables = connection.get_table_names(sql)
                except duckdb.ParserException as exc:
                    # get_table_names parses the statement independently of
                    # extract_statements and can be the first parser to reject
                    # a malformed generated SELECT (for example LIMIT before
                    # UNION ALL). Route it through the same bounded SQL repair
                    # path instead of failing before execution retries begin.
                    if attempt >= execution_repair_budget:
                        raise
                    repaired = self._repair_parse_error(query, target, spec["columns"], sql, exc)
                    if repaired["operation"] == "unsupported":
                        return {"file": path.name, "path": spec["path"], "sql": None,
                                "columns": [], "rows": [], "row_count": 0,
                                "operation": "unsupported", "reason": repaired["reason"],
                                "engine": "duckdb_direct_csv"}
                    sql = repaired["sql"]
                    continue
                if tables != {"source_1"}:
                    # A model may use the authorized file's basename as the
                    # table identifier despite the source_1-only contract.
                    # Bind that exact one-file alias to source_1; do not admit
                    # arbitrary names or cross-source references.
                    authorized_aliases = {Path(spec["path"]).name.casefold()}
                    if spec.get("file"):
                        authorized_aliases.add(str(spec["file"]).casefold())
                    if tables and {str(table).casefold() for table in tables} <= authorized_aliases:
                        bound_sql = sql
                        for alias in tables:
                            escaped = re.escape(str(alias))
                            pattern = (rf'(?i)(\b(?:FROM|JOIN)\s+)'
                                       rf'(?:"{escaped}"|`{escaped}`|\[{escaped}\]|{escaped})'
                                       rf'(?=\s|$)')
                            bound_sql, replacements = re.subn(pattern, r"\1source_1", bound_sql)
                            if replacements == 0:
                                break
                        else:
                            sql = bound_sql
                            logger.warning("Bound authorized filename reference to source_1 for %s", path.name)
                            continue
                    # LongCat sometimes emits a projection/aggregate over an
                    # observed column but omits FROM. Binding that query to the
                    # one authorized CSV is safe only when its SELECT refers
                    # to a real source column; constant-only SQL still goes
                    # through the repair prompt below.
                    if not tables:
                        bound_sql = self._bind_unqualified_select(sql, spec["columns"])
                        if bound_sql:
                            sql = bound_sql
                            logger.warning("Bound source-column SQL to the authorized CSV for %s", path.name)
                            continue
                    if attempt >= execution_repair_budget:
                        raise PermissionError(f"SQL must use only source_1; referenced {tables}.")
                    repaired = self._repair_source_reference(
                        query, target, spec["columns"], sql, tables
                    )
                    if repaired["operation"] == "unsupported":
                        return {"file": path.name, "path": spec["path"], "sql": None,
                                "columns": [], "rows": [], "row_count": 0,
                                "operation": "unsupported", "reason": repaired["reason"],
                                "engine": "duckdb_direct_csv"}
                    sql = repaired["sql"]
                    continue
                if re.search(r"\b(?:read_\w+|glob|query|query_table|httpfs|sqlite_scan|postgres_scan)\s*\(", sql, re.I):
                    raise PermissionError("Generated SQL cannot open files or execute indirect SQL.")
                if self._has_unstated_haversine_reference(sql, task_context):
                    return {"file": path.name, "path": spec["path"], "sql": None,
                            "columns": [], "rows": [], "row_count": 0,
                            "operation": "unsupported",
                            "reason": "SQL rejected: Haversine reference coordinates are not grounded in the request or source rows.",
                            "engine": "duckdb_direct_csv"}
                semantic_gap = (self._unsupported_name_as_category(sql, query, spec["columns"])
                                if not anchor_lookup else "")
                if semantic_gap:
                    return {"file": path.name, "path": spec["path"], "sql": None,
                            "columns": [], "rows": [], "row_count": 0,
                            "operation": "unsupported", "reason": semantic_gap,
                            "engine": "duckdb_direct_csv"}
                metric_gap = self._unsupported_metric(sql, distance_metric)
                if metric_gap:
                    raise ValueError(metric_gap)
                # This CTE scans the verified original file; it creates no copied table.
                executable = (f"WITH source_1 AS ({source}), " + sql.lstrip()[4:]
                              if re.match(r"^\s*WITH\b", sql, re.I)
                              else f"WITH source_1 AS ({source}) {sql}")
                timer = Timer(timeout, connection.interrupt)
                timer.daemon = True
                from .sql_audit import sql_attempts

                audit = sql_attempts.get()
                entry = {"sql": sql, "executed_sql": executable, "source": str(path)}
                if audit is not None:
                    audit.append(entry)
                timer.start()
                try:
                    cursor = connection.execute(executable)
                    columns = [item[0] for item in cursor.description]
                    records = cursor.fetchmany(limit + 1)
                    entry["rows_read"] = len(records)
                    has_more = len(records) > limit
                    entry.update(has_more=has_more, rows_returned=min(limit, len(records)))
                    rows = [dict(zip(columns, row)) for row in records[:limit]]
                    if coordinate_source and rows:
                        self._validate_coordinate_provenance(connection, source, spec["columns"], rows)
                    if (not rows and coordinate_source and spatial_request and not candidate_operation
                            and not schema_operation and not empty_anchor_repair_used
                            and attempt < execution_repair_budget):
                        # A syntactically valid exact-name lookup can still fail
                        # because the source uses a different spelling/order for
                        # a place or intersection. Treat zero matches as an
                        # anchor-resolution repair opportunity, not as proof
                        # that the geographic feature is absent.
                        empty_anchor_repair_used = True
                        repair_prompt = (
                            "The read-only query executed successfully but returned zero rows while resolving a "
                            "named geographic anchor. Re-evaluate the name against the actual source rows and "
                            "return one corrected read-only SELECT/WITH SELECT over source_1. Use only the listed "
                            "columns. For a road intersection, match both road-name components in the observed "
                            "Name field, allowing case, punctuation, spacing, direction abbreviations, and word "
                            "order to vary; return every plausible matching source row with its original name and "
                            "coordinates. For a single named place, try normalized and partial name matching. Do "
                            "not invent coordinates, collapse ambiguous matches, or use LIMIT 1. If no source row "
                            "supports the anchor, return operation=unsupported and explain that no grounded match "
                            "was found.\n"
                            f"Original request: {task_context}\nBranch operation: {query}\nTarget: {target}\n"
                            f"Observed columns: {json.dumps(spec['columns'], ensure_ascii=False)}\n"
                            f"Zero-row SQL: {sql}\n"
                            "Return JSON with exactly operation, sql, reason."
                        )
                        repaired_response = invoke_operation(self.llm, repair_prompt, max_tokens=2048,
                            response_format={"type": "json_schema", "json_schema": {
                                "name": "repair_zero_match_spatial_anchor", "strict": True, "schema": {
                                    "type": "object", "properties": {
                                        "operation": {"type": "string", "enum": ["query", "unsupported"]},
                                        "sql": {"type": ["string", "null"]},
                                        "reason": {"type": "string"}},
                                    "required": ["operation", "sql", "reason"],
                                    "additionalProperties": False}}})
                        repaired = json.loads(repaired_response.content)
                        if (set(repaired) != {"operation", "sql", "reason"}
                                or repaired["operation"] != "query"
                                or not isinstance(repaired["sql"], str)
                                or not repaired["sql"].strip()):
                            rows = []
                            break
                        sql = repaired["sql"]
                        logger.warning("LongCat broadened zero-match spatial anchor lookup for %s", path.name)
                        continue
                    break
                except (duckdb.BinderException, duckdb.ParserException,
                        duckdb.CatalogException, duckdb.ConversionException) as exc:
                    entry.update(error_type=type(exc).__name__, error=str(exc)[:1200])
                    scoped_sql = self._scope_qualify_aliases(sql, spec["columns"])
                    if scoped_sql and scoped_sql != sql and attempt < execution_repair_budget:
                        sql = scoped_sql
                        logger.warning("Scoped QUALIFY aliases for %s after %s",
                                       path.name, type(exc).__name__)
                        continue
                    # Give LongCat one chance to repair a generated SQL error.
                    # CSV reader/data failures and timeouts remain hard errors;
                    # the model cannot repair source bytes or skip evidence.
                    if attempt >= execution_repair_budget:
                        raise
                    repair_prompt = (
                        "Repair this generated DuckDB SQL after an execution error. Return JSON with exactly "
                        "operation, sql, reason. operation must be query and sql must be one read-only SELECT "
                        "or WITH SELECT over source_1. Preserve the requested semantics and use only these "
                        "observed VARCHAR columns. Do not invent columns, rows, joins, or predicates; if the "
                        "task cannot be answered from this file, return operation unsupported and sql null. "
                        "No file functions, cross-source joins, DDL, DML, or other tables. A self-join of source_1 "
                        "is allowed when needed to compare records within this same file. If multiple aliases are "
                        "present, qualify every column reference with its alias to avoid ambiguous bindings.\n"
                        f"Task: {query}\nTarget: {target}\nColumns: {json.dumps(spec['columns'], ensure_ascii=False)}\n"
                        f"Failed SQL: {sql}\nDuckDB error: {str(exc)[:3000]}"
                    )
                    repaired_response = invoke_operation(self.llm, repair_prompt, max_tokens=2048,
                        response_format={"type": "json_schema", "json_schema": {
                            "name": "repair_direct_csv_sql", "strict": True, "schema": {
                                "type": "object", "properties": {
                                    "operation": {"type": "string", "enum": ["query", "unsupported"]},
                                    "sql": {"type": ["string", "null"]},
                                    "reason": {"type": "string"}},
                                "required": ["operation", "sql", "reason"],
                                "additionalProperties": False}}})
                    repaired = json.loads(repaired_response.content)
                    if repaired["operation"] == "unsupported":
                        return {"file": path.name, "path": spec["path"], "sql": None,
                                "columns": [], "rows": [], "row_count": 0,
                                "operation": "unsupported", "reason": repaired["reason"],
                                "engine": "duckdb_direct_csv"}
                    if not isinstance(repaired["sql"], str) or not repaired["sql"].strip():
                        raise ValueError("LongCat SQL repair returned no query.") from exc
                    logger.warning("LongCat repaired generated SQL for %s after %s",
                                   path.name, type(exc).__name__)
                    sql = repaired["sql"]
                except ValueError as exc:
                    entry.update(error_type=type(exc).__name__, error=str(exc)[:1200])
                    if not str(exc).startswith("Coordinate provenance: ") or attempt >= execution_repair_budget:
                        raise
                    repair_prompt = (
                        "Rewrite the failed query as one concise, read-only SELECT/WITH SELECT over source_1. "
                        "Return only columns needed for the answer; never SELECT *. Filter early; use aggregates "
                        "for counts and ORDER BY/LIMIT for ranked lists. For spatial rankings, retain source-grounded "
                        "anchor/candidate coordinates and use ROW_NUMBER per anchor with N<=20. The TOTAL output "
                        f"must be under {limit} rows. Preserve the requested meaning; do not truncate results in Python. "
                        "If the exact answer cannot fit this cap, return unsupported and explain briefly. "
                        "Return JSON {operation,sql,reason}; use only listed columns and source_1.\n"
                        f"Request: {task_context[:1200]}\nBranch: {query[:1200]}\nTarget: {target[:300]}\n"
                        f"Columns: {json.dumps(spec['columns'], ensure_ascii=False)}\n"
                        f"Failed SQL: {sql[:2500]}\nMeasured validation error: {str(exc)[:700]}"
                    )
                    repaired_response = invoke_operation(self.llm, repair_prompt, max_tokens=2048,
                        response_format={"type": "json_schema", "json_schema": {
                            "name": "repair_oversized_direct_csv_sql", "strict": True, "schema": {
                                "type": "object", "properties": {
                                    "operation": {"type": "string", "enum": ["query", "unsupported"]},
                                    "sql": {"type": ["string", "null"]},
                                    "reason": {"type": "string"}},
                                "required": ["operation", "sql", "reason"],
                                "additionalProperties": False}}})
                    repaired = json.loads(repaired_response.content)
                    if repaired["operation"] == "unsupported":
                        return {"file": path.name, "path": spec["path"], "sql": None,
                                "columns": [], "rows": [], "row_count": 0,
                                "operation": "unsupported", "reason": repaired["reason"],
                                "engine": "duckdb_direct_csv"}
                    if not isinstance(repaired["sql"], str) or not repaired["sql"].strip():
                        raise ValueError("LongCat coordinate validation repair returned no query.") from exc
                    logger.warning("LongCat bounded generated SQL for %s after coordinate validation failure", path.name)
                    sql = repaired["sql"]
                except Exception as exc:
                    entry.update(error_type=type(exc).__name__, error=str(exc)[:1200])
                    raise
                finally:
                    timer.cancel()
        logger.info("DuckDB direct CSV query completed: %s (%d rows)", path.name, len(rows))
        return {"file": path.name, "path": spec["path"], "sql": sql,
                "columns": columns, "rows": rows, "row_count": len(rows), "engine": "duckdb_direct_csv",
                "distance_metric": distance_metric or "declared_by_source_SQL",
                "has_more": has_more, "minimum_row_count": len(rows) + int(has_more)}

    @staticmethod
    def _validate_coordinate_provenance(connection, source, columns, rows):
        """Check measured spatial outputs against original records, independently of model SQL."""
        names = {str(column).casefold(): str(column) for column in columns}
        def field(options):
            return next(names[name] for name in options if name in names)
        quote = lambda name: '"' + name.replace('"', '""') + '"'
        name = quote(field(("name", "title", "label")))
        lat = quote(field(("lat", "latitude")))
        lon = quote(field(("long", "lon", "lng", "longitude")))
        observed = set(connection.execute(
            f"SELECT {name}, TRY_CAST({lat} AS DOUBLE), TRY_CAST({lon} AS DOUBLE) FROM ({source})"
        ).fetchall())
        for prefix in ("anchor", "candidate"):
            keys = (prefix + "_name", prefix + "_lat", prefix + "_lon")
            for row in rows:
                if not all(key in row for key in keys):
                    continue
                try:
                    value = (row[keys[0]], float(row[keys[1]]), float(row[keys[2]]))
                except (TypeError, ValueError):
                    raise ValueError(f"Coordinate provenance: invalid {prefix} coordinates.")
                if value not in observed:
                    raise ValueError(f"Coordinate provenance: {prefix} tuple {value!r} is absent from the original source. "
                                     "Read the name and full precision coordinates together from source_1.")

    @staticmethod
    def _scope_qualify_aliases(sql, columns):
        """Move a QUALIFY ROW_NUMBER filter outside its SELECT alias scope."""
        if not re.match(r"^\s*SELECT\b", sql, re.I) or re.search(r"\bWITH\b", sql, re.I):
            return None
        match = re.search(
            r"\s+QUALIFY\s+ROW_NUMBER\s*\(\s*\)\s*OVER\s*\(\s*"
            r"PARTITION\s+BY\s+(?P<partition>[^)]*?)\s+ORDER\s+BY\s+"
            r"(?P<ordering>[^)]*?)\s*\)\s*<=\s*(?P<limit>\d+)\s*;?\s*$",
            sql, re.I | re.S,
        )
        if not match:
            return None
        aliases = {str(column).casefold() for column in columns}
        keys = [key.strip().strip('"`[]') for key in match.group("partition").split(",")]
        if (not keys or any(not re.fullmatch(r"[A-Za-z_][\w$]*", key) for key in keys)
                or any(key.casefold() in aliases for key in keys)
                or not match.group("ordering").strip()):
            return None
        prefix = sql[:match.start()].rstrip()
        rank = (f"ROW_NUMBER() OVER (PARTITION BY {match.group('partition')} "
                f"ORDER BY {match.group('ordering').strip()}) AS __row_rank")
        return (f"SELECT * FROM (SELECT __ranked_source.*, {rank} "
                f"FROM ({prefix}) AS __ranked_source) AS __ranked "
                f"WHERE __row_rank <= {match.group('limit')}")

    @staticmethod
    def _unsupported_metric(sql: str, configured_metric: str) -> str:
        if configured_metric == "euclidean_degrees" and re.search(
            r"\b(?:sin|cos|asin|acos|atan2|radians|st_distance_sphere|st_distance_spheroid)\s*\(", sql, re.I
        ):
            return "Generated SQL changed the configured euclidean_degrees ranking to a spherical/metre metric. Preserve the configured source-coordinate Euclidean metric."
        return ""

    @staticmethod
    def _bind_unqualified_select(sql: str, columns: list[str]) -> str | None:
        """Add the sole bound CSV source to a column-backed SELECT missing FROM."""
        if not re.match(r"^\s*SELECT\b", sql, re.I) or re.search(r"\bFROM\b", sql, re.I):
            return None
        refers_to_column = any(
            re.search(rf'(?<![\w])(?:"{re.escape(str(column))}"|{re.escape(str(column))})(?![\w])',
                      sql, re.I)
            for column in columns
        )
        if not refers_to_column:
            return None
        clause = re.search(r"\b(?:WHERE|GROUP\s+BY|HAVING|QUALIFY|ORDER\s+BY|LIMIT)\b", sql, re.I)
        if clause:
            return sql[:clause.start()].rstrip() + " FROM source_1 " + sql[clause.start():]
        return sql.rstrip().rstrip(";") + " FROM source_1"

    @staticmethod
    def _unsupported_name_as_category(sql: str, task: str, columns: list[str]) -> str:
        """Reject fuzzy identifier matching used as an unobserved category filter.

        A name column can identify an entity, but it cannot establish that the
        entity belongs to an amenity/type category. Permit fuzzy name search
        only when the task explicitly asks for name-text matching or the SQL
        literal is a visibly named entity copied from the task.
        """
        category_pattern = re.compile(r"(?:category|categories|type|class|kind|amenity|subtype|classification)", re.I)
        category_fields = [column for column in columns if category_pattern.search(column)]
        identifier_columns = {column.casefold() for column in columns
                              if re.search(r"(?:^|_)(?:name|title|label)(?:$|_)", column, re.I)}
        if not identifier_columns:
            return ""
        explicit_name_search = re.search(
            r"\b(name|named|called)\b.{0,50}\b(contains?|includes?|matches?|search|substring|text)\b|"
            r"\b(contains?|includes?|matches?|substring)\b.{0,50}\b(name|title|label)\b",
            task, re.I,
        )
        if explicit_name_search:
            return ""
        for column in identifier_columns:
            escaped = re.escape(column)
            match = re.search(
                rf"(?:LOWER\s*\(\s*)?\b{escaped}\b\s*\)?\s+(?:I?LIKE|SIMILAR\s+TO)\s+'%([^%']+)%'|"
                rf"\b(?:contains|starts_with|ends_with)\s*\(\s*{escaped}\s*,\s*'([^']+)'\s*\)",
                sql, re.I,
            )
            if not match:
                continue
            value = next((group for group in match.groups() if group is not None), "").strip().strip("%")
            # A proper-name anchor is allowed when it is visibly present in
            # the task. Lower-case generic labels such as "bar" or "cafe"
            # are not evidence of a category.
            named_phrases = re.findall(
                r"\b[A-Z][\w'-]*(?:(?:\s+(?:&|and|of|the)\s+|\s+)[A-Z][\w'-]*){0,5}\b", task
            )
            if any(value.casefold() in phrase.casefold() or phrase.casefold() in value.casefold()
                   for phrase in named_phrases):
                continue
            if category_fields and not any(re.search(rf"\b{re.escape(field)}\b", sql, re.I)
                                           for field in category_fields):
                return (f"The source has category fields {category_fields!r}, but the generated SQL filters only "
                        f"identifier field {column!r}. No SQL was executed.")
            if category_fields:
                continue
            return (f"The source has no category/type field, so fuzzy matching {column!r} against "
                    f"{value!r} cannot establish the requested category. No SQL was executed.")
        return ""

    def _repair_parse_error(self, query: str, target: str, columns: list[str],
                            sql: str, error: Exception) -> dict:
        prompt = (
            "Repair the syntax of this generated DuckDB statement. Return JSON with exactly operation, sql, reason. "
            "operation must be query with one read-only SELECT or WITH SELECT over source_1, or unsupported with "
            "sql null if the task cannot be represented using the observed columns. Preserve the original task and "
            "all answer-relevant predicates. Use only the listed VARCHAR columns. For coordinate math, use valid "
            "DuckDB casts such as TRY_CAST(source_alias.\"Lat\" AS DOUBLE); TRY_CAST requires an explicit "
            "AS type inside its parentheses. No file functions, other tables, "
            "DDL, DML, or multiple statements.\n"
            f"Task: {query}\nTarget: {target}\nColumns: {json.dumps(columns, ensure_ascii=False)}\n"
            f"Invalid SQL: {sql}\nDuckDB parser error: {str(error)[:3000]}"
        )
        response = invoke_operation(self.llm, prompt, max_tokens=2048,
            response_format={"type": "json_schema", "json_schema": {
                "name": "repair_csv_sql_parse_error", "strict": True, "schema": {
                    "type": "object", "properties": {
                        "operation": {"type": "string", "enum": ["query", "unsupported"]},
                        "sql": {"type": ["string", "null"]}, "reason": {"type": "string"}},
                    "required": ["operation", "sql", "reason"], "additionalProperties": False}}})
        repaired = json.loads(response.content)
        if set(repaired) != {"operation", "sql", "reason"}:
            raise ValueError("LongCat parser correction returned an invalid SQL repair contract.") from error
        if repaired["operation"] == "query" and (not isinstance(repaired["sql"], str) or not repaired["sql"].strip()):
            raise ValueError("LongCat parser correction returned an empty SQL query.") from error
        if repaired["operation"] == "query" and repaired.get("sql") and re.search(
            r"\b(?:distance|haversine|nearest|closest|within)\b", query, re.I
        ):
            coordinate_names = (
                r"(?:\"(?:Lat|Long|Lon|Latitude|Longitude|a_lat|a_long|anchor_lat|anchor_lon|"
                r"candidate_lat|candidate_lon)\"|(?:[A-Za-z_][A-Za-z0-9_]*\.)?"
                r"(?:Lat|Long|Lon|Latitude|Longitude|a_lat|a_long|anchor_lat|anchor_lon|"
                r"candidate_lat|candidate_lon))"
            )
            repaired_sql = re.sub(
                rf"\bTRY_CAST\s*\(\s*({coordinate_names})\s*\)",
                r"TRY_CAST(\1 AS DOUBLE)", repaired["sql"], flags=re.I,
            )
            if repaired_sql != repaired["sql"]:
                logger.warning("Added the required DOUBLE type to malformed coordinate TRY_CAST in repaired SQL")
                repaired["sql"] = repaired_sql
        logger.warning("LongCat repaired SQL syntax before read-only validation")
        return repaired

    def _repair_source_reference(self, query: str, target: str, columns: list[str],
                                 sql: str, referenced_tables: set[str]) -> dict:
        prompt = (
            "Repair this read-only DuckDB SQL because it did not read the bound CSV source. Return JSON with "
            "exactly operation, sql, reason. operation must be query with one SELECT or WITH SELECT that reads "
            "source_1, or unsupported with sql null only if the task cannot be answered from the observed "
            "columns. Preserve the requested filters and calculations. Do not use constants as substitutes for "
            "measured source data, other tables, file functions, DDL, DML, or multiple statements. All observed "
            "columns are VARCHAR; cast numeric values explicitly.\n"
            f"Task: {query}\nTarget: {target}\nColumns: {json.dumps(columns, ensure_ascii=False)}\n"
            f"Invalid SQL: {sql}\nReferenced tables: {json.dumps(sorted(referenced_tables))}"
        )
        response = invoke_operation(self.llm, prompt, max_tokens=2048,
            response_format={"type": "json_schema", "json_schema": {
                "name": "repair_csv_source_reference", "strict": True, "schema": {
                    "type": "object", "properties": {
                        "operation": {"type": "string", "enum": ["query", "unsupported"]},
                        "sql": {"type": ["string", "null"]}, "reason": {"type": "string"}},
                    "required": ["operation", "sql", "reason"], "additionalProperties": False}}})
        repaired = json.loads(response.content)
        if set(repaired) != {"operation", "sql", "reason"}:
            raise ValueError("LongCat source-reference repair returned an invalid SQL repair contract.")
        if repaired["operation"] == "query" and (
            not isinstance(repaired["sql"], str) or not repaired["sql"].strip()
        ):
            raise ValueError("LongCat source-reference repair returned an empty SQL query.")
        logger.warning("LongCat repaired SQL that did not reference the bound CSV source")
        return repaired

    @staticmethod
    def _inspection_cannot_satisfy_task(task: str) -> bool:
        """A schema-only operation cannot complete a value or record lookup."""
        task_without_metadata_counts = re.sub(
            r"\b(?:row|record)\s+counts?\b", " ", str(task), flags=re.I)
        asks_for_data = re.search(
            r"\b(records?|rows?|coordinates?|latitude|longitude|values?|nearest|distance|rank|within|"
            r"count|sample|distinct|distribution|frequency|non-null|examples?)\b",
            task_without_metadata_counts, re.I,
        )
        asks_for_rows = re.search(
            r"\b(?:retrieve|find|return|select|list)\b.{0,80}\b(?:rows?|records?)\b",
            task_without_metadata_counts, re.I,
        )
        asks_for_schema = re.search(
            r"\b(schema|columns?|fields?|attributes?|headers?|data types?)\b",
            task, re.I,
        )
        return bool((asks_for_data or asks_for_rows) and asks_for_schema)
