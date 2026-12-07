"""
Geo Tool — 地理空间数据操作

面向 GeoJSON/Shapefile 数据
支持空间查询、聚合、缓冲区分析等
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any
import json
import html
import re

from .registry import ToolInterface

logger = logging.getLogger(__name__)


class IncompleteSpatialEvidenceError(ValueError):
    """A valid spatial operation is missing one of its required input geometries."""

    def __init__(self, message: str, missing: list[str]):
        super().__init__(message)
        self.missing = missing


class GeoTool(ToolInterface):
    """地理空间工具"""

    name = "geo"
    description = "对 GeoJSON/Shapefile 地理空间数据进行查询、筛选、聚合分析；可选定位已召回 JSON/GeoJSON 内的真实 Feature 与 geometry"
    input_contract = {
        "query": "str — 查询意图",
        "pointers": "list[dict] — 数据源指针，包含 path、geometry_type、bbox",
        "search_json_structure": "可选操作 — 同对象结构谓词、Feature Pointer、原始 geometry 验证；需要 Sidecar 和启用开关",
    }
    output_contract = {
        "summary": "str — 执行结果摘要",
        "data": "any — 执行结果数据",
        "trace": "list[str] — 执行步骤",
        "feature_evidence": "可选 list[dict] — Feature Pointer、原始对象、源文件 SHA256、验证记录",
        "complete": "可选 bool — 内部搜索是否完整，预算停止时为 false",
    }

    def __init__(self, lazy_enabled=None, sidecar_root=None, embedding_service=None):
        from ..geo_json_retrieval.config import enabled, sidecar_root as configured_root
        self.lazy_enabled = enabled() if lazy_enabled is None else bool(lazy_enabled)
        self.sidecar_root = Path(sidecar_root) if sidecar_root is not None else configured_root()
        self.embedding_service=embedding_service

    def search_json_structure(self, query: str, source_node_id: str, pointer: dict,
                              spec=None, llm_client=None, operation_cache=None, **budget):
        """Read-only optional operation on an already retrieved source Pointer."""
        from ..geo_json_retrieval import search_json_structure
        from ..geo_json_retrieval.contracts import JSONStructureSearchRequest,JSONStructureSearchResponse
        from ..geo_json_retrieval.sidecar_builder import discover_scope
        if spec is None and 'timeout_ms' not in budget:
            import os
            # This operation also includes remote schema compilation/binding.
            # Explicit caller deadlines and known-AST defaults remain authoritative.
            budget['timeout_ms'] = int(os.getenv('JSON_LAZY_NL_TIMEOUT_MS', '60000'))
        request=JSONStructureSearchRequest(query=query,source_node_id=source_node_id,pointer=pointer,**budget)
        import time
        scope_started=time.monotonic()
        scope_validation_bytes=0 if 'scope_pointer' in pointer else Path(pointer['path']).stat().st_size
        try:
            scope=pointer['scope_pointer'] if 'scope_pointer' in pointer else discover_scope(pointer['path'],self.sidecar_root)
        except ValueError as exc:
            raise RuntimeError(f"GeoJSON scope discovery failed for {pointer.get('path')}: {exc}") from exc
        result=search_json_structure(
            source=pointer['path'], query=query, source_node_id=source_node_id,
            root=self.sidecar_root, spec=spec, llm=llm_client,
            scope_pointer=scope, budget=request.budget(),
            embedding_service=self.embedding_service,
            operation_cache=operation_cache,
        )
        result['scope_discovery_bytes_read']=scope_validation_bytes
        result['integrity_bytes_read']=result.get('integrity_bytes_read',0)+scope_validation_bytes
        result['scope_and_search_elapsed_ms']=round((time.monotonic()-scope_started)*1000,3)
        return JSONStructureSearchResponse.model_validate(result).model_dump()

    def execute(self, query: str, target: str, pointers: list[dict],
                llm_client=None, structure_spec=None, structure_budget=None,
                operation_cache=None, context: dict | None = None,
                operation_query: str | None = None) -> dict:
        """执行地理空间操作"""
        trace = []
        results = []
        structure_results = []
        operation_query = operation_query or query
        if llm_client is not None and pointers and all(
            Path(str(item.get("path", ""))).suffix.lower() == ".geojson" for item in pointers
        ):
            from .spatial_contract import SpatialContractExecutor
            return SpatialContractExecutor(llm_client).execute(
                operation_query, pointers, context or {})

        if self._is_point_set_in_polygon_count_query(operation_query) and not self.lazy_enabled:
            source_files = []
            all_features = []
            seen_sources = set()
            for pointer in pointers:
                file_path = str(pointer.get("path", ""))
                if not file_path or not Path(file_path).is_file():
                    raise FileNotFoundError(f"Geo tool source is unavailable: {file_path!r}.")
                canonical = str(Path(file_path).resolve())
                if canonical in seen_sources:
                    continue
                seen_sources.add(canonical)
                suffix = Path(file_path).suffix.lower()
                if suffix in {".json"}:
                    with open(file_path, "r", encoding="utf-8", errors="strict") as stream:
                        preview = json.load(stream)
                    if not isinstance(preview, dict) or preview.get("type") != "FeatureCollection":
                        continue
                elif suffix not in {".geojson", ".shp", ".gpkg", ".gml", ".kml", ".gpx", ".zip"}:
                    continue
                features = self._load_vector_features(file_path, pointer)
                source_files.append(file_path)
                all_features.extend({**feature, "__source_file": file_path} for feature in features)
            try:
                spatial_result = self._count_point_features_in_polygon(
                    all_features, operation_query, pointers, trace,
                )
            except IncompleteSpatialEvidenceError as exc:
                trace.append(f"Spatial count is incomplete: {exc}")
                return {
                    "summary": f"空间计数尚未完成：{exc}",
                    "conclusion": "所需点图层或目标面要素尚未明确，不能给出空间计数。",
                    "data": [],
                    "tool_used": "geo",
                    "tool_status": "incomplete",
                    "evidence_gaps": exc.missing,
                    "follow_up_queries": [],
                    "trace": trace,
                }
            results.append({
                "file": ", ".join(source_files),
                "features_matched": len(all_features),
                "result": spatial_result,
            })

        if self._is_point_in_polygon_query(operation_query) and not self.lazy_enabled:
            source_files = []
            all_features = []
            parent_result = (context or {}).get("parent_result")
            if not self._contains_geometry(parent_result, {"Polygon", "MultiPolygon"}):
                pointers = self._select_geometry_layer_pointers(operation_query, pointers, trace)
            else:
                trace.append("Using the directly preceding Query Tree node's retrieved target polygons")
                pointers = []
            for ptr in pointers:
                file_path = ptr.get("path", "")
                if not file_path or not Path(file_path).exists():
                    raise FileNotFoundError(f"Geo tool source is unavailable: {file_path!r}.")
                declared_types = ptr.get("geometry_types")
                if declared_types is None and "geometry_type" in ptr:
                    declared_types = [ptr.get("geometry_type")]
                if declared_types is not None:
                    if isinstance(declared_types, str):
                        declared_types = [declared_types]
                    if not isinstance(declared_types, (list, tuple, set)):
                        raise TypeError(f"GeoJSON pointer geometry_types must be a sequence: {file_path}.")
                    usable_types = {str(kind) for kind in declared_types} & {"Point", "Polygon", "MultiPolygon"}
                    if not usable_types:
                        trace.append(
                            f"跳过非点面空间源 {file_path}: pointer geometry_types={list(declared_types)}"
                        )
                        continue
                features = self._load_vector_features(file_path, ptr)
                source_files.append(file_path)
                all_features.extend({**feature, "__source_file": file_path} for feature in features)
            try:
                spatial_result = self._point_in_polygon(all_features, operation_query, context, trace)
            except IncompleteSpatialEvidenceError as exc:
                # Missing geometry is a branch result, not a server failure. JEV
                # needs the incomplete status to activate the Planner's declared
                # evidence-gathering path (or report the unresolved branch).
                trace.append(f"Spatial operation is incomplete: {exc}")
                return {
                    "summary": f"空间操作尚未完成：{exc}",
                    "conclusion": "所需空间要素尚未全部检索到，不能给出空间关系结论。",
                    "data": [],
                    "tool_used": "geo",
                    "tool_status": "incomplete",
                    "evidence_gaps": exc.missing,
                    "follow_up_queries": [],
                    "trace": trace,
                }
            results.append({
                "file": ", ".join(source_files),
                "features_matched": len(all_features),
                "result": spatial_result,
            })

        if not results and self._requests_geometry_layer(operation_query or query):
            pointers = self._select_geometry_layer_pointers(
                operation_query or query, pointers, trace
            )
        for ptr in ([] if results else pointers):
            file_path = ptr.get("path", "")
            if not file_path or not Path(file_path).exists():
                raise FileNotFoundError(f"Geo tool source is unavailable: {file_path!r}.")

            if self.lazy_enabled and file_path.lower().removesuffix('.gz').endswith(
                    ('.geojson', '.json', '.jsonl', '.ndjson')):
                detail = self.search_json_structure(
                    query, ptr.get('source_node_id', ''), ptr, spec=structure_spec,
                    llm_client=llm_client, **(structure_budget or {}),
                    operation_cache=operation_cache,
                )
                structure_results.append(detail)
                if detail.get('status') == 'error' or detail.get('errors'):
                    raise RuntimeError(f"GeoJSON structure search failed for {file_path}: {detail.get('errors')}")
                if not detail.get('complete'):
                    raise RuntimeError(
                        f"GeoJSON structure search was incomplete for {file_path}: {detail.get('stop_reason')}"
                    )
                if detail.get('file_overview'):
                    results.append({'file': file_path, 'result': detail, 'file_level_overview': True})
                    continue
                if detail.get('compiled_spec', {}).get('requires_internal_evidence') and not detail.get('unresolved_bindings'):
                    results.append({'file': file_path, 'features_matched': len(detail['evidence']),
                                    'result': detail, 'structure_search': True})
                    continue
                raise RuntimeError(f"GeoJSON query did not produce a verified operation for {file_path}.")
            result = self._process_file(
                file_path, query, ptr, trace, context=context,
                operation_query=operation_query,
            )
            if result is None:
                raise RuntimeError(f"GeoTool returned no result for source {file_path}.")
            results.append(result)

        if results:
            summary = self._summarize_results(results, query)
        else:
            summary = "未找到匹配地理数据"

        response = {
            "summary": summary,
            "conclusion": summary,
            "data": results,
            "tool_used": "geo",
            "trace": trace,
        }
        if structure_results:
            active = [r for r in structure_results if r.get('stop_reason') != 'file_level_only' or r.get('file_overview')]
            response['structure_search'] = structure_results
            response['feature_evidence'] = [e for r in structure_results for e in r['evidence']]
            if active:
                response['complete'] = all(r['complete'] for r in active)
                requires_feature_evidence = [
                    item for item in active
                    if item.get('compiled_spec', {}).get('requires_internal_evidence') is True
                ]
                verified_empty = (
                    bool(requires_feature_evidence)
                    and all(
                        item.get('complete') is True
                        and item.get('stop_reason') == 'verified_empty'
                        and not item.get('evidence')
                        for item in requires_feature_evidence
                    )
                    and not response['feature_evidence']
                )
                response['status'] = (
                    'incomplete' if not response['complete']
                    else 'no_match' if verified_empty
                    else 'completed'
                )
                if verified_empty:
                    response['evidence_gaps'] = [
                        'A complete GeoJSON feature search returned no matching feature.'
                    ]
                if not response['complete']:
                    reason = ', '.join(str(r['stop_reason']) for r in active if not r['complete'])
                    response['summary'] = f"[Feature search incomplete: {reason}; no exhaustive absence claim] " + summary
                    response['conclusion'] = response['summary']
        no_match = bool(results) and all(
            isinstance(item.get("result"), dict) and item["result"].get("no_match")
            for item in results
        )
        if no_match:
            response["status"] = "no_match"
            response["evidence_gaps"] = [
                "No feature matching the branch entity was present in the retrieved GeoJSON pointers."
            ]
        return response

    def _process_file(self, file_path: str, query: str,
                      pointer: dict, trace: list[str], context: dict | None = None,
                      operation_query: str | None = None) -> dict:
        """处理单个文件"""
        import json
        suffix = Path(file_path).suffix.lower()
        if suffix in {".tif", ".tiff", ".vrt"}:
            try:
                import rasterio
            except ImportError as exc:
                raise RuntimeError("Raster GIS operations require Rasterio.") from exc
            with rasterio.open(file_path) as raster:
                result = {
                    "width": raster.width, "height": raster.height,
                    "band_count": raster.count, "crs": str(raster.crs) if raster.crs else None,
                    "bounds": [float(value) for value in raster.bounds],
                    "resolution": [float(value) for value in raster.res],
                    "band_descriptions": list(raster.descriptions),
                }
            trace.append(f"读取栅格 {file_path}: {result['width']}x{result['height']}, {result['band_count']} bands")
            return {"file": file_path, "features_matched": 0, "result": result,
                    "geometry_types": {"raster": result["band_count"]}}
        if suffix in {".shp", ".gpkg", ".gml", ".kml", ".gpx"}:
            try:
                import geopandas as gpd
            except ImportError as exc:
                raise RuntimeError("Vector GIS operations require GeoPandas.") from exc
            source = (f"zip://{file_path}!{pointer['archive_member']}"
                      if pointer.get("archive_member") else file_path)
            frame = gpd.read_file(source, layer=pointer.get("layer"))
            geojson_data = json.loads(frame.to_json())
        elif suffix == ".zip" and pointer.get("archive_member"):
            try:
                import geopandas as gpd
            except ImportError as exc:
                raise RuntimeError("Vector GIS operations require GeoPandas.") from exc
            source = f"zip://{file_path}!{pointer['archive_member']}"
            frame = gpd.read_file(source, layer=pointer.get("layer"))
            geojson_data = json.loads(frame.to_json())
        else:
            with open(file_path, "r", encoding="utf-8", errors="strict") as f:
                geojson_data = json.load(f)

        features = geojson_data.get("features", [])
        if not features:
            raise ValueError(f"GeoJSON source contains no features: {file_path}")

        trace.append(f"读取 GIS 图层 {pointer.get('layer', '')} {file_path}: {len(features)} 个要素")

        result = self._execute_intent(
            features, query, trace, context=context, operation_query=operation_query,
        )

        return {
            "file": file_path,
            "features_matched": len(features),
            "result": result,
            "geometry_types": self._count_geometry_types(features),
        }

    @staticmethod
    def _load_vector_features(file_path: str, pointer: dict) -> list[dict]:
        """Load all vector features needed by one explicit cross-file spatial operation."""
        suffix = Path(file_path).suffix.lower()
        if suffix in {".tif", ".tiff", ".vrt"}:
            raise ValueError(f"Point-in-polygon does not accept raster input: {file_path}.")
        if suffix in {".shp", ".gpkg", ".gml", ".kml", ".gpx"} or (
            suffix == ".zip" and pointer.get("archive_member")
        ):
            try:
                import geopandas as gpd
            except ImportError as exc:
                raise RuntimeError("Vector GIS operations require GeoPandas.") from exc
            source = (f"zip://{file_path}!{pointer['archive_member']}"
                      if pointer.get("archive_member") else file_path)
            frame = gpd.read_file(source, layer=pointer.get("layer"))
            geojson_data = json.loads(frame.to_json())
        else:
            with open(file_path, "r", encoding="utf-8", errors="strict") as f:
                geojson_data = json.load(f)
        features = geojson_data.get("features")
        if not isinstance(features, list) or not features:
            raise ValueError(f"GeoJSON source contains no features: {file_path}")
        if any(not isinstance(feature, dict) or not isinstance(feature.get("geometry"), dict)
               for feature in features):
            raise ValueError(f"GeoJSON source contains a malformed feature: {file_path}")
        return features

    @staticmethod
    def _is_point_in_polygon_query(query: str) -> bool:
        query_lower = query.casefold()
        explicit_markers = (
            "point-in-polygon", "point in polygon", "containment test", "within polygon",
            "polygon contains", "inside the polygon", "落在哪个面", "点落面", "点在面内",
        )
        if any(marker in query_lower for marker in explicit_markers):
            return True

        # Natural language requests for the area/zone containing a located
        # feature are the same deterministic point-in-polygon operation.
        # This is operation recognition, not a data or model fallback.
        asks_for_containing_area = any(marker in query_lower for marker in (
            "which planning area", "what planning area", "planning area containing",
            "planning area is", "which area contains", "which area is", "what area is",
            "which zone contains", "which zone is", "which district contains",
            "located within", "lies within", "falls within", "belongs to which",
            "位于哪个规划区", "属于哪个规划区", "落在哪个区域", "位于哪个区域",
            "属于哪个区域", "哪个区域包含", "哪个面包含",
        ))
        has_located_feature = any(marker in query_lower for marker in (
            "station", "mrt", "bus stop", "location", "point", "feature",
            "站", "地点", "位置", "点",
        ))
        return asks_for_containing_area and has_located_feature

    @staticmethod
    def _is_point_set_in_polygon_count_query(query: str) -> bool:
        """Recognize a count over a point layer constrained by a named area."""
        normalized = GeoTool._normalized_text(query)
        asks_for_count = bool(re.search(
            r"\bhow many\b|\bnumber of\b|\bcount\b|\btotal\b|多少|数量|几个|几所|几家",
            normalized,
        ))
        has_containment = bool(re.search(
            r"\b(?:fall|falls|lie|lies|located|are|is)\s+(?:located\s+)?(?:within|inside)\b|"
            r"\bwithin\b|\binside\b|\bcontained in\b|\bcontained within\b|"
            r"位于|落在|包含在",
            normalized,
        ))
        names_area = bool(re.search(
            r"\bplanning area\b|\bdistrict\b|\bregion\b|\bzone\b|\bpolygon\b|"
            r"\bboundary\b|规划区|行政区|区域|边界|多边形",
            normalized,
        ))
        return asks_for_count and has_containment and names_area

    @classmethod
    def _count_point_features_in_polygon(cls, features: list[dict], query: str,
                                         pointers: list[dict], trace: list[str]) -> dict:
        """Count a semantically selected point layer covered by a named polygon.

        This uses only the retrieved sources. If the point layer or target area
        is ambiguous, return an explicit incomplete result instead of guessing.
        """
        import hashlib
        from shapely.geometry import Point, shape

        query_norm = cls._normalized_text(query)
        area_match = re.search(
            r"\b(?:within|inside|in)\s+(?:the\s+)?(.+?)\s+"
            r"(?:planning\s+area|district|region|zone|area)\b",
            query_norm,
        )
        if not area_match:
            raise IncompleteSpatialEvidenceError(
                "A point-set count requires an explicitly named target area.",
                ["a named target planning area, district, region, or zone"],
            )
        area_name = re.sub(r"\s+", " ", area_match.group(1)).strip()
        area_terms = set(area_name.split())
        generic = {
            "a", "an", "the", "how", "many", "number", "count", "total", "of", "for", "from", "to",
            "and", "or", "are", "is", "fall", "falls", "lie", "lies", "located", "within", "inside",
            "in", "planning", "area", "district", "region", "zone", "polygon", "boundary", "boundaries",
            "point", "points", "location", "locations", "feature", "features", "dataset", "data",
            "singapore", "use", "using", "cite", "evidence", "recorded",
        }
        subject_terms = set(query_norm.split()) - generic - area_terms

        by_source: dict[str, list[dict]] = {}
        for feature in features:
            source = str(feature.get("__source_file", ""))
            geometry = feature.get("geometry") or {}
            if geometry.get("type") not in {"Point", "Polygon", "MultiPolygon"}:
                continue
            by_source.setdefault(source, []).append(feature)
        point_sources = []
        polygons = []
        pointer_by_path = {
            str(Path(str(item.get("path", ""))).resolve()): item
            for item in pointers if item.get("path")
        }
        for source, items in by_source.items():
            points = [item for item in items if (item.get("geometry") or {}).get("type") == "Point"]
            areas = [item for item in items if (item.get("geometry") or {}).get("type") in {"Polygon", "MultiPolygon"}]
            if points:
                pointer = pointer_by_path.get(str(Path(source).resolve()), {})
                descriptor = " ".join(str(pointer.get(key, "")) for key in (
                    "path", "file", "name", "description", "entities", "keywords",
                )) or source
                source_terms = set(cls._normalized_text(descriptor).split())
                source_terms |= {word[:-1] for word in tuple(source_terms) if len(word) > 4 and word.endswith("s")}
                score = len(source_terms & subject_terms)
                point_sources.append((score, source, points))
            for feature in areas:
                props = cls._expanded_properties(feature)
                values = [str(value) for value in props.values() if value not in (None, "")]
                if any(area_name in cls._normalized_text(value) for value in values):
                    polygons.append(feature)

        if not point_sources:
            raise IncompleteSpatialEvidenceError(
                "No retrieved Point layer is available for the requested count.",
                ["a retrieved point layer matching the requested object class"],
            )
        best_score = max(item[0] for item in point_sources)
        if best_score > 0:
            point_sources = [item for item in point_sources if item[0] == best_score]
        unique_point_sources = {}
        for _, source, points in point_sources:
            digest = hashlib.sha256(Path(source).read_bytes()).hexdigest()
            unique_point_sources.setdefault(digest, (source, points))
        if len(unique_point_sources) != 1:
            raise IncompleteSpatialEvidenceError(
                f"The retrieved point layer is ambiguous across {len(unique_point_sources)} distinct sources.",
                ["one semantically matched point dataset or an explicit source scope"],
            )
        point_source, points = next(iter(unique_point_sources.values()))

        unique_polygons = {}
        for feature in polygons:
            key = json.dumps(
                {"geometry": feature.get("geometry"), "properties": cls._expanded_properties(feature)},
                sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str,
            )
            unique_polygons.setdefault(key, feature)
        polygons = list(unique_polygons.values())
        if not polygons:
            raise IncompleteSpatialEvidenceError(
                f"No retrieved polygon matched the requested area {area_name!r}.",
                [f"a retrieved polygon whose attributes identify {area_name}"],
            )

        polygon_geometries = [shape(feature["geometry"]) for feature in polygons]
        match_samples = []
        matched = 0
        for feature in points:
            geometry = feature.get("geometry") or {}
            coordinates = geometry.get("coordinates")
            if not isinstance(coordinates, (list, tuple)) or len(coordinates) < 2:
                raise ValueError(f"Malformed Point geometry in {point_source}.")
            point = Point(float(coordinates[0]), float(coordinates[1]))
            if any(polygon.covers(point) for polygon in polygon_geometries):
                matched += 1
                if len(match_samples) < 10:
                    match_samples.append({
                        "properties": cls._expanded_properties(feature),
                        "coordinates": [float(coordinates[0]), float(coordinates[1])],
                    })
        trace.append(
            f"Counted {matched} of {len(points)} Point features covered by {len(polygons)} polygon feature(s) "
            f"matching area {area_name!r}; point_source={point_source}"
        )
        return {
            "operation": "point_set_in_polygon_count",
            "predicate": "covers",
            "area_name": area_name,
            "count": matched,
            "total_points": len(points),
            "point_source": point_source,
            "polygon_sources": sorted({str(feature.get("__source_file", "")) for feature in polygons}),
            "polygon_matches": [cls._expanded_properties(feature) for feature in polygons[:10]],
            "matched_feature_samples": match_samples,
            "complete": True,
        }

    def _execute_intent(self, features: list[dict], query: str,
                        trace: list[str], context: dict | None = None,
                        operation_query: str | None = None) -> Any:
        """根据查询意图执行操作"""
        query_lower = (operation_query or query).casefold()

        if any(marker in query_lower for marker in (
            "geometry extent", "geometry bounds", "bounding box", "geometry type",
            "bounding coordinates", "spatial extent", "几何范围", "几何类型", "边界范围",
        )):
            entity_query = operation_query or query
            # Entity names are extracted by removing generic operation and
            # source words. A preposition-based regex can accidentally bind
            # "in Singapore's Master Plan" instead of the requested feature.
            entity_terms = self._query_entity_terms(entity_query)
            matches = []
            for feature in features:
                properties = self._expanded_properties(feature)
                property_values = [
                    value for value in properties.values()
                    if isinstance(value, (str, int, float))
                    and not (isinstance(value, str) and "<" in value and ">" in value)
                ]
                matched = bool(entity_terms) and any(
                    entity_terms.issubset(self._query_entity_terms(str(value)))
                    for value in property_values
                )
                if matched:
                    matches.append({"properties": properties, "geometry": feature.get("geometry")})
            from shapely.geometry import shape
            summaries = []
            for item in matches:
                geometry = item.get("geometry")
                if not isinstance(geometry, dict):
                    continue
                spatial = shape(geometry)
                summaries.append({
                    "properties": item.get("properties", {}),
                    "geometry_type": spatial.geom_type,
                    "bounds": [float(value) for value in spatial.bounds],
                })
            if not summaries:
                trace.append("No retrieved feature matched the requested geometry summary entity")
                return {"operation": "geometry_summary", "feature_summaries": [], "no_match": True}
            trace.append(f"Extracted geometry type and bounds for {len(summaries)} matched feature(s)")
            return {"operation": "geometry_summary", "feature_summaries": summaries}

        if any(marker in query_lower for marker in (
            "point-in-polygon", "point in polygon", "containment test", "within polygon",
            "polygon contains", "inside the polygon", "落在哪个面", "点落面", "点在面内",
        )):
            return self._point_in_polygon(features, operation_query or query, context, trace)

        if any(marker in query_lower for marker in (
            "retrieve", "look up", "lookup", "find the", "locate the", "station record",
            "feature record", "confirm", "verify", "identify", "coordinates", "address",
            "what is", "查找", "查询要素", "记录", "坐标", "地址",
        )):
            if self._requests_geometry_layer(operation_query or query):
                matches = [{
                    "properties": self._expanded_properties(feature),
                    "geometry": feature.get("geometry"),
                } for feature in features]
                trace.append(f"按图层检索返回 {len(matches)} 个 GeoJSON 要素")
                return {"feature_matches": matches, "match_count": len(matches), "layer_retrieval": True}
            entity_query = (context or {}).get("original_request") or operation_query or query
            matches = self._feature_lookup(features, operation_query or query, entity_query=entity_query)
            if matches:
                trace.append(f"按查询中的实体名称精确匹配到 {len(matches)} 个 GeoJSON 要素")
                return {"feature_matches": matches, "match_count": len(matches)}
            trace.append("检索到的 GeoJSON 指针中没有与当前分支实体匹配的要素")
            return {"feature_matches": [], "match_count": 0, "no_match": True}

        if any(marker in query_lower for marker in (
            "field", "schema", "attribute", "property", "columns", "字段", "属性",
        )):
            return self._property_analysis(features, trace)

        # 空间范围查询
        if any(kw in query_lower for kw in ["附近", "周边", "距离", "缓冲", "buffer"]):
            return self._spatial_query(features, query, trace)

        # 类型统计
        if any(kw in query_lower for kw in ["geometry type counts", "几何类型统计"]):
            return self._type_stats(features, trace)

        # 属性分析
        if any(kw in query_lower for kw in ["属性", "类型", "category", "分类"]):
            return self._property_analysis(features, trace)

        raise ValueError("GeoTool could not identify a configured spatial operation in the request.")

    @staticmethod
    def _expanded_properties(feature: dict) -> dict:
        properties = dict(feature.get("properties") or {})
        description = properties.get("Description")
        if isinstance(description, str):
            rows = re.findall(r"<tr\b[^>]*>(.*?)</tr\s*>", description,
                              flags=re.IGNORECASE | re.DOTALL)
            for row in rows:
                cells = re.fullmatch(
                    r"\s*<th\b(?![^>]*\bcolspan\b)[^>]*>(.*?)</th\s*>\s*"
                    r"<td\b[^>]*>(.*?)</td\s*>\s*",
                    row,
                    flags=re.IGNORECASE | re.DOTALL,
                )
                if cells is None:
                    continue
                key, value = cells.groups()
                clean_key = html.unescape(re.sub(r"<[^>]*>", "", key)).strip()
                clean_value = html.unescape(re.sub(r"<[^>]*>", "", value)).strip()
                # KML exports often include a heading row as a <th colspan>
                # immediately before the actual key/value rows. Do not fold
                # that heading into the first attribute key.
                clean_key = re.sub(r"^attributes\s+", "", clean_key, flags=re.IGNORECASE)
                if clean_key:
                    properties.setdefault(clean_key, clean_value)
        return properties

    @staticmethod
    def _normalized_text(value: Any) -> str:
        return re.sub(r"[^a-z0-9]+", " ", str(value).casefold()).strip()

    @classmethod
    def _feature_lookup(cls, features: list[dict], query: str, entity_query: str | None = None) -> list[dict]:
        entity_query = entity_query or query
        entity_terms = cls._query_entity_terms(entity_query)
        if not entity_terms:
            raise ValueError("GeoTool feature lookup has no identifiable entity terms in the branch query.")
        matches = []
        for feature in features:
            properties = cls._expanded_properties(feature)
            exact_mentions = []
            for value in properties.values():
                if not isinstance(value, (str, int, float)):
                    continue
                value_terms = cls._query_entity_terms(str(value))
                if entity_terms and entity_terms.issubset(value_terms):
                    exact_mentions.append(str(value).strip())
            if exact_mentions:
                matches.append({
                    "properties": properties,
                    "geometry": feature.get("geometry"),
                })
        return matches

    @classmethod
    def _point_in_polygon(cls, features: list[dict], query: str,
                          context: dict | None, trace: list[str]) -> dict:
        from shapely.geometry import Point, shape

        points: dict[tuple[float, float], dict] = {}
        entity_query = (context or {}).get("original_request") or query
        entity_terms = cls._query_entity_terms(entity_query)

        def add_point(lon: float, lat: float, properties: dict, source: str) -> None:
            coordinate = (lon, lat)
            candidate = {
                "properties": cls._expanded_properties({"properties": properties}),
                "source": source,
                "identity_score": cls._feature_identity_score(properties),
            }
            previous = points.get(coordinate)
            if previous is None or candidate["identity_score"] > previous["identity_score"]:
                points[coordinate] = candidate

        def collect_parent_points(value: Any):
            if isinstance(value, dict):
                geometry = value.get("geometry")
                if isinstance(geometry, dict) and geometry.get("type") == "Point":
                    coords = geometry.get("coordinates")
                    if isinstance(coords, (list, tuple)) and len(coords) >= 2:
                        lon, lat = float(coords[0]), float(coords[1])
                        add_point(lon, lat, value.get("properties") or {}, "parent_result")
                lon = value.get("longitude", value.get("lng", value.get("lon")))
                lat = value.get("latitude", value.get("lat"))
                if isinstance(lon, (int, float)) and isinstance(lat, (int, float)):
                    add_point(float(lon), float(lat), value.get("properties") or {}, "parent_result")
                for child in value.values():
                    collect_parent_points(child)
            elif isinstance(value, list):
                for child in value:
                    collect_parent_points(child)

        if context is not None:
            collect_parent_points(context)

        polygons = []
        parent_polygons = []
        def collect_parent_polygons(value: Any):
            if isinstance(value, dict):
                geometry = value.get("geometry")
                if isinstance(geometry, dict) and geometry.get("type") in {"Polygon", "MultiPolygon"}:
                    parent_polygons.append({
                        "type": "Feature",
                        "properties": cls._expanded_properties(value),
                        "geometry": geometry,
                        "__source_file": value.get("source_file", ""),
                    })
                for child in value.values():
                    collect_parent_polygons(child)
            elif isinstance(value, list):
                for child in value:
                    collect_parent_polygons(child)
        if context is not None:
            # Only the direct parent's retrieved target layer belongs in this
            # stage. Earlier ancestors may contain unrelated point or station
            # footprint polygons and must not be mixed into the relation test.
            collect_parent_polygons(context.get("parent_result", {}))

        for feature in features:
            geometry = feature.get("geometry") or {}
            geometry_type = geometry.get("type")
            if geometry_type == "Point":
                properties = cls._expanded_properties(feature)
                mentioned = any(
                    bool(
                        entity_terms
                        and entity_terms.issubset(cls._query_entity_terms(str(value)))
                    )
                    for value in properties.values()
                    if isinstance(value, (str, int, float))
                )
                if mentioned:
                    coords = geometry.get("coordinates")
                    if not isinstance(coords, (list, tuple)) or len(coords) < 2:
                        raise ValueError("GeoTool encountered a malformed Point geometry.")
                    lon, lat = float(coords[0]), float(coords[1])
                    add_point(lon, lat, properties, "retrieved_feature")
            elif geometry_type in {"Polygon", "MultiPolygon"}:
                polygons.append(feature)

        if parent_polygons:
            polygons = parent_polygons
        unique_polygons = {}
        for feature in polygons:
            key = json.dumps(
                {"geometry": feature.get("geometry"), "properties": feature.get("properties", {})},
                sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str,
            )
            unique_polygons.setdefault(key, feature)
        polygons = list(unique_polygons.values())

        if len(points) > 1:
            best_score = max(item["identity_score"] for item in points.values())
            best_points = {coordinate: item for coordinate, item in points.items()
                           if item["identity_score"] == best_score}
            if best_score > 0 and len(best_points) == 1:
                points = best_points
                trace.append(
                    "Resolved competing point representations using the unique feature with the strongest stable identity fields"
                )
        if len(points) != 1:
            raise IncompleteSpatialEvidenceError(
                "Point-in-polygon requires exactly one unambiguous point from the retrieved feature or parent result; "
                f"found {len(points)} distinct coordinates.",
                ["exactly one unambiguous point feature matching the branch entity"],
            )
        if not polygons:
            raise IncompleteSpatialEvidenceError(
                "Point-in-polygon requires at least one Polygon or MultiPolygon feature.",
                ["a retrieved Polygon or MultiPolygon boundary feature"],
            )

        (longitude, latitude), point_record = next(iter(points.items()))
        point = Point(longitude, latitude)
        matches = []
        for feature in polygons:
            geometry = shape(feature["geometry"])
            if geometry.covers(point):
                matches.append({
                    "properties": cls._expanded_properties(feature),
                    "geometry_type": feature["geometry"].get("type"),
                    "source_file": feature.get("__source_file", ""),
                })
        trace.append(
            f"对 {len(polygons)} 个面要素执行 contains/covers；候选点为 ({longitude}, {latitude})；命中 {len(matches)} 个面"
        )
        return {
            "operation": "point_in_polygon",
            "point": {"longitude": longitude, "latitude": latitude,
                      "properties": point_record.get("properties", {})},
            "matches": matches,
            "match_count": len(matches),
        }

    @staticmethod
    def _feature_identity_score(properties: dict) -> int:
        """Prefer a source feature with stable identifiers over a map-label point."""
        score = 0
        for key, value in properties.items():
            normalized_key = re.sub(r"[^a-z0-9]+", "_", str(key).casefold()).strip("_")
            normalized_value = str(value).strip().casefold()
            if not normalized_value or normalized_value in {"-1", "none", "null", "unknown"}:
                continue
            if normalized_key in {"station_id", "stop_id", "feature_id", "object_id", "asset_id"}:
                score += 3
            elif normalized_key.endswith(("_id", "_code", "_identifier")):
                score += 2
            elif normalized_key in {"station_name", "stn_nam_de", "stop_name", "name_en"}:
                score += 1
        return score

    @staticmethod
    def _query_entity_terms(value: str) -> set[str]:
        generic_terms = {
            "a", "an", "the", "is", "in", "of", "for", "to", "and", "or", "at", "on", "s",
            "what", "which", "where", "does", "do", "are", "find", "locate", "identify", "determine",
            "confirm", "verify", "retrieve", "look", "up", "planning", "area", "zone", "district",
            "region", "contains", "containing", "within", "station", "stations", "bus", "stop",
            "point", "polygon", "feature", "singapore", "location", "details", "address", "coordinates",
            "latitude", "longitude", "reference", "data", "dataset", "datasets", "transit", "listed", "under",
            "mrt", "lrt", "check", "checking", "against", "boundary", "boundaries",
            "geometry", "geospatial", "calculation", "calculations", "it", "by", "retrieving",
            "extract", "extracted", "extent", "bounds", "bounding", "box", "type",
            "coordinate", "coordinates", "latitude", "longitude", "min", "max", "minimum", "maximum",
            "geographic", "geographical", "its", "each", "all", "set", "collection",
            "report", "master", "plan", "geojson", "source", "sources", "file", "files",
            "candidate", "candidates", "alternate", "search", "2019",
            "evidence", "citation", "citations", "summary", "summaries",
        }
        return set(re.findall(r"[a-z0-9]+", GeoTool._normalized_text(value))) - generic_terms

    @staticmethod
    def _requests_geometry_layer(query: str) -> bool:
        normalized = GeoTool._normalized_text(query)
        markers = any(marker in normalized for marker in (
            "boundary polygons", "planning area boundaries", "boundary layer",
            "reference geometry layer", "all geojson features", "all polygon features",
            "point dataset", "location dataset", "feature dataset",
            "point locations", "location layer", "feature layer",
        ))
        # A branch may ask for the complete set of spatial objects (for
        # example, "retrieve the kindergarten location dataset with point
        # coordinates for each kindergarten"). Return the retrieved layer
        # intact so a parent spatial operation can combine it with another
        # retrieved geometry source. Do not turn ordinary entity lookups into
        # whole-layer reads.
        collection_request = bool(re.search(
            r"\b(?:dataset|data\s+set|layer)\b.*\b(?:point|location|feature|kindergarten|school)s?\b|"
            r"\b(?:point|location|feature|kindergarten|school)s?\b.*\b(?:dataset|data\s+set|layer)\b|"
            r"\b(?:for\s+each|all)(?:\s+\d+)?\s+(?:point|location|feature|kindergarten|school)s?\b|"
            r"\b(?:set|collection|list)\s+of\s+(?:point|location|feature|kindergarten|school)s?\b|"
            r"\b(?:retrieve|read|list|show|load|inspect|extract)\b.{0,80}\b"
            r"(?:set|collection)\s+of\s+(?:point|location|feature|kindergarten|school)s?\b",
            normalized,
        ))
        words = set(normalized.split())
        geometry_layer = bool(words & {"boundary", "boundaries"}) and bool(
            words & {"polygon", "polygons", "multipolygon", "geojson"}
        )
        return markers or geometry_layer or collection_request

    @staticmethod
    def _contains_geometry(value: Any, geometry_types: set[str]) -> bool:
        if isinstance(value, dict):
            geometry = value.get("geometry")
            if isinstance(geometry, dict) and geometry.get("type") in geometry_types:
                return True
            return any(GeoTool._contains_geometry(child, geometry_types) for child in value.values())
        if isinstance(value, list):
            return any(GeoTool._contains_geometry(child, geometry_types) for child in value)
        return False

    @staticmethod
    def _select_geometry_layer_pointers(query: str, pointers: list[dict], trace: list[str]) -> list[dict]:
        generic = {
            "a", "an", "the", "and", "or", "of", "for", "from", "to", "with", "their",
            "retrieve", "get", "find", "show", "singapore", "master", "plan", "geojson",
            "features", "feature", "geometry", "geometries", "properties", "name", "description",
            "no", "sea", "all", "complete", "full", "layer", "as", "by", "using",
        }
        query_terms = set(GeoTool._normalized_text(query).split()) - generic
        if not query_terms:
            return pointers
        scored = []
        for pointer in pointers:
            metadata = " ".join(
                str(value) for key, value in pointer.items()
                if key in {"path", "file", "layer", "description", "name", "type"}
            )
            metadata = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", metadata)
            metadata = re.sub(r"(?<=[A-Za-z])(?=[0-9])|(?<=[0-9])(?=[A-Za-z])", " ", metadata)
            source_terms = set(GeoTool._normalized_text(metadata).split())
            scored.append((len(query_terms & source_terms), pointer))
        best_score = max((score for score, _ in scored), default=0)
        if best_score <= 0:
            return pointers
        selected = [pointer for score, pointer in scored if score == best_score]
        trace.append(
            f"Selected {len(selected)} of {len(pointers)} geometry pointers matching the requested layer concept"
        )
        return selected

    @staticmethod
    def _spatial_query(features: list[dict], query: str,
                       trace: list[str]) -> dict:
        """空间查询"""
        # 计算所有要素的 bbox
        all_x, all_y = [], []
        for f in features:
            coords = GeoTool._extract_coords(f)
            for x, y in coords:
                all_x.append(x)
                all_y.append(y)

        if not all_x:
            raise ValueError("GeoTool found no coordinates for the requested spatial operation.")

        bbox = {
            "min_x": min(all_x), "max_x": max(all_x),
            "min_y": min(all_y), "max_y": max(all_y),
        }
        trace.append(f"空间范围: {bbox}")
        return {"bbox": bbox, "feature_count": len(features)}

    @staticmethod
    def _type_stats(features: list[dict], trace: list[str]) -> dict:
        """几何类型统计"""
        type_count = {}
        for f in features:
            geom_type = (f.get("geometry") or {}).get("type", "Unknown")
            type_count[geom_type] = type_count.get(geom_type, 0) + 1
        trace.append(f"类型统计: {type_count}")
        return {"type_stats": type_count, "total": len(features)}

    @staticmethod
    def _property_analysis(features: list[dict], trace: list[str]) -> dict:
        """属性分析"""
        prop_keys = set()
        prop_values = {}
        prop_counts = {}
        for f in features:
            props = GeoTool._expanded_properties(f)
            for k, v in props.items():
                prop_keys.add(k)
                prop_counts[k] = prop_counts.get(k, 0) + 1
                if k not in prop_values:
                    prop_values[k] = set()
                prop_values[k].add(str(v))

        # 只保留不重复值较少的属性
        summary = {k: list(v)[:20] for k, v in prop_values.items() if len(v) <= 50}
        trace.append(f"属性字段: {len(prop_keys)} 个")
        return {"property_fields": sorted(prop_keys), "field_feature_counts": prop_counts,
                "feature_count": len(features), "value_samples": summary}

    @staticmethod
    def _basic_spatial_stats(features: list[dict], trace: list[str]) -> dict:
        """基本空间统计"""
        type_count = {}
        for f in features:
            geom_type = (f.get("geometry") or {}).get("type", "Unknown")
            type_count[geom_type] = type_count.get(geom_type, 0) + 1
        return {"total_features": len(features), "geometry_types": type_count}

    @staticmethod
    def _count_geometry_types(features: list[dict]) -> dict:
        """统计几何类型"""
        type_count = {}
        for f in features:
            geom_type = (f.get("geometry") or {}).get("type", "Unknown")
            type_count[geom_type] = type_count.get(geom_type, 0) + 1
        return type_count

    @staticmethod
    def _extract_coords(feature: dict) -> list[tuple[float, float]]:
        """提取坐标"""
        coords = []
        geom = feature.get("geometry") or {}
        gt = geom.get("type", "")
        c = geom.get("coordinates", [])

        if gt == "Point":
            coords.append((c[0], c[1]))
        elif gt == "LineString":
            coords.extend(c)
        elif gt == "Polygon":
            for ring in c:
                coords.extend(ring)
        elif gt == "MultiPoint":
            coords.extend(c)
        elif gt == "MultiLineString":
            for line in c:
                coords.extend(line)
        elif gt == "MultiPolygon":
            for poly in c:
                for ring in poly:
                    coords.extend(ring)
        return coords

    @staticmethod
    def _summarize_results(results: list[dict], query: str) -> str:
        """汇总结果"""
        summaries = []
        for r in results:
            file_result = r.get("result", {})
            if r.get('file_level_overview'):
                overview = dict(file_result['file_overview'])
                sample = overview.get('sample')
                if sample:
                    obj = sample['object']
                    geometry = obj.get('geometry')
                    if geometry and len(json.dumps(geometry)) > 2048:
                        from ..geo_json_retrieval.schema_catalog import geometry_bbox
                        geometry = {'type': geometry.get('type'), 'bbox': geometry_bbox(geometry),
                                    'json_pointer': sample['json_pointer']+'/geometry'}
                    overview['sample'] = {'json_pointer': sample['json_pointer'],
                                          'properties': obj.get('properties'), 'geometry': geometry}
                summaries.append(f"{r['file']}: verified file-level metadata; complete={file_result['complete']}; "
                                 + json.dumps(overview, ensure_ascii=False))
                continue
            if r.get('structure_search'):
                from ..geo_json_retrieval.schema_catalog import geometry_bbox
                def geometry_summary(e):
                    geometry = e['geometry']
                    if len(json.dumps(geometry, ensure_ascii=False)) <= 2048:
                        return geometry
                    return {'type': geometry.get('type'), 'bbox': geometry_bbox(geometry),
                            'json_pointer': e['json_pointer'] + '/geometry',
                            'full_geometry_in_tool_data': True}
                from ..geo_json_retrieval.schema_catalog import lookup
                items = [{"json_pointer": e['json_pointer'], "properties": e['properties'],
                          'bound_values':{b['path']:lookup(e['object'],b['path']) for b in e['bindings']},
                          "geometry": geometry_summary(e), 'geometry_verification': e['geometry_verification'],
                          "source_sha256": e['source_sha256'], "verified": e['verified']}
                         for e in file_result['evidence']]
                summaries.append(f"{r['file']}: {len(items)} verified Feature matches; "
                                 f"complete={file_result['complete']}; stop_reason={file_result['stop_reason']}; "
                                 + json.dumps(items, ensure_ascii=False))
                continue
            if isinstance(file_result, dict):
                if file_result.get("operation") == "point_in_polygon":
                    point = file_result.get("point", {})
                    matches = file_result.get("matches", [])
                    area_values = []
                    for match in matches:
                        properties = match.get("properties", {})
                        value = next((properties[key] for key in (
                            "PLN_AREA_N", "planning_area", "planning_area_name", "Name", "name"
                        ) if properties.get(key) not in (None, "")), None)
                        area_values.append(str(value) if value is not None else json.dumps(
                            properties, ensure_ascii=False, sort_keys=True
                        ))
                    summaries.append(
                        f"Point ({point.get('longitude')}, {point.get('latitude')}) is covered by "
                        f"{len(matches)} polygon(s): {', '.join(area_values) if area_values else 'no polygon matched'}"
                    )
                elif file_result.get("operation") == "geometry_summary":
                    summaries.append(
                        "Geometry summaries: " + json.dumps(
                            file_result.get("feature_summaries", []), ensure_ascii=False
                        )
                    )
                elif file_result.get("operation") == "point_set_in_polygon_count":
                    summaries.append(
                        f"Counted {file_result.get('count')} of {file_result.get('total_points')} point features "
                        f"within {file_result.get('area_name')} using covers; "
                        f"point source={Path(file_result.get('point_source', '')).name}"
                    )
                elif file_result.get("layer_retrieval") and "feature_matches" in file_result:
                    matches = file_result["feature_matches"]
                    properties = [item.get("properties", {}) for item in matches if isinstance(item, dict)]
                    fields = sorted({key for item in properties for key in item})
                    samples = properties[:3]
                    summaries.append(
                        f"Retrieved complete GeoJSON layer from {r.get('file', 'source')}: "
                        f"{len(matches)} features; property fields={fields}; "
                        f"sample properties (n={len(samples)})={json.dumps(samples, ensure_ascii=False)}. "
                        "All retrieved features and geometries remain in structured tool evidence."
                    )
                elif "feature_matches" in file_result:
                    matches = file_result["feature_matches"]
                    summaries.append(
                        f"Matched {len(matches)} GeoJSON feature(s): "
                        + json.dumps([item.get("properties", {}) for item in matches], ensure_ascii=False)
                    )
                elif "property_fields" in file_result:
                    count = file_result.get("feature_count", 0)
                    required = file_result.get("field_feature_counts", {})
                    fields = ", ".join(
                        f"{key} present in {required.get(key, 0)}/{count} features"
                        for key in sorted(file_result["property_fields"])
                    )
                    summaries.append(f"GeoJSON properties across {count} features: {fields}")
                elif "bbox" in file_result and file_result["bbox"]:
                    bbox = file_result["bbox"]
                    summaries.append(f"{r['file']}: 范围 ({bbox['min_x']:.2f},{bbox['min_y']:.2f})-({bbox['max_x']:.2f},{bbox['max_y']:.2f})")
                elif "type_stats" in file_result:
                    stats = file_result["type_stats"]
                    summaries.append(f"{r['file']}: {stats}")
                elif "bounds" in file_result:
                    summaries.append(
                        f"{r['file']}: raster {file_result.get('width', '?')}x"
                        f"{file_result.get('height', '?')}, {file_result.get('band_count', '?')} bands, "
                        f"CRS={file_result.get('crs')}, bounds={file_result['bounds']}"
                    )
                else:
                    summaries.append(f"{r['file']}: {file_result.get('total_features', '?')} 个要素")
        return "; ".join(summaries) if summaries else "执行完成"

