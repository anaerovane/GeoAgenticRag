"""GIS Data Agent for vector layers and raster datasets.

Supported readers are optional dependencies (GeoPandas and Rasterio). Original
files remain the source of truth; Description Tree nodes store metadata and
Pointers only, never copies of the underlying geometries or raster pixels.
"""
from __future__ import annotations

import logging
import zipfile
from pathlib import Path
from typing import Optional

from .base import DataAgent, DataAgentResult
from ..storage.database import DescriptionNode

logger = logging.getLogger(__name__)


class GISAgent(DataAgent):
    """Parse common OGR vector formats and GeoTIFF into one described source node."""

    MAX_LAYERS = 64

    def parse(self, file_path: Path) -> dict:
        suffix = file_path.suffix.lower()
        if suffix in {".tif", ".tiff", ".vrt"}:
            return self._parse_raster(file_path)
        return self._parse_vector(file_path)

    def _parse_vector(self, file_path: Path) -> dict:
        try:
            import geopandas as gpd
        except ImportError as exc:
            raise RuntimeError(
                "GIS vector ingestion requires GeoPandas (install geopandas and its GDAL/Fiona or Pyogrio backend)."
            ) from exc

        archive_members: list[Optional[str]] = [None]
        if file_path.suffix.lower() == ".zip":
            with zipfile.ZipFile(file_path) as archive:
                archive_members = [
                    name for name in archive.namelist()
                    if Path(name).suffix.lower() in {".shp", ".gpkg", ".gml", ".kml", ".gpx"}
                    and not Path(name).name.startswith("._")
                ]
            if not archive_members:
                raise ValueError(f"No supported GIS vector layer found in archive: {file_path}")
            if len(archive_members) > self.MAX_LAYERS:
                raise ValueError(
                    f"Archive contains {len(archive_members)} vector layers, exceeding configured limit "
                    f"{self.MAX_LAYERS}: {file_path}"
                )

        layer_names: list[Optional[str]] = [None]
        if file_path.suffix.lower() == ".gpkg":
            listed = gpd.list_layers(file_path)
            layer_names = [str(value) for value in listed["name"].tolist()]
            if not layer_names:
                raise ValueError(f"GeoPackage contains no readable layers: {file_path}")
            if len(layer_names) > self.MAX_LAYERS:
                raise ValueError(
                    f"GeoPackage contains {len(layer_names)} layers, exceeding configured limit "
                    f"{self.MAX_LAYERS}: {file_path}"
                )

        layers = []
        sources = [(member, None) for member in archive_members] if archive_members != [None] else [(None, name) for name in layer_names]
        for archive_member, layer_name in sources:
            source = f"zip://{file_path}!{archive_member}" if archive_member else file_path
            frame = gpd.read_file(source, layer=layer_name) if layer_name else gpd.read_file(source)
            geometry = frame.geometry
            valid_geometry = geometry[geometry.notna()]
            geom_types = valid_geometry.geom_type.value_counts().to_dict()
            bounds = valid_geometry.total_bounds.tolist() if len(valid_geometry) else []
            columns = [str(column) for column in frame.columns if str(column) != str(frame.geometry.name)]
            fields = {}
            for column in columns:
                values = frame[column].dropna().astype(str).drop_duplicates().head(12).tolist()
                fields[column] = {
                    "dtype": str(frame[column].dtype),
                    "unique_values_sample": values,
                    "null_count": int(frame[column].isna().sum()),
                }
            source_name = (layer_name or Path(archive_member).stem) if archive_member else (layer_name or file_path.stem)
            layers.append({
                "name": source_name,
                "archive_member": archive_member,
                "feature_count": int(len(frame)),
                "crs": str(frame.crs) if frame.crs else None,
                "geometry_types": {str(k): int(v) for k, v in geom_types.items()},
                "bounds": [float(value) for value in bounds],
                "fields": fields,
            })

        return {
            "source_type": "gis_vector",
            "source_path": str(file_path),
            "schema": {"driver_format": file_path.suffix.lower().lstrip(".")},
            "sample_data": [],
            "statistics": {
                "layer_count": len(layers),
                "empty_layer_count": sum(layer["feature_count"] == 0 for layer in layers),
                "feature_count": sum(layer["feature_count"] for layer in layers),
                "layers": layers,
            },
        }

    def _parse_raster(self, file_path: Path) -> dict:
        try:
            import rasterio
        except ImportError as exc:
            raise RuntimeError("GIS raster ingestion requires Rasterio (pip install rasterio).") from exc

        with rasterio.open(file_path) as dataset:
            if dataset.count > self.MAX_LAYERS:
                raise ValueError(
                    f"Raster contains {dataset.count} bands, exceeding configured limit "
                    f"{self.MAX_LAYERS}: {file_path}"
                )
            bands = []
            for index in range(1, dataset.count + 1):
                band = dataset.tags(index)
                stats = dataset.statistics(index, approx=True).__dict__
                bands.append({
                    "index": index,
                    "dtype": dataset.dtypes[index - 1],
                    "description": dataset.descriptions[index - 1] or "",
                    "tags": band,
                    "statistics": {key: value for key, value in stats.items()
                                   if isinstance(value, (int, float, str))},
                })
            return {
                "source_type": "gis_raster",
                "source_path": str(file_path),
                "schema": {"driver": dataset.driver, "crs": str(dataset.crs) if dataset.crs else None},
                "sample_data": [],
                "statistics": {
                    "width": int(dataset.width), "height": int(dataset.height),
                    "band_count": int(dataset.count), "crs": str(dataset.crs) if dataset.crs else None,
                    "bounds": [float(value) for value in dataset.bounds],
                    "resolution": [float(value) for value in dataset.res],
                    "bands": bands,
                },
            }

    def build_tree(self, data_info: dict,
                   parent_node_id: Optional[str] = None) -> DataAgentResult:
        path = data_info.get("source_path", "")
        stats = data_info.get("statistics", {})
        raster = data_info.get("source_type") == "gis_raster"
        title = "Raster GIS" if raster else "Vector GIS"
        description = (
            f"{title} dataset {Path(path).name}: "
            f"{stats.get('band_count', 0)} bands, {stats.get('width', 0)}x{stats.get('height', 0)} pixels"
            if raster else
            f"{title} dataset {Path(path).name}: {stats.get('layer_count', 0)} layers, "
            f"{stats.get('feature_count', 0)} features"
        )
        generated = self.description_generator.generate(data_info)
        description = generated["description"]

        root_id = self._generate_node_id()
        root_pointer = {
            "type": data_info.get("source_type"), "path": path,
            "crs": stats.get("crs"), "bounds": stats.get("bounds"),
            "layer_count": stats.get("layer_count"), "feature_count": stats.get("feature_count"),
            "band_count": stats.get("band_count"),
        }
        if raster:
            root_pointer["type"] = "gis_raster"
        else:
            root_pointer = []
            for layer in stats.get("layers", []):
                root_pointer.append({
                    "type": "gis_layer", "path": path, "layer": layer["name"],
                    "archive_member": layer.get("archive_member"), "crs": layer["crs"],
                    "bounds": layer["bounds"], "geometry_types": layer["geometry_types"],
                    "fields": list(layer["fields"]),
                })
        root = DescriptionNode(
            node_id=root_id, description=description, parent_id=parent_node_id,
            pointers=[root_pointer] if raster else root_pointer,
            representation_refs={"text": root_id, "geo": root_id},
            modality="geo", source_file=path,
            metadata={"source_type": data_info.get("source_type"), **stats},
        )
        return DataAgentResult(root, [], source_file=path, modality="geo")

    def _get_modality(self) -> str:
        return "geo"

