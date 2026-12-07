from api_support import run_endpoint
from dataset_resources import require_resource
"""MapQA-OSM spatial retrieval over the configured PostGIS snapshot."""
from fastapi import HTTPException

from api_support import SpatialRequest, code, service, spatial_case

app = service("MapQA-OSM", "ALGORITHM_DATA_URL or ALGORITHM_POSTGIS_DSN")


@run_endpoint(app, "MapQA-OSM")
def run(request: SpatialRequest):
    reference = require_resource(request.dataset, "mapqa_osm")
    from postgis_client import SpatialDataClient

    method = code("MapQA-OSM/mapqa/reproduce_mapqa_full_osm.py")
    db = SpatialDataClient(request.dataset, "mapqa_osm")
    taxonomy = db.categories()
    ranked, details = method["retrieve"](spatial_case(request), taxonomy, request.top_k, db=db)
    return {"source_ref": reference, "candidates": ranked, "details": details}
