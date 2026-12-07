from api_support import run_endpoint
from api_support import Request, candidates, code, rows, service, setting
app = service("GeoAgenticRAG", "ALGORITHM_DATA_URL", "GEOAGENTIC_JEV_URL", "GEOAGENTIC_RERANK_URL")

@run_endpoint(app, "GeoAgenticRAG")
def run(request: Request):
    setting("GEOAGENTIC_JEV_URL")
    setting("GEOAGENTIC_RERANK_URL")
    records, ref = rows(request)
    method = code("GeoAgenticRAG/other/run.py")
    context = request.region or ""
    usage = []
    demand = method["parse_demand"](request.question, context, usage)
    ranked = method["rerank"](request.question, context, demand, candidates(records, request.text_field), usage)
    return {"source_ref": ref, "demand": demand, "model_usage": usage, "candidates": ranked[:request.top_k]}
