from api_support import run_endpoint
from api_support import Request, rank, rows, service
app = service("BM25")

@run_endpoint(app, "BM25")
def run(request: Request):
    records, ref = rows(request)
    return {"source_ref": ref, "candidates": rank("BM25", request.question, records,
                request.text_field, request.top_k, request.seed)}
