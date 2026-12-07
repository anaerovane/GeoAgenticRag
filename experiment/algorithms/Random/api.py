from api_support import run_endpoint
from api_support import Request, rank, rows, service
app = service("Random")

@run_endpoint(app, "Random")
def run(request: Request):
    records, ref = rows(request)
    return {"source_ref": ref, "candidates": rank("Random", request.question, records,
                request.text_field, request.top_k, request.seed)}
