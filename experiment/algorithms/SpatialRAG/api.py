from api_support import run_endpoint
from dataset_resources import require_resource
"""SpatialRAG candidate retrieval from structured spatial and semantic intent."""
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from fastapi import HTTPException
from uuid import uuid4

from api_support import SpatialRequest, code, service, spatial_case, setting

app = service("SpatialRAG", "ALGORITHM_DATA_URL or ALGORITHM_POSTGIS_DSN", "SPATIALRAG_EMBEDDING_MODEL")


class RetrievalRequest(SpatialRequest):
    spatial: dict | None = None
    semantic: dict | None = None


@lru_cache(maxsize=1)
def embedding_client(model_path):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_path, local_files_only=True)
    class Encoder:
        def embed_query(self, text):
            return model.encode(text)

        def embed_documents(self, documents):
            return model.encode(documents)
    return Encoder()


@run_endpoint(app, "SpatialRAG")
def run(request: RetrievalRequest):
    reference = require_resource(request.dataset, "mapqa_spatial")
    from postgis_client import SpatialDataClient

    db = SpatialDataClient(request.dataset, "mapqa_spatial")

    method = code("SpatialRAG/mapqa/reproduce_spatialrag_mapqa_longcat_paperflow.py")
    taxonomy = db.categories()
    case = spatial_case(request)
    embedder = embedding_client(setting("SPATIALRAG_EMBEDDING_MODEL"))
    if request.spatial is not None and request.semantic is not None:
        ranked, details = method["retrieve"](case, request.spatial, request.semantic, db, embedder, taxonomy)
        return {"source_ref": reference, "candidates": ranked[:request.top_k], "details": details}
    if request.spatial is not None or request.semantic is not None:
        raise HTTPException(422, "Supply both intent objects or omit both for natural-language mode.")
    setting("LONGCAT_API_KEY")
    case["id"] = uuid4().hex
    with TemporaryDirectory() as directory:
        client = method["LongCat"](Path(directory))
        result = method["answer_case"](case, client, db, embedder, taxonomy)
    result["model_usage"] = {"prompt_tokens": client.prompt_tokens, "completion_tokens": client.completion_tokens}
    result["ranked"] = result["ranked"][:request.top_k]
    return {**result, "source_ref": reference}
