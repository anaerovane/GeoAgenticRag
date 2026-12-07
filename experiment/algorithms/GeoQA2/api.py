from api_support import run_endpoint
from dataset_resources import require_resource
import base64, json, os, subprocess
from pathlib import Path
from typing import Literal
from tempfile import TemporaryDirectory
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from api_support import post, setting

app = FastAPI(title="GeoQA2 algorithm API")


@app.get("/health")
def health():
    settings = {"relations": ("GEOQA2_CLASSPATH",),
                "sparql": ("GEOQA2_QANARY_URL", "GEOQA2_ANNOTATION_QUERY_URL"),
                "answer": ("GEOQA2_QANARY_URL", "GEOQA2_ANNOTATION_QUERY_URL", "ALGORITHM_DATA_URL")}
    missing = {mode: [key for key in keys if not os.getenv(key)]
               for mode, keys in settings.items()}
    return {"algorithm": "GeoQA2", "missing_configuration": missing["relations"],
            "modes": {mode: {"configured": not keys, "missing_configuration": keys}
                      for mode, keys in missing.items()}}


class RelationRequest(BaseModel):
    dataset: str = "geoquestions1089"
    question: str = Field(min_length=1)
    mode: Literal["relations", "sparql", "answer"] = "relations"

@run_endpoint(app, "GeoQA2")
def run(request: RelationRequest):
    if request.mode in {"sparql", "answer"}:
        from GeoQA2.qanary_client import generate_sparql

        if request.dataset != "geoquestions1089":
            raise HTTPException(422, "GeoQA2 SPARQL generation requires GeoQuestions1089.")
        data_url = setting("ALGORITHM_DATA_URL") if request.mode == "answer" else None
        if data_url:
            require_resource(request.dataset, "yago2geo_facts")
        generated = generate_sparql(request.question)
        if request.mode == "sparql":
            return {**generated, "source_ref": {"dataset": request.dataset, "capability": "geoqa2_sparql"}}
        reply = post(data_url, "/run",
                     {"dataset": request.dataset, "question": request.question,
                      "other": {"capability": "yago2geo_facts", "operation": "answer_query",
                                "parameters": {"sparql": generated["sparql"]}}}, contract_errors=True)
        result = reply.get("result") or {}
        ref = result.get("source_ref") or {}
        if (reply.get("status") != "ok" or ref.get("dataset") != request.dataset
                or ref.get("capability") != "yago2geo_facts" or not isinstance(result.get("answer"), dict)):
            raise HTTPException(502, "The data service did not return a YAGO2geo query answer.")
        return {**generated, "answer": result["answer"], "source_ref": ref}
    reference = require_resource(request.dataset, "geoqa2_relations")
    classpath = setting("GEOQA2_CLASSPATH")
    with TemporaryDirectory() as directory:
        src, out = Path(directory) / "input.tsv", Path(directory) / "output.jsonl"
        src.write_text("q\t" + base64.b64encode(request.question.encode()).decode() + "\n")
        try:
            subprocess.run(["java", "-cp", classpath, "local.geoqa2.GeoQA2RelationCli",
                            str(src), str(out)], check=True, capture_output=True, timeout=90)
            result = json.loads(out.read_text())
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            raise HTTPException(503, "Check Java and the compiled GeoQA2 classpath.") from exc
    if result.get("error"):
        raise HTTPException(502, "GeoQA2 relation detection failed.")
    return {**result, "source_ref": reference}
