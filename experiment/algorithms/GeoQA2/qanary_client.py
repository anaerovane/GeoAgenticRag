"""Read the selected query from a Qanary question run."""
import json
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from fastapi import HTTPException

from api_support import setting

COMPONENTS = ["TagMeDisambiguate", "ConceptIdentifier", "RelationDetection",
              "PropertyIdentifier", "GeoSparqlGenerator"]
GRAPH_ID = re.compile(r"urn:graph:[0-9a-fA-F-]{36}")


def generate_sparql(question):
    pipeline = setting("GEOQA2_QANARY_URL")
    endpoint = setting("GEOQA2_ANNOTATION_QUERY_URL")
    request = Request(pipeline.rstrip("/") + "/startquestionansweringwithtextquestion",
                      data=json.dumps({"question": question, "componentlist": COMPONENTS}).encode(),
                      headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urlopen(request, timeout=120) as response:
            run = json.load(response)
    except HTTPError as exc:
        raise HTTPException(502, {"stage": "qanary_pipeline", "upstream_status": exc.code,
                                  "message": "Qanary failed to generate a SPARQL annotation."}) from exc
    except (TimeoutError, URLError, ValueError) as exc:
        raise HTTPException(502, {"stage": "qanary_pipeline",
                                  "message": "Qanary did not return a usable response."}) from exc
    if not isinstance(run, dict):
        raise HTTPException(502, "Qanary returned an invalid response.")
    graph = run.get("outGraph", "")
    if not isinstance(graph, str) or not GRAPH_ID.fullmatch(graph):
        raise HTTPException(502, "Qanary did not return an annotation graph.")
    read = (
        "PREFIX qa: <http://www.wdaqua.eu/qa#> "
        "PREFIX oa: <http://www.w3.org/ns/openannotation/core/> "
        f"SELECT ?body WHERE {{ GRAPH <{graph}> {{ "
        "?annotation a qa:AnnotationOfAnswerSPARQL ; oa:hasBody ?body ; "
        "oa:annotatedBy <urn:qanary:geosparqlgenerator> ; oa:annotatedAt ?time . "
        "} } ORDER BY DESC(?time) LIMIT 1"
    )
    request = Request(endpoint, data=urlencode({"query": read}).encode(),
                      headers={"Accept": "application/sparql-results+json",
                               "Content-Type": "application/x-www-form-urlencoded"}, method="POST")
    try:
        with urlopen(request, timeout=30) as response:
            bindings = json.load(response)["results"]["bindings"]
        query = bindings[0]["body"]["value"] if bindings else None
    except (URLError, TimeoutError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(502, "Could not read the Qanary SPARQL annotation.") from exc
    if not isinstance(query, str) or not query.strip():
        raise HTTPException(502, "GeoQA2 did not generate a SPARQL query for this question.")
    return {"annotation_graph": graph, "sparql": query}
