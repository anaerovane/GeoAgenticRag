"""Read-only, bounded subject lookup for a configured YAGO2geo endpoint."""
import json
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from api_support import setting


class SubjectLookup(BaseModel):
    model_config = ConfigDict(extra="forbid")
    iri: str = Field(pattern=r"^https?://[^\s<>\x00-\x1f\x7f{}|`^\\\x22]+$", max_length=2000)
    limit: int = Field(default=25, ge=1, le=100)


def subject_facts(query: SubjectLookup) -> list[dict]:
    sparql = (f"SELECT ?predicate ?object WHERE {{ <{query.iri}> ?predicate ?object }} "
              f"ORDER BY ?predicate ?object LIMIT {query.limit}")
    request = Request(setting("GEOQA2_YAGO_ENDPOINT"), data=urlencode({"query": sparql}).encode(),
                      headers={"Accept": "application/sparql-results+json",
                               "Content-Type": "application/x-www-form-urlencoded"}, method="POST")
    try:
        with urlopen(request, timeout=30) as response:
            bindings = json.load(response)["results"]["bindings"]
        if not isinstance(bindings, list) or len(bindings) > query.limit:
            raise ValueError("Invalid binding count")
        return [{"subject": query.iri, "predicate": row["predicate"]["value"],
                 "object": row["object"]} for row in bindings]
    except (URLError, TimeoutError, ValueError, TypeError, KeyError) as exc:
        raise HTTPException(502, "YAGO2geo did not return usable subject facts.") from exc


class AnswerQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sparql: str = Field(min_length=1, max_length=24000)


def execute_answer(query: AnswerQuery) -> dict:
    from pyparsing import ParseBaseException, ParseResults
    from rdflib.plugins.sparql.parser import parseQuery
    from rdflib.plugins.sparql.parserutils import CompValue

    try:
        parsed = parseQuery(query.sparql)
    except (ParseBaseException, ValueError) as exc:
        raise HTTPException(422, "Expected a valid GeoSPARQL query.") from exc
    if parsed[1].name not in {"SelectQuery", "AskQuery"}:
        raise HTTPException(422, "Only SELECT and ASK queries are supported.")
    pending = [parsed]
    while pending:
        node = pending.pop()
        if isinstance(node, CompValue):
            if node.name in {"ServiceGraphPattern", "DatasetClause"}:
                raise HTTPException(422, "Federation and external dataset clauses are disabled.")
            pending.extend(node.values())
        elif isinstance(node, (ParseResults, list, tuple)):
            pending.extend(node)

    request = Request(setting("GEOQA2_YAGO_ENDPOINT"),
                      data=urlencode({"query": query.sparql}).encode(),
                      headers={"Accept": "application/sparql-results+json",
                               "Content-Type": "application/x-www-form-urlencoded"}, method="POST")
    try:
        with urlopen(request, timeout=45) as response:
            raw = response.read(2_000_001)
        if len(raw) > 2_000_000:
            raise ValueError("The result exceeds 2 MB.")
        result = json.loads(raw)
        if "boolean" not in result and not isinstance(result.get("results", {}).get("bindings"), list):
            raise ValueError("Unexpected query result")
        return result
    except (URLError, TimeoutError, ValueError, TypeError, AttributeError) as exc:
        raise HTTPException(502, {"stage": "yago2geo_query",
                                  "message": "YAGO2geo did not return a usable answer."}) from exc
