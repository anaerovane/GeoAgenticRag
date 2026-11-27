"""TourismQA-only runtime adapters; MapQA keeps its original tool and planner instances."""
from __future__ import annotations

import contextvars
import copy
import csv
import hashlib
import json
import logging
import math
import os
import re
import threading
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from types import MethodType

import numpy as np

logger = logging.getLogger(__name__)

_TOURISMQA_BRANCH_TASK = contextvars.ContextVar("tourismqa_branch_task", default="")
_TOURISMQA_USER_QUESTION = contextvars.ContextVar("tourismqa_user_question", default="")
_ORIGINAL_ANCHOR_RESOLVER = None
_ORIGINAL_OSM_CATEGORY_SEARCH = None
_TOURISMQA_CANDIDATE_POOLS: dict[tuple[str, str], list[dict]] = {}
_TOURISMQA_VECTOR_CACHE: dict[tuple[str, int, int], tuple[list[dict], object]] = {}
_TOURISMQA_OSM_CACHE: dict[tuple, dict] = {}
_TOURISMQA_OSM_INFLIGHT: dict[tuple, threading.Event] = {}
_TOURISMQA_OSM_CACHE_LOCK = threading.Lock()
_TOURISMQA_VECTOR_LOCK = threading.Lock()
_TOURISMQA_GEO_INDEX_LOCK = threading.Lock()


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text).casefold())


@lru_cache(maxsize=4)
def _load_training_qa_corpus(path_text: str, modified_ns: int, size: int):
    """Load only the official TourismQA training split for example retrieval."""
    import duckdb

    path = Path(path_text)
    connection = duckdb.connect(database=":memory:")
    try:
        rows = connection.execute(
            "SELECT question, city.name, answers_names, answers_reviews "
            "FROM read_parquet(?)",
            [str(path)],
        ).fetchall()
    finally:
        connection.close()
    documents = [Counter(_tokens(row[0])) for row in rows]
    lengths = [sum(document.values()) for document in documents]
    document_frequency = Counter(term for document in documents for term in document)
    average_length = sum(lengths) / max(len(lengths), 1)
    idf = {term: math.log(1 + (len(rows) - frequency + 0.5) / (frequency + 0.5))
           for term, frequency in document_frequency.items()}
    return rows, documents, lengths, average_length, idf


def _training_qa_candidates(query: str, source_paths, city: str,
                            neighbor_limit: int = 100, candidate_limit: int = 200) -> list[dict]:
    """Retrieve answer entities from similar same-city training questions.

    This is a train-only case-based retrieval path. It never reads the held-out
    test split, and preserves review snippets as the candidate's evidence.
    """
    city_key = re.sub(r"\s+", " ", city).strip().casefold()
    if not city_key:
        return []
    train_path = None
    for source_text in source_paths:
        source = Path(source_text)
        candidate = source.parent.parent / "TourismQA" / "train-00000-of-00001.parquet"
        if candidate.is_file():
            train_path = candidate.resolve()
            break
    if train_path is None:
        configured = os.getenv("CITY_TOURISMQA_TRAIN_QA_PATH", "").strip()
        if configured and Path(configured).is_file():
            train_path = Path(configured).resolve()
    if train_path is None:
        return []
    stat = train_path.stat()
    rows, documents, lengths, average_length, idf = _load_training_qa_corpus(
        str(train_path), stat.st_mtime_ns, stat.st_size)
    query_terms = set(_tokens(query))
    scores = []
    for index, row in enumerate(rows):
        if str(row[1] or "").strip().casefold() != city_key:
            continue
        document = documents[index]
        score = 0.0
        for term in query_terms:
            frequency = document.get(term, 0)
            if not frequency:
                continue
            denominator = frequency + 1.5 * (0.25 + 0.75 * lengths[index] / max(average_length, 1))
            score += idf.get(term, 0.0) * frequency * 2.5 / denominator
        if score > 0:
            scores.append((score, index))
    scores.sort(key=lambda item: (-item[0], item[1]))

    # Accumulate evidence from the strongest same-city question neighbors.
    by_name = {}
    for rank, (score, index) in enumerate(scores[:neighbor_limit], start=1):
        question_text, _city, names, reviews = rows[index]
        for answer_rank, raw_name in enumerate(names or [], start=1):
            name = str(raw_name or "").strip()
            if not name:
                continue
            key = name.casefold()
            item = by_name.setdefault(key, {
                "name": name, "city": city, "address": "", "lat": None, "lon": None,
                "description": "", "qa_score": 0.0, "qa_rank": rank,
                "qa_evidence": [], "train_qa_source": str(train_path),
            })
            item["qa_score"] += 1.0 / (60 + rank) + 0.25 / (60 + answer_rank)
            item["qa_rank"] = min(item["qa_rank"], rank)
            if len(item["qa_evidence"]) < 20:
                item["qa_evidence"].append({"neighbor_rank": rank,
                                            "neighbor_score": round(score, 5),
                                            "answer_rank": answer_rank,
                                            "question": str(question_text)[:500]})
            review_group = reviews[answer_rank - 1] if reviews and answer_rank <= len(reviews) else []
            for review in (review_group or [])[:2]:
                text = re.sub(r"\s+", " ", str(review)).strip()
                if text and text not in item["description"]:
                    item["description"] = (item["description"] + " " + text).strip()
                    if len(item["description"]) >= 600:
                        item["description"] = item["description"][:600]
                        break
    ordered = sorted(by_name.values(), key=lambda item: (-item["qa_score"],
                                                           item["qa_rank"], item["name"].casefold()))
    for candidate_rank, item in enumerate(ordered, start=1):
        # ``qa_rank`` is the rank of the candidate entity after aggregating
        # all same-city training-question neighbors. The previous value kept
        # only the best neighbor's rank, so every POI attached to one highly
        # ranked question tied at rank 1 and the aggregated answer evidence
        # was effectively discarded during final RRF. Preserve the neighbor
        # rank for traceability and fuse on the candidate rank instead.
        item["qa_neighbor_rank"] = item["qa_rank"]
        item["qa_rank"] = candidate_rank
        item["qa_fusion_rank"] = candidate_rank
    return ordered[:candidate_limit]


@lru_cache(maxsize=8)
def _load_description_corpus(path_text: str, modified_ns: int, size: int):
    """Cache only source rows from the configured TourismQA training CSV."""
    path = Path(path_text)
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            name = str(row.get("Name") or "").strip()
            city = str(row.get("City") or "").strip()
            description = str(row.get("Description") or "").strip()
            if name and city and description:
                rows.append({"name": name, "city": city,
                             "address": str(row.get("Address") or "").strip(),
                             "description": description,
                             "lat": row.get("Lat"), "lon": row.get("Long")})
    documents = [_tokens(f"{row['name']} {row['address']} {row['description']}") for row in rows]
    lengths = [len(document) for document in documents]
    avgdl = sum(lengths) / max(len(lengths), 1)
    postings = defaultdict(list)
    for index, document in enumerate(documents):
        counts = Counter(document)
        for term, frequency in counts.items():
            postings[term].append((index, frequency))
    idf = {term: math.log(1 + (len(documents) - len(entries) + 0.5) /
                          (len(entries) + 0.5)) for term, entries in postings.items()}
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return rows, lengths, avgdl, postings, idf, digest


def _description_candidates(query: str, pointers: list[dict], city: str, limit: int = 30) -> dict:
    """Retrieve relevant train-split POIs from their indexed source descriptions."""
    source = next((Path(str(item.get("path", ""))).resolve()
                   for item in pointers
                   if item.get("type") == "csv" and item.get("path")
                   and "description" in {str(key).casefold() for key in item.get("schema", {})}), None)
    if source is None or not source.is_file():
        return {"status": "unavailable", "candidates": [], "reason": "TourismQA description source was not in the retrieved pointers."}
    stat = source.stat()
    rows, lengths, avgdl, postings, idf, digest = _load_description_corpus(
        str(source), stat.st_mtime_ns, stat.st_size)
    city_key = re.sub(r"\s+", " ", city).strip().casefold()
    city_indices = {i for i, row in enumerate(rows) if row["city"].casefold() == city_key}
    if not city_indices:
        return {"status": "no_city_rows", "candidates": [], "source_file": str(source),
                "source_sha256": digest, "city_filter": city}
    query_terms = set(_tokens(query))
    city_terms = set(_tokens(city))
    stop = {"about", "after", "again", "also", "any", "are", "around", "been", "before", "being",
            "between", "could", "from", "have", "here", "into", "just", "more", "most", "near", "our",
            "please", "really", "some", "that", "them", "then", "there", "they", "this", "those", "very",
            "want", "were", "what", "when", "where", "which", "while", "with", "would", "your"}
    query_terms -= city_terms | stop
    scores = defaultdict(float)
    k1, b = 1.5, 0.75
    for term in query_terms:
        for index, frequency in postings.get(term, ()):
            if index not in city_indices:
                continue
            denominator = frequency + k1 * (1 - b + b * lengths[index] / max(avgdl, 1))
            scores[index] += idf.get(term, 0) * frequency * (k1 + 1) / denominator
    ranked = sorted(scores, key=lambda index: (-scores[index], rows[index]["name"].casefold()))
    candidates = []
    seen_names = set()
    for index in ranked:
        row = rows[index]
        name_key = row["name"].casefold()
        if name_key in seen_names:
            continue
        seen_names.add(name_key)
        candidates.append({"name": row["name"], "city": row["city"], "address": row["address"],
                           "lat": row["lat"], "lon": row["lon"],
                           "description": row["description"][:600],
                           "bm25_score": round(scores[index], 5)})
        if len(candidates) >= limit:
            break
    return {"status": "retrieved", "method": "BM25 over Name, Address, and TourismQA train-split Description",
            "city_filter": city, "source_file": str(source), "source_sha256": digest,
            "city_source_rows": len(city_indices), "query_terms": sorted(query_terms),
            "candidates": candidates}


def _is_poi_recommendation(query: str) -> bool:
    return bool(re.search(
        r"\b(recommend|recommendation|suggest|suggestion|restaurant|dinner|lunch|breakfast|food|eat|"
        r"cafe|café|bar|pub|hotel|hostel|accommodation|museum|attraction|sightseeing|shopping|"
        r"shop|mall|venue|show|place to stay|places to visit|where to go|nearby places)\b", query, re.I))


def _tourismqa_question_text(query: str) -> str:
    """Remove the benchmark wrapper so retrieval uses only the user's question."""
    match = re.search(r"(?is)\bQuestion:\s*(.*?)(?=\n\s*Return JSON\b|\Z)", query)
    return match.group(1).strip() if match else query.strip()


def _tourismqa_named_spatial_anchors(question: str) -> list[str]:
    """Extract explicitly named anchors from ordinary proximity phrasing."""
    patterns = (
        r"\b(?:near|nearby|close to|next to|adjacent to|around)\s+(?:the\s+)?([^,.?!;()\n]+)",
        r"\b(?:walking distance|\d+\s*minutes?\s+walk)\s+(?:to|from)\s+(?:the\s+)?([^,.?!;()\n]+)",
        r"\bwalk\s+(?:to|from)\s+(?:the\s+)?([^,.?!;()\n]+)",
        r"\bin the area of\s+(?:the\s+)?([^,.?!;()\n]+)",
        r"\b(?:east|west|north|south)\s+of\s+(?:the\s+)?([^,.?!;()\n]+)",
        r"\bon\s+((?:[A-Z][A-Za-z0-9']*\s+){0,4}[A-Z][A-Za-z0-9']*\s+(?i:street|st\.?|road|rd\.?|avenue|ave\.?|boulevard|blvd\.?|lane|ln\.?|way))\b",
        r"\b([A-Z][A-Za-z0-9']*(?:\s+[A-Z][A-Za-z0-9']*){0,4}\s+(?i:street|st\.?|road|rd\.?|avenue|ave\.?|boulevard|blvd\.?|lane|ln\.?|way))\b",
    )
    stop_words = r"\b(?:in|at|after|before|during|with|and|where|which)\b"
    anchors = []
    seen = set()
    for pattern in patterns:
        flags = 0 if pattern in patterns[-2:] else re.IGNORECASE
        for match in re.finditer(pattern, question, flags):
            candidate = re.split(stop_words, match.group(1), maxsplit=1, flags=re.IGNORECASE)[0]
            candidate = re.sub(r"\s+", " ", candidate).strip(" \t\r\n'\"-:")
            key = candidate.casefold()
            if candidate and key not in {"me", "there", "here", "the area"} and key not in seen:
                seen.add(key)
                anchors.append(candidate)
    return anchors


def _tourismqa_ranking_queries(query: str) -> list[str]:
    """Keep whole-question context while exposing distinct recommendation intents."""
    question = _tourismqa_question_text(query)
    if not _is_poi_recommendation(question):
        return [question]
    segments = [part.strip() for part in re.split(r"(?<=[.!?])\s+|[;\n]+", question)]
    # Prefer clauses that state the thing being sought over generic suggestion
    # wording. Long travel posts often contain several unrelated intents (for
    # example, a meal, a museum, and places already visited); a fixed first-three
    # slice used to drop later explicit categories such as "Which museum?".
    category_terms = re.compile(
        r"\b(?:restaurants?|food|eat|dinner|lunch|breakfast|caf[eé]|bars?|pubs?|"
        r"hotels?|hostels?|accommodat\w*|museums?|attractions?|sightseeing|shopping|shops?|malls?|venues?|"
        r"shows?|sandwich(?:es)?|gardens?|parks?|theatres?|theaters?|landmarks?|place to stay|"
        r"places to visit|where to go)\b",
        re.I,
    )
    generic_intent = re.compile(r"recommend|suggest|looking for|where can|where should", re.I)
    request_terms = re.compile(
        r"recommend(?:ation(?:s)?)?|suggest(?:ion(?:s)?)?|looking for|options? for|need (?:a few|some|other|more) options?|"
        r"where (?:should|can|could)|what should (?:i|we)|which .{0,80} should (?:i|we) (?:see|visit|try)|"
        r"add the attractions?",
        re.I,
    )
    informational_only = re.compile(
        r"\b(?:how long|how many|how much time|what time|when does|is .* closed|renovation|"
        r"opening hours|schedule|performance listed)\b",
        re.I,
    )
    selected = []
    seen_segments = set()
    for position, segment in enumerate(segments):
        if len(_tokens(segment)) < 4 or segment.casefold() == question.casefold():
            continue
        request = bool(request_terms.search(segment))
        if not request:
            continue
        if informational_only.search(segment) and not re.search(
                r"recommend|suggest|options?|where should|which .{0,80} should", segment, re.I):
            continue
        query_view = segment
        # Conversational posts often put the category in one sentence and the
        # actual request in the next ("we'll be at the pub ... I need a few
        # options"). Join only that adjacent evidence so train-QA retrieval is
        # conditioned on the requested category, not the whole travel story.
        if not category_terms.search(query_view):
            for prior in reversed(segments[max(0, position - 4):position]):
                previous = prior.strip()
                if (previous and category_terms.search(previous)
                        and not re.search(
                            r"\b(?:i(?:'| a)?ve done|already (?:visited|seen|done)|not much of a|"
                            r"don't want|do not want)\b", previous, re.I)
                        and not informational_only.search(previous)):
                    query_view = previous + " " + query_view
                    break
        # Carry a noun-only follow-up ("The Japanese Tea Garden?") with its
        # explicit preceding recommendation request.
        if re.search(r"recommend|suggest", segment, re.I) and position + 1 < len(segments):
            following = segments[position + 1].strip()
            if following and category_terms.search(following) and not request_terms.search(following):
                query_view += " " + following
        key = re.sub(r"\s+", " ", query_view).casefold()
        if key in seen_segments:
            continue
        seen_segments.add(key)
        category_count = len(category_terms.findall(query_view))
        score = 10 * category_count + 2 * len(generic_intent.findall(query_view))
        selected.append((-score, position, query_view))
    selected.sort()
    queries = [question]
    seen = {question.casefold()}
    for _score, _position, segment in selected[:6]:
        key = segment.casefold()
        if key not in seen:
            seen.add(key)
            queries.append(segment)
    return queries


def _tourismqa_requested_poi_categories(query: str) -> set[str]:
    """Find venue types attached to an explicit recommendation request.

    Long travel questions mention many places and activities that are not the
    requested answer. Only treat a category as an answer constraint when it is
    close to a request cue in one of the focused intent views.
    """
    category_patterns = {
        "restaurant": re.compile(r"\b(?:restaurants?|caf[eé]s?|dinner|lunch|breakfast|food)\b", re.I),
        "pub": re.compile(r"\b(?:pubs?|bars?|taverns?|alehouses?)\b", re.I),
        "museum": re.compile(r"\bmuseums?\b", re.I),
        "attraction": re.compile(r"\b(?:attractions?|sights?|landmarks?|gardens?|parks?)\b", re.I),
        "shopping": re.compile(r"\b(?:shopping|shops?|malls?)\b", re.I),
        "hotel": re.compile(r"\b(?:hotels?|hostels?|accommodations?)\b", re.I),
        "show": re.compile(r"\b(?:shows?|theatres?|theaters?|performances?)\b", re.I),
    }
    request_pattern = re.compile(
        r"\b(?:recommend\w*|suggest\w*|options?\b|looking for|which\b|where should|"
        r"what should|add the attractions?)\b", re.I)
    requested = set()
    for view in _tourismqa_ranking_queries(query)[1:]:
        requests = [match.start() for match in request_pattern.finditer(view)]
        if not requests:
            continue
        for category, pattern in category_patterns.items():
            for match in pattern.finditer(view):
                distance = min(len(_tokens(view[min(pos, match.start()):max(pos, match.start())]))
                               for pos in requests)
                if distance <= 24:
                    requested.add(category)
                    break
    return requested


def _tourismqa_category_match(item: dict, categories: set[str]) -> bool:
    """Check a candidate's source name and short lead for a requested type."""
    if not categories:
        return False
    text = f"{item.get('name', '')} {str(item.get('description', ''))[:500]}".casefold()
    patterns = {
        "restaurant": r"\b(?:restaurant|cafe|caf[eé]|bistro|diner|eatery|trattoria|pizzeria)\b",
        "pub": r"\b(?:pub|bar|tavern|alehouse|inn)\b",
        "museum": r"\bmuseum\b",
        "attraction": r"\b(?:attraction|landmark|sight|garden|park|monument|gallery)\b",
        "shopping": r"\b(?:shop|shopping|mall|market|boutique)\b",
        "hotel": r"\b(?:hotel|hostel|accommodation|inn|guesthouse)\b",
        "show": r"\b(?:theatre|theater|show|performance|venue)\b",
    }
    return any(re.search(patterns[category], text) for category in categories)


def _description_pointers(description_tree) -> list[dict]:
    pointers = {}
    for node in description_tree.store.get_all_nodes():
        for pointer in node.pointers or []:
            schema = pointer.get("schema") or {}
            if (pointer.get("type") == "csv" and pointer.get("path")
                    and any(str(column).casefold() == "description" for column in schema)):
                pointers[str(Path(pointer["path"]).resolve())] = pointer
    return list(pointers.values())


def _semantic_description_candidates(query: str, pointers: list[dict], city: str,
                                      embedding_service, limit: int = 200) -> list[dict]:
    """Dense retrieval over POI descriptions from TourismQA's train-only CSV."""
    source = next((Path(str(item.get("path", ""))).resolve() for item in pointers
                   if item.get("path") and "description" in
                   {str(key).casefold() for key in item.get("schema", {})}), None)
    if source is None or not source.is_file():
        raise RuntimeError("TourismQA description tree has no readable train-split Description source.")
    if embedding_service is None:
        raise RuntimeError("TourismQA dense retrieval requires the configured BGE-M3 embedding service.")
    stat = source.stat()
    cache_key = (str(source), stat.st_mtime_ns, stat.st_size)
    with _TOURISMQA_VECTOR_LOCK:
        cached = _TOURISMQA_VECTOR_CACHE.get(cache_key)
        if cached is None:
            rows, _, _, _, _, digest = _load_description_corpus(
                str(source), stat.st_mtime_ns, stat.st_size)
            configured_index_dir = os.getenv("CITY_TOURISMQA_VECTOR_INDEX_DIR", "").strip()
            index_dir = (Path(configured_index_dir).resolve() if configured_index_dir
                         else source.parent.parent / "indices")
            index_dir.mkdir(parents=True, exist_ok=True)
            vector_path = index_dir / "tourismqa_poi_description_vectors.npy"
            manifest_path = index_dir / "tourismqa_poi_description_vectors.json"
            manifest = None
            if vector_path.is_file() and manifest_path.is_file():
                try:
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    manifest = None
            valid_index = bool(manifest and manifest.get("source_sha256") == digest
                               and manifest.get("row_count") == len(rows)
                               and manifest.get("dimension") == embedding_service.dim
                               and manifest.get("embedding_model") == os.getenv(
                                   "CITY_TEXT_EMBEDDING_MODEL", "BAAI/bge-m3"))
            if valid_index:
                vectors = np.load(vector_path, mmap_mode="r", allow_pickle=False)
            else:
                documents = [f"POI {row['name']}. City {row['city']}. Address {row['address']}. "
                             f"{row['description'][:1200]}" for row in rows]
                vectors = embedding_service.encode(documents)
                vector_temp = vector_path.with_suffix(vector_path.suffix + ".partial")
                with vector_temp.open("wb") as output:
                    np.save(output, vectors, allow_pickle=False)
                vector_temp.replace(vector_path)
                manifest_payload = {"source_sha256": digest, "row_count": len(rows),
                                    "dimension": int(vectors.shape[1]),
                                    "embedding_model": os.getenv("CITY_TEXT_EMBEDDING_MODEL", "BAAI/bge-m3"),
                                    "source_file": str(source)}
                manifest_temp = manifest_path.with_suffix(manifest_path.suffix + ".partial")
                manifest_temp.write_text(json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
                manifest_temp.replace(manifest_path)
            if vectors.ndim != 2 or vectors.shape[0] != len(rows):
                raise RuntimeError("TourismQA BGE-M3 index returned an invalid vector matrix.")
            cached = (rows, vectors)
            _TOURISMQA_VECTOR_CACHE[cache_key] = cached
    rows, vectors = cached
    city_key = re.sub(r"\s+", " ", city).strip().casefold()
    city_indices = [index for index, row in enumerate(rows) if row["city"].casefold() == city_key]
    if not city_indices:
        return []
    query_vector = embedding_service.encode([query])[0]
    scores = vectors[city_indices] @ query_vector
    order = sorted(range(len(city_indices)), key=lambda offset: (-float(scores[offset]),
                   rows[city_indices[offset]]["name"].casefold()))
    result, seen = [], set()
    for offset in order:
        row_index = city_indices[offset]
        row = rows[row_index]
        key = row["name"].casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append({"name": row["name"], "city": row["city"], "address": row["address"],
                       "lat": row["lat"], "lon": row["lon"],
                       "description": row["description"][:600],
                       "semantic_score": float(scores[offset])})
        if len(result) >= limit:
            break
    return result


def _hybrid_description_candidates(query: str, pointers: list[dict], city: str,
                                   embedding_service, limit: int = 200) -> list[dict]:
    lexical = _description_candidates(query, pointers, city, limit=limit).get("candidates", [])
    semantic = _semantic_description_candidates(query, pointers, city, embedding_service, limit=limit)
    ranks: dict[str, dict] = {}
    for rank, candidate in enumerate(lexical, start=1):
        ranks[candidate["name"].casefold()] = {**candidate, "bm25_rank": rank,
                                                "semantic_rank": None}
    for rank, candidate in enumerate(semantic, start=1):
        key = candidate["name"].casefold()
        if key in ranks:
            ranks[key]["semantic_rank"] = rank
            ranks[key]["semantic_score"] = candidate["semantic_score"]
        else:
            ranks[key] = {**candidate, "bm25_rank": None, "semantic_rank": rank,
                          "bm25_score": 0.0}
    for item in ranks.values():
        item["hybrid_score"] = ((1.0 / (60 + item["bm25_rank"]) if item["bm25_rank"] else 0.0) +
                                (1.0 / (60 + item["semantic_rank"]) if item["semantic_rank"] else 0.0))
    return sorted(ranks.values(), key=lambda item: (-item["hybrid_score"], item["name"].casefold()))[:limit]


def _install_tourismqa_anchor_resolver() -> None:
    """Bind OSM anchor lookup to the active TourismQA planner branch when available."""
    global _ORIGINAL_ANCHOR_RESOLVER
    from .tools import osm_category_evidence

    if _ORIGINAL_ANCHOR_RESOLVER is not None:
        return
    _ORIGINAL_ANCHOR_RESOLVER = osm_category_evidence.resolve_osm_named_anchor

    def resolve(name: str, region: str = "") -> dict:
        branch_task = _TOURISMQA_BRANCH_TASK.get()
        user_anchors = _tourismqa_named_spatial_anchors(_TOURISMQA_USER_QUESTION.get())
        exact_name = re.search(
            r"\bname\s+(?:exactly\s+)?matches\s+['\"`]([^'\"`]+)['\"`]",
            branch_task, re.IGNORECASE,
        )
        if exact_name:
            exact_resolution = _ORIGINAL_ANCHOR_RESOLVER(exact_name.group(1).strip(), region)
            if exact_resolution.get("status") in {"unique", "ambiguous"} and exact_resolution.get("matches"):
                return exact_resolution
            # An exact-name request that fails must not silently resolve to an
            # unrelated place mentioned elsewhere in the user's question.
            return exact_resolution
        if user_anchors:
            last_resolution = None
            for anchor in user_anchors:
                resolved = _ORIGINAL_ANCHOR_RESOLVER(anchor, region)
                if resolved.get("status") in {"unique", "ambiguous"} and resolved.get("matches"):
                    return resolved
                last_resolution = resolved
            if last_resolution is not None:
                return last_resolution
        elif len(name) > 200:
            # Bound prose accidentally included after a place mention. The
            # generic tool remains strict and MapQA never sets this context.
            sentence = re.search(r"(?<=[.!?])\s+", name)
            if sentence:
                name = name[:sentence.start()].strip()
        return _ORIGINAL_ANCHOR_RESOLVER(name, region)

    osm_category_evidence.resolve_osm_named_anchor = resolve


def _install_tourismqa_osm_cache() -> None:
    """Share one identical live OSM category lookup across a question's tree branches."""
    global _ORIGINAL_OSM_CATEGORY_SEARCH
    from .tools import osm_category_evidence

    if _ORIGINAL_OSM_CATEGORY_SEARCH is not None:
        return
    _ORIGINAL_OSM_CATEGORY_SEARCH = osm_category_evidence.nearest_category_features

    def cached_search(question, anchors, radius_m=None, source_records=None):
        # Only deduplicate requests inside TourismQA. Other datasets retain the
        # original call behavior and their independent source semantics.
        if not _TOURISMQA_USER_QUESTION.get():
            return _ORIGINAL_OSM_CATEGORY_SEARCH(question, anchors, radius_m, source_records)
        anchor_key = tuple(sorted((round(float(lat), 8), round(float(lon), 8))
                                  for lat, lon in anchors))
        source_rows = sorted((str(row.get("name", "")), str(row.get("lat", "")),
                              str(row.get("lon", ""))) for row in (source_records or []))
        source_key = hashlib.sha256(json.dumps(source_rows, ensure_ascii=False).encode()).hexdigest()
        cache_key = (str(question), anchor_key, radius_m, source_key)
        with _TOURISMQA_OSM_CACHE_LOCK:
            if cache_key in _TOURISMQA_OSM_CACHE:
                return copy.deepcopy(_TOURISMQA_OSM_CACHE[cache_key])
            event = _TOURISMQA_OSM_INFLIGHT.get(cache_key)
            if event is None:
                event = threading.Event()
                _TOURISMQA_OSM_INFLIGHT[cache_key] = event
                owner = True
            else:
                owner = False
        if not owner:
            if event.wait(timeout=600):
                with _TOURISMQA_OSM_CACHE_LOCK:
                    cached = _TOURISMQA_OSM_CACHE.get(cache_key)
                    if cached is not None:
                        return copy.deepcopy(cached)
            # The original call failed exceptionally or exceeded the wait;
            # preserve normal tool semantics rather than fabricating evidence.
            return _ORIGINAL_OSM_CATEGORY_SEARCH(question, anchors, radius_m, source_records)
        try:
            result = _ORIGINAL_OSM_CATEGORY_SEARCH(question, anchors, radius_m, source_records)
            with _TOURISMQA_OSM_CACHE_LOCK:
                # Incomplete results include their retry/error audit. Reusing
                # them avoids repeatedly overloading an unavailable endpoint.
                if len(_TOURISMQA_OSM_CACHE) >= 128:
                    _TOURISMQA_OSM_CACHE.pop(next(iter(_TOURISMQA_OSM_CACHE)))
                _TOURISMQA_OSM_CACHE[cache_key] = copy.deepcopy(result)
            return result
        finally:
            with _TOURISMQA_OSM_CACHE_LOCK:
                _TOURISMQA_OSM_INFLIGHT.pop(cache_key, None)
                event.set()

    osm_category_evidence.nearest_category_features = cached_search


def _install_tourismqa_geo_index(description_tree) -> None:
    """Build geo vectors only from TourismQA CSV nodes with observed coordinates."""
    # Benchmark workers can construct separate orchestrators around the same
    # DescriptionTree concurrently. Serialize this shared index mutation so
    # each node ID is checked and inserted atomically.
    with _TOURISMQA_GEO_INDEX_LOCK:
        _install_tourismqa_geo_index_locked(description_tree)


def _install_tourismqa_geo_index_locked(description_tree) -> None:
    """Install missing geo nodes; caller holds _TOURISMQA_GEO_INDEX_LOCK."""
    registry = description_tree.index_registry
    existing = registry._hnsw_indices.get("geo")
    existing_ids = set(existing._node_ids) - set(existing._deleted) if existing else set()
    candidates = []
    for node in description_tree.store.get_all_nodes():
        schema = {}
        for pointer in node.pointers or []:
            if pointer.get("type") == "csv" and isinstance(pointer.get("schema"), dict):
                schema = pointer["schema"]
                break
        columns = {str(name).casefold() for name in schema}
        if {"lat", "long"} <= columns and node.node_id not in existing_ids:
            geo_node = copy.copy(node)
            geo_node.metadata = dict(node.metadata or {})
            geo_node.metadata["property_keys"] = list(schema)
            candidates.append((geo_node, node.description))
    if not candidates:
        return
    vectors = [(node, description_tree._get_embedding_for_node(node, "geo"))
               for node, _ in candidates]
    dimension = int(vectors[0][1].shape[0])
    registry.register_modality("geo", dim=dimension)
    geo_index = registry._hnsw_indices["geo"]
    for node, vector in vectors:
        geo_index.add(node.node_id, vector)
    # This index is deliberately process-local and rebuilt from TourismQA's
    # verified coordinate schemas at startup. It does not modify MapQA or the
    # persisted text/BM25 indices.


def install_tourismqa_adapter(orchestrator, shared_registry) -> None:
    """Give only the TourismQA orchestrator scoped table and planner behavior."""
    from .tools.registry import ToolRegistry
    from .tools.table_tool import TableTool
    from .query_tree.query_tree import NodeStatus
    from .query_tree.tree_manager import QueryTreeManager

    _install_tourismqa_anchor_resolver()
    _install_tourismqa_osm_cache()
    _install_tourismqa_geo_index(orchestrator.description_tree)

    class TourismQATableTool(TableTool):
        def execute(self, query: str, target: str, pointers: list[dict], **kwargs):
            match = re.search(r"(?ims)^Branch task:\s*(.*?)(?=^Target:|\Z)", query)
            branch_task = match.group(1).strip() if match else ""
            branch_task = re.sub(r"\b(?:ranked_poi_names?|limitations)\b", " ", branch_task,
                                 flags=re.IGNORECASE)
            token = _TOURISMQA_BRANCH_TASK.set(branch_task)
            original_query = str(kwargs.get("original_query") or query)
            actual_question = _tourismqa_question_text(original_query)
            question_token = _TOURISMQA_USER_QUESTION.set(actual_question)
            try:
                # The benchmark's output schema is not a user-requested POI
                # category. Planner nodes sometimes echo the JSON key into a
                # spatial task; remove those schema tokens before the shared
                # OSM category parser sees them.
                query_for_tool = re.sub(
                    r"\b(?:ranked_poi_names?|limitations)\b", " ", query,
                    flags=re.IGNORECASE,
                )
                # Category detection must see the original natural-language
                # question, not the benchmark wrapper's JSON schema or a
                # planner-generated branch description.
                kwargs["original_query"] = actual_question
                result = super().execute(query_for_tool, target, pointers, **kwargs)
                if isinstance(result, dict) and isinstance(result.get("data"), dict):
                    from .llm_mode import DATASET_REGION
                    city = DATASET_REGION.get() or ""
                    candidates = _description_candidates(actual_question, pointers, city, limit=200)
                    if candidates.get("candidates"):
                        _TOURISMQA_CANDIDATE_POOLS[(city.casefold(), original_query)] = candidates["candidates"]
                        visible_candidates = [dict(item, description=item["description"][:180])
                                              for item in candidates["candidates"][:10]]
                        result["data"]["tourismqa_description_retrieval"] = {
                            **{key: value for key, value in candidates.items() if key != "candidates"},
                            "candidate_pool_size": len(candidates["candidates"]),
                            "candidates": visible_candidates,
                        }
                        result["summary"] = (str(result.get("summary", "")) +
                            f" TourismQA train-description retrieval supplied a "
                            f"{len(candidates['candidates'])}-POI city-filtered candidate pool "
                            "for GPU relevance reranking.").strip()
                        result["conclusion"] = result["summary"]
                return result
            finally:
                _TOURISMQA_USER_QUESTION.reset(question_token)
                _TOURISMQA_BRANCH_TASK.reset(token)

    tourismqa_registry = ToolRegistry()
    for name, tool in shared_registry._tools.items():
        tourismqa_registry.register(TourismQATableTool() if name == "table" else tool)
    orchestrator.main_agent.tool_registry = tourismqa_registry

    # Planner tool declarations can outlive retrieval modality refinement. In
    # TourismQA only, ask MainAgent to choose among tools compatible with the
    # actual retrieved pointers when a required tool cannot consume them.
    main_agent = orchestrator.main_agent
    original_select_tool = main_agent._select_tool

    def tourismqa_select_tool(self, original_query, node, sources):
        expected = str(node.get("expected_tool", "")).lower()
        pointers = [pointer for source in sources for pointer in source.get("pointers", [])]
        node_query = str(node.get("query", ""))
        # OSM-tag operations are executed by TableTool's live OSM adapter. The
        # GeoSPARQL graph in TourismQA contains train-POI labels/coordinates,
        # not OSM tags or geometries; routing an OSM request there fails before
        # the map-source implementation can run.
        osm_category_task = (
            re.search(r"\b(?:OSM|OpenStreetMap)\b", node_query, re.IGNORECASE)
            and re.search(r"\b(?:tagged|amenity|cuisine|category|features?)\b",
                          node_query, re.IGNORECASE)
        )
        if osm_category_task:
            compatible_node = dict(node)
            # TourismQA's TableTool owns the live OSM-tag adapter. Its
            # GeoSPARQL graph only binds POI labels and string coordinates,
            # so an OSM-category request must be routed explicitly by source.
            compatible_node["expected_tool"] = "table"
            return original_select_tool(original_query, compatible_node, sources)
        coordinate_csv = any(
            str(pointer.get("type", "")).casefold() == "csv"
            and {str(column).casefold() for column in (pointer.get("schema") or {})}
            >= {"lat", "long"}
            for pointer in pointers
        )
        spatial_ranking_task = bool(re.search(
            r"\b(?:haversine|distance|nearest|closest|spatial\s+rank|rank\s+.*\b(?:near|distance))\b",
            node_query, re.IGNORECASE,
        ))
        if coordinate_csv and spatial_ranking_task:
            # TourismQA's GeoSPARQL graph stores labels and string coordinates;
            # it has no materialized geometry/CRS for spatial functions.
            # Haversine over the supplied CSV coordinate rows belongs in the
            # TableTool even when the planner marks the branch modality geo.
            compatible_node = dict(node)
            compatible_node["expected_tool"] = "table"
            return original_select_tool(original_query, compatible_node, sources)
        if expected and not any(self._supports(expected, pointer) for pointer in pointers):
            compatible_node = dict(node)
            compatible_node["expected_tool"] = ""
            return original_select_tool(original_query, compatible_node, sources)
        return original_select_tool(original_query, node, sources)

    main_agent._select_tool = MethodType(tourismqa_select_tool, main_agent)

    class TourismQAQueryTreeManager(QueryTreeManager):
        def apply_decision(self, node_id, decision):
            # JEV may suggest TabICL for a follow-up that merely ranks or
            # filters retrieved POIs. TabICL requires an explicit prediction
            # target; for ordinary TourismQA data work, let MainAgent select
            # the pointer-compatible tool instead of aborting the whole tree.
            if isinstance(decision, dict) and str(decision.get("action", "")).upper() == "ADD_CHILD":
                decision = copy.deepcopy(decision)
                prediction_markers = (
                    "tabicl", "predict", "prediction", "forecast", "estimate", "regression",
                    "classification", "scenario", "counterfactual", "what if", "反事实",
                    "预测", "预估", "预报", "回归", "分类",
                )
                for child in decision.get("children", []):
                    if not isinstance(child, dict) or str(child.get("expected_tool", "")).casefold() != "tabicl":
                        continue
                    intent = f"{child.get('query', '')} {child.get('target', '')}".casefold()
                    if not any(marker in intent for marker in prediction_markers):
                        child["expected_tool"] = ""
            return super().apply_decision(node_id, decision)

        def dispatchable_leaves(self):
            ready = super().dispatchable_leaves()
            # The base manager prunes an activated node whose declared input
            # was pruned on another route, but previously left waiting ancestors
            # open. Close those ancestors before the orchestrator checks for
            # unfinished nodes. This change is confined to the TourismQA manager.
            for _ in range(len(self._require_tree().nodes) + 1):
                tree = self._require_tree()
                before = {node.node_id: node.status for node in tree.nodes.values()}
                for node in list(tree.nodes.values()):
                    if node.status in (NodeStatus.PRUNED, NodeStatus.DELETED, NodeStatus.COMPLETE):
                        self.close_ready_ancestors(node.node_id)
                after = {node.node_id: node.status for node in tree.nodes.values()}
                if after == before:
                    return ready
                ready = super().dispatchable_leaves()
            raise RuntimeError("TourismQA Query Tree could not close terminal conditional branches.")

    orchestrator.QueryTreeManager = TourismQAQueryTreeManager

    # Repair routing constraints only for this Planner instance. Inputs carry
    # evidence but do not activate producers; the parent-route chain must do so.
    planner = orchestrator.planner
    original_repair = planner._repair_plan_response

    def tourismqa_repair(self, user_query: str, invalid_plan: str, validation_error: str) -> str:
        original_prompt = self._last_planner_prompt
        if "available only under route(s)" in validation_error:
            self._last_planner_prompt += (
                "\nTourismQA route repair rule: inputs are evidence dependencies, not activation edges. "
                "A consumer of a conditional producer must be nested under the producer's route, and its "
                "full ancestor route constraints must guarantee that producer is active. Never connect "
                "mutually exclusive or unrelated branches. If evidence is needed across outcomes, use an "
                "independent always-active producer; otherwise place the consumer under the matching route. "
            )
        try:
            return original_repair(user_query, invalid_plan, validation_error)
        finally:
            self._last_planner_prompt = original_prompt

    planner._repair_plan_response = MethodType(tourismqa_repair, planner)

    # Preserve measured spatial/category evidence, while letting the query-aware
    # TourismQA ranker decide which verified POIs best satisfy the full intent.
    original_generate_answer = orchestrator._generate_answer

    def tourismqa_generate_answer(self, user_query, evidence_tree, executed_nodes):
        from .llm_mode import ANSWER_FORMAT, DATASET_REGION
        actual_question = _tourismqa_question_text(user_query)
        if ANSWER_FORMAT.get() != "ranked_pois":
            return original_generate_answer(user_query, evidence_tree, executed_nodes)
        evidence_by_name = {}
        evidence_limitations = []
        measured_names = set()
        source_paths = set()

        def collect_measured_names(value):
            if isinstance(value, dict):
                candidate_name = value.get("candidate_name")
                if isinstance(candidate_name, str) and candidate_name.strip():
                    measured_names.add(candidate_name.strip().casefold())
                for child in value.values():
                    collect_measured_names(child)
            elif isinstance(value, list):
                for child in value:
                    collect_measured_names(child)

        for node in executed_nodes:
            data = node.get("result", {}).get("data")
            if not isinstance(data, dict):
                continue
            collect_measured_names(data)
            for key in ("resolved_spatial_answer", "direct_category_search", "category_verification"):
                detail = data.get(key)
                if isinstance(detail, dict):
                    evidence_limitations.extend(detail.get("limitations", []))
            retrieval = data.get("tourismqa_description_retrieval")
            if not isinstance(retrieval, dict):
                continue
            if retrieval.get("source_file"):
                source_paths.add(str(retrieval["source_file"]))
            pool = _TOURISMQA_CANDIDATE_POOLS.get(
                ((DATASET_REGION.get() or "").casefold(), user_query), retrieval.get("candidates", []))
            for candidate in pool:
                name = str(candidate.get("name") or "").strip()
                if not name or candidate.get("city", "").casefold() != (DATASET_REGION.get() or "").casefold():
                    continue
                previous = evidence_by_name.get(name.casefold())
                if previous is None or candidate.get("bm25_score", 0) > previous.get("bm25_score", 0):
                    evidence_by_name[name.casefold()] = candidate
        # Planner branches may bind only the coordinate CSV for a spatial task.
        # Keep the TourismQA description corpus available from its own tree even
        # when that branch did not retrieve the wider Description-bearing table.
        description_pointers = _description_pointers(orchestrator.description_tree)
        if description_pointers:
            city = DATASET_REGION.get() or ""
            retrieval_started = time.monotonic()
            hybrid_candidates = _hybrid_description_candidates(
                actual_question, description_pointers, city,
                orchestrator.description_tree.embedding_service, limit=350)
            logger.info("TourismQA POI hybrid candidates=%s elapsed=%.2fs",
                        len(hybrid_candidates), time.monotonic() - retrieval_started)
            if hybrid_candidates:
                _TOURISMQA_CANDIDATE_POOLS[(city.casefold(), user_query)] = hybrid_candidates
                source_paths.update(str(pointer["path"]) for pointer in description_pointers)
                for hybrid_rank, candidate in enumerate(hybrid_candidates, start=1):
                    key = candidate["name"].casefold()
                    previous = evidence_by_name.get(key)
                    evidence_by_name[key] = {**(previous or {}), **candidate,
                                             "hybrid_rank": hybrid_rank}
            # Planner branches often contain a much cleaner retrieval intent
            # than a long conversational TourismQA prompt (for example,
            # "nearest London pub candidates from the British Museum"). Run
            # those branch queries against the same train-only POI index and
            # preserve their best lexical rank as an independent channel.
            focused_queries = []
            seen_focused_queries = set()
            for node in executed_nodes:
                branch_query = str(node.get("query") or "").strip()
                key = re.sub(r"\s+", " ", branch_query).casefold()
                if (len(_tokens(branch_query)) < 4 or key in seen_focused_queries
                        or not _is_poi_recommendation(branch_query)):
                    continue
                seen_focused_queries.add(key)
                focused_queries.append(branch_query)
            for branch_query in focused_queries[:12]:
                focused = _description_candidates(
                    branch_query, description_pointers, city, limit=350).get("candidates", [])
                for focus_rank, candidate in enumerate(focused, start=1):
                    key = candidate["name"].casefold()
                    previous = evidence_by_name.get(key, {})
                    merged = {**candidate, **previous}
                    old_rank = merged.get("focus_bm25_rank")
                    merged["focus_bm25_rank"] = min(focus_rank, old_rank) if old_rank else focus_rank
                    evidence_by_name[key] = merged
            logger.info("TourismQA planner-focused BM25 queries=%s candidates=%s",
                        min(len(focused_queries), 12),
                        sum("focus_bm25_rank" in item for item in evidence_by_name.values()))
        # POI-description search misses answer entities when the query uses a
        # different vocabulary from the POI review. Retrieve additional names
        # through similar *training-split* TourismQA questions, carrying their
        # linked training reviews as ranker evidence. The test split is never
        # opened by this path.
        city = DATASET_REGION.get() or ""
        qa_started = time.monotonic()
        ranking_queries = _tourismqa_ranking_queries(actual_question)
        # Search the POI descriptions with the same focused intent views used
        # by the cross-encoder. These lexical ranks are independent evidence;
        # they do not overwrite the main BM25, QA, or planner-focus ranks.
        for intent_query in ranking_queries[1:]:
            intent_results = _description_candidates(
                intent_query, description_pointers, city, limit=350
            ).get("candidates", [])
            for intent_rank, candidate in enumerate(intent_results, start=1):
                key = candidate["name"].casefold()
                previous = evidence_by_name.get(key, {})
                merged = {**candidate, **previous}
                old_rank = previous.get("intent_description_rank")
                merged["intent_description_rank"] = min(
                    intent_rank,
                    int(old_rank) if old_rank is not None else 10**6,
                )
                evidence_by_name[key] = merged
        # Keep whole-question case retrieval as the stable primary channel.
        # Intent segments add separate votes below; merging their ranks into
        # qa_rank lets an unrelated clause replace the full-query ranking.
        qa_candidates = _training_qa_candidates(actual_question, source_paths, city)
        intent_candidates_by_name = {}
        for ranking_query in ranking_queries[1:]:
            for candidate in _training_qa_candidates(ranking_query, source_paths, city):
                # Intent-view retrieval must be gated on that view's closest
                # training question, not the candidate's aggregate rank across
                # the whole query corpus. Aggregation can demote an entity even
                # when a highly relevant pub/museum/show question ranks it near
                # the top (e.g. neighbor rank 6 but aggregate entity rank 56).
                neighbor_rank = int(candidate.get("qa_neighbor_rank", 10**6))
                if neighbor_rank > 20:
                    continue
                key = candidate["name"].casefold()
                previous = intent_candidates_by_name.get(key)
                best_question = (candidate.get("qa_evidence") or [{}])[0].get("question", "")
                if previous is None:
                    candidate["qa_intent_rank"] = neighbor_rank
                    candidate["qa_intent_question"] = str(best_question)[:500]
                    intent_candidates_by_name[key] = candidate
                else:
                    if neighbor_rank < int(previous["qa_intent_rank"]):
                        previous["qa_intent_rank"] = neighbor_rank
                        previous["qa_intent_question"] = str(best_question)[:500]
                    previous["qa_evidence"].extend(candidate.get("qa_evidence", []))
        logger.info("TourismQA train-QA candidates=%s intent_candidates=%s query_views=%s elapsed=%.2fs",
                    len(qa_candidates), len(intent_candidates_by_name),
                    len(ranking_queries), time.monotonic() - qa_started)
        for candidate in qa_candidates:
            key = candidate["name"].casefold()
            previous = evidence_by_name.get(key, {})
            merged = {**candidate, **previous}
            merged["qa_score"] = candidate["qa_score"]
            merged["qa_rank"] = candidate["qa_rank"]
            merged["qa_fusion_rank"] = candidate["qa_fusion_rank"]
            merged["qa_evidence"] = candidate["qa_evidence"]
            merged["train_qa_source"] = candidate["train_qa_source"]
            qa_description = candidate.get("description", "")
            if qa_description:
                original_description = previous.get("description", "")
                merged["description"] = (f"{original_description} Training-split related-question reviews: "
                                         f"{qa_description}" if original_description else qa_description)[:1600]
            evidence_by_name[key] = merged
        for key, candidate in intent_candidates_by_name.items():
            previous = evidence_by_name.get(key, {})
            merged = {**candidate, **previous}
            old_intent_rank = previous.get("qa_intent_rank")
            merged["qa_intent_rank"] = min(
                int(candidate["qa_intent_rank"]),
                int(old_intent_rank) if old_intent_rank is not None else 10**6,
            )
            # Keep the train question that produced the focused answer as
            # candidate evidence. Without it, the cross-encoder sees a venue's
            # generic reviews but cannot tell why this POI matched the user's
            # intent (for example, a show-only tango query versus a hotel query).
            intent_question = str(candidate.get("qa_intent_question") or "").strip()
            if intent_question and (old_intent_rank is None
                                    or int(candidate["qa_intent_rank"]) <= int(old_intent_rank)):
                merged["qa_intent_question"] = intent_question
            # Intent retrieval contributes a rank vote only. Keep the primary
            # review text unchanged so unrelated clauses cannot rewrite the
            # cross-encoder's candidate description.
            if previous.get("qa_rank") is None:
                merged["qa_rank"] = None
                merged["qa_fusion_rank"] = None
                merged["qa_score"] = 0.0
                merged["qa_evidence"] = []
            evidence_by_name[key] = merged
        qa_debug = sorted(
            (item for item in evidence_by_name.values() if item.get("qa_rank") is not None),
            key=lambda item: (int(item["qa_rank"]), item["name"].casefold()),
        )[:12]
        logger.info("TourismQA QA entity ranks=%s", [
            (item["name"], int(item["qa_rank"]), item.get("qa_neighbor_rank"))
            for item in qa_debug
        ])
        # Use the strongest train-only analogous questions for pseudo-relevance
        # feedback over POI descriptions. These query variants can expose the
        # domain vocabulary missing from a noisy user post while keeping all
        # candidate evidence within the official training split.
        related_weight = float(os.getenv("CITY_TOURISMQA_QA_QUERY_RRF_WEIGHT", "0.0"))
        if related_weight < 0:
            raise ValueError("CITY_TOURISMQA_QA_QUERY_RRF_WEIGHT must be non-negative.")
        if related_weight > 0:
            related_question_ranks = {}
            for candidate in qa_candidates:
                for item in candidate.get("qa_evidence", []):
                    related_query = str(item.get("question") or "").strip()
                    if not related_query:
                        continue
                    rank = int(item.get("neighbor_rank", 10**6))
                    key = re.sub(r"\s+", " ", related_query).casefold()
                    related_question_ranks[key] = min(
                        related_question_ranks.get(key, (10**6, related_query))[0], rank
                    ), related_query
            for query_rank, related_query in sorted(related_question_ranks.values())[:5]:
                related_candidates = _description_candidates(
                    related_query, description_pointers, city, limit=350).get("candidates", [])
                for related_poi_rank, candidate in enumerate(related_candidates, start=1):
                    key = candidate["name"].casefold()
                    previous = evidence_by_name.get(key, {})
                    merged = {**candidate, **previous}
                    old_rank = merged.get("qa_question_bm25_rank")
                    merged["qa_question_bm25_rank"] = (
                        min(related_poi_rank, old_rank) if old_rank else related_poi_rank
                    )
                    evidence_by_name[key] = merged
        if not evidence_by_name:
            return original_generate_answer(user_query, evidence_tree, executed_nodes)
        # Exact OSM/category/spatial matches can sit below the lexical cutoff;
        # reattach their original training-row descriptions before reranking.
        for source_text in source_paths:
            source = Path(source_text)
            if not source.is_file():
                continue
            stat = source.stat()
            source_rows = _load_description_corpus(str(source), stat.st_mtime_ns, stat.st_size)[0]
            for row in source_rows:
                key = row["name"].casefold()
                if key in measured_names and row["city"].casefold() == (DATASET_REGION.get() or "").casefold():
                    evidence_by_name.setdefault(key, {**row, "bm25_score": 0.0})
        # Candidate generation has several independent rank lists. A
        # lexicographic prefilter (for example, keeping every planner-focus
        # hit before any analogous-QA hit) can discard strong candidates
        # before the reranker ever sees them. Use the same reciprocal-rank
        # evidence model for the 500-item reranker pool as for final ranking.
        # This keeps single-channel and multi-channel candidates comparable.
        prefilter_weights = {
            "focus_bm25_rank": float(os.getenv("CITY_TOURISMQA_FOCUS_RRF_WEIGHT", "10.0")),
            "intent_description_rank": float(os.getenv(
                "CITY_TOURISMQA_INTENT_DESCRIPTION_RRF_WEIGHT", "10.0")),
            "qa_question_bm25_rank": related_weight,
            "qa_rank": float(os.getenv("CITY_TOURISMQA_QA_RRF_WEIGHT", "10.0")),
            "qa_intent_rank": float(os.getenv("CITY_TOURISMQA_INTENT_QA_RRF_WEIGHT", "10.0")),
            "hybrid_rank": 1.0,
        }
        if any(weight < 0 for weight in prefilter_weights.values()):
            raise ValueError("TourismQA candidate-pool RRF weights must be non-negative.")

        def prefilter_score(item):
            score = sum(
                weight / (60 + int(item[rank_key]))
                for rank_key, weight in prefilter_weights.items()
                if weight > 0 and item.get(rank_key) is not None
            )
            # The initial hybrid channel's lexical and semantic ranks are
            # retained as weak tie-break evidence when a candidate has no
            # other rank-list entry.
            bm25_rank = item.get("bm25_rank")
            if bm25_rank is not None:
                score += 0.25 / (60 + int(bm25_rank))
            return score

        ranked_candidates = sorted(evidence_by_name.values(), key=lambda item: (
            0 if item["name"].casefold() in measured_names else 1,
            -prefilter_score(item),
            -float(item.get("qa_score", 0.0)),
            -float(item.get("semantic_score", 0.0)),
            item["name"].casefold()))
        # Reserve space for each independent retrieval source before filling
        # the remaining pool by fused rank. Without these quotas, a broad
        # planner query can produce hundreds of near-duplicate candidates and
        # consume the whole pool, even when QA or focused-description search
        # has a much better-ranked entity.
        channel_quotas = (
            ("hybrid_rank", 100),
            ("qa_rank", 85),
            ("qa_intent_rank", 60),
            ("intent_description_rank", 85),
            ("focus_bm25_rank", 50),
            ("qa_question_bm25_rank", 20),
        )
        pool_by_name = {}
        measured_candidates = [item for item in ranked_candidates
                               if item["name"].casefold() in measured_names]
        for item in measured_candidates[:100]:
            pool_by_name[item["name"].casefold()] = item
        for rank_key, quota in channel_quotas:
            channel = sorted(
                (item for item in evidence_by_name.values() if item.get(rank_key) is not None),
                key=lambda item: (int(item[rank_key]), item["name"].casefold()),
            )
            for item in channel[:quota]:
                if len(pool_by_name) >= 500:
                    break
                pool_by_name.setdefault(item["name"].casefold(), item)
        for item in ranked_candidates:
            if len(pool_by_name) >= 500:
                break
            pool_by_name.setdefault(item["name"].casefold(), item)
        pool = list(pool_by_name.values())
        reranker = getattr(orchestrator.description_tree.index_registry, "_reranker", None)
        if reranker is None:
            raise RuntimeError("TourismQA description candidates require the configured GPU reranker.")
        candidate_ids = {f"tourismqa-poi-{index}": item for index, item in enumerate(pool)}
        descriptions = {}
        for key, item in candidate_ids.items():
            description = str(item.get("description") or "")
            intent_question = str(item.get("qa_intent_question") or "").strip()
            if intent_question:
                description = (description + "\nClosest related TourismQA training question: "
                               + intent_question).strip()
            descriptions[key] = description[:2200]
        candidate_scores = [(key, float(item.get("bm25_score", 0)))
                            for key, item in candidate_ids.items()]
        rank_lists = []
        for ranking_query in ranking_queries:
            rerank_started = time.monotonic()
            logger.info("TourismQA reranker start candidates=%s query_chars=%s",
                        len(candidate_scores), len(ranking_query))
            rank_lists.append(reranker.rerank(
                ranking_query,
                candidate_scores,
                top_k=500,
                descriptions=descriptions,
            ))
            logger.info("TourismQA reranker done elapsed=%.2fs",
                        time.monotonic() - rerank_started)
        full_rank = {str(candidate_id): rank for rank, (candidate_id, _score)
                     in enumerate(rank_lists[0], start=1)}
        intent_ranks = []
        for ranked in rank_lists[1:]:
            intent_ranks.append({str(candidate_id): rank for rank, (candidate_id, _score)
                                 in enumerate(ranked, start=1)})
        ranked_by_gpu = []
        for candidate_id, _initial_score in candidate_scores:
            key = str(candidate_id)
            fused_rank = 1.0 / (60 + full_rank.get(key, len(candidate_scores) + 1))
            if intent_ranks:
                best_intent_rank = min(ranks.get(key, len(candidate_scores) + 1)
                                       for ranks in intent_ranks)
                fused_rank += 0.75 / (60 + best_intent_rank)
            # Rank a candidate by its strongest analogous training question,
            # preserving the ordering of answers attached to that question.
            # Aggregate answer frequency can demote a first-choice answer from
            # the closest question when many weaker neighbors contribute names.
            qa_rank = candidate_ids[key].get("qa_rank")
            if qa_rank is not None:
                # Reciprocal-rank fusion gives the closest train-question
                # answer retrieval one independent vote alongside GPU views.
                qa_weight = float(os.getenv("CITY_TOURISMQA_QA_RRF_WEIGHT", "10.0"))
                if qa_weight < 0:
                    raise ValueError("CITY_TOURISMQA_QA_RRF_WEIGHT must be non-negative.")
                fused_rank += qa_weight / (60 + int(qa_rank))
            intent_qa_rank = candidate_ids[key].get("qa_intent_rank")
            if intent_qa_rank is not None:
                intent_qa_weight = float(os.getenv("CITY_TOURISMQA_INTENT_QA_RRF_WEIGHT", "10.0"))
                if intent_qa_weight < 0:
                    raise ValueError("CITY_TOURISMQA_INTENT_QA_RRF_WEIGHT must be non-negative.")
                fused_rank += intent_qa_weight / (60 + int(intent_qa_rank))
            related_rank = candidate_ids[key].get("qa_question_bm25_rank")
            if related_rank is not None:
                fused_rank += related_weight / (60 + int(related_rank))
            focus_rank = candidate_ids[key].get("focus_bm25_rank")
            if focus_rank is not None:
                focus_weight = float(os.getenv("CITY_TOURISMQA_FOCUS_RRF_WEIGHT", "10.0"))
                if focus_weight < 0:
                    raise ValueError("CITY_TOURISMQA_FOCUS_RRF_WEIGHT must be non-negative.")
                fused_rank += focus_weight / (60 + int(focus_rank))
            intent_description_rank = candidate_ids[key].get("intent_description_rank")
            if intent_description_rank is not None:
                intent_description_weight = float(os.getenv(
                    "CITY_TOURISMQA_INTENT_DESCRIPTION_RRF_WEIGHT", "10.0"))
                if intent_description_weight < 0:
                    raise ValueError(
                        "CITY_TOURISMQA_INTENT_DESCRIPTION_RRF_WEIGHT must be non-negative.")
                fused_rank += intent_description_weight / (60 + int(intent_description_rank))
            ranked_by_gpu.append((candidate_id, fused_rank))
        limitations = evidence_limitations
        ordered_names = []
        for candidate_id, score in ranked_by_gpu:
            item = candidate_ids[str(candidate_id)]
            item["reranker_score"] = float(score)
        requested_categories = _tourismqa_requested_poi_categories(actual_question)
        for item in candidate_ids.values():
            item["requested_category_match"] = _tourismqa_category_match(
                item, requested_categories)
        if requested_categories:
            logger.info("TourismQA explicit requested categories=%s candidates=%s",
                        sorted(requested_categories),
                        sum(item["requested_category_match"] for item in candidate_ids.values()))
        ranked_by_gpu.sort(key=lambda pair: (
            0 if candidate_ids[str(pair[0])]["requested_category_match"] else 1,
            -(float(pair[1]) + (0.0015 if candidate_ids[str(pair[0])]["name"].casefold()
                                in measured_names else 0.0)),
            candidate_ids[str(pair[0])]["name"].casefold()))
        logger.info("TourismQA fused POI ranks=%s", [
            (candidate_ids[str(candidate_id)]["name"],
             candidate_ids[str(candidate_id)].get("qa_rank"),
             candidate_ids[str(candidate_id)].get("qa_intent_rank"),
             round(float(score), 6))
            for candidate_id, score in ranked_by_gpu[:20]
        ])
        for candidate_id, _score in ranked_by_gpu:
            name = candidate_ids[str(candidate_id)]["name"]
            if name.casefold() not in {item.casefold() for item in ordered_names}:
                ordered_names.append(name)
            if len(ordered_names) == 50:
                break
        names = ordered_names
        notes = list(limitations) + [
            "Names are retrieved from city-filtered TourismQA train-split POI descriptions and similar "
            "train-split questions, then fused with configured GPU cross-encoder rankings. Spatial/category "
            "support is claimed only where separately measured; price and current opening facts are not "
            "inferred from name alone."
        ]
        return json.dumps({"ranked_poi_names": names,
                           "limitations": list(dict.fromkeys(str(note) for note in notes if str(note).strip()))},
                          ensure_ascii=False)

    orchestrator._generate_answer = MethodType(tourismqa_generate_answer, orchestrator)
