# Strict No-Fallback Runtime Policy

**Status: normative. Applies to every production runtime path in this project.**

This rule covers query planning, JEV Query Tree decisions, Description Tree retrieval,
all embedding and reranking stages, tool selection and execution,
file ingestion, batch ingestion, answer generation, persistence, and streaming
responses. It applies to every query and file type, not to a particular city,
dataset, or task.

## Rule

Every request must execute the configured component and configured method. If a required model, embedding provider, modality index, retrieval leg, reranker, data source, parser, or tool fails, the operation must stop and report the component, operation, and original error. The system must not silently substitute another implementation, model, modality, tool, query plan, result, or data source.

An error must never be converted into an empty result, a successful status, an unranked candidate list, a partial answer, or a fabricated answer. The API must return an error (HTTP error for non-streaming requests; an explicit `error` SSE event for streaming requests). Logs alone do not satisfy this policy.

## Prohibited runtime behavior

- Replacing BGE/CLIP embeddings with hash, random, lexical, or another model's vectors.
- Replacing HNSW with brute-force cosine, BM25-only search, another modality index, or a different index when the configured index cannot load or search.
- Continuing with stale or missing index entries, missing description nodes, or an unavailable required modality.
- Replacing the configured cross-encoder with an LLM, raw candidate order, or another reranker after an error.
- Replacing a failed LLM plan, tree decision, tool choice, or answer with a heuristic, default, or canned response.
- Replacing a failed tool or parser with OCR, metadata guesses, file-level summaries, another tool, another source, or a partial result.
- Catching a branch exception, pruning that branch, and returning the rest as if the request completed successfully.
- Retrying a failed model, parser, or tool invocation with altered prompts or silently changed parameters.
- Replacing unreadable input with replacement characters, another encoding, guessed metadata, or an incomplete parse.

## Required behavior

1. Declare the required providers and methods in configuration and validate them at startup.
2. Validate persisted index metadata and index-to-Description-Tree node coverage before serving requests.
3. Propagate exceptions with their original cause. Do not catch an exception unless the same request is then failed with an explicit error response.
4. Mark a request successful only after every required branch and tool operation has completed under its configured method.
5. Keep ordinary domain outcomes distinct from failures. A valid zero-match retrieval is a result; a missing index, failed embedding, malformed model output, or unavailable source is an error.
6. Never repair or rebuild the Description Tree or persisted embeddings automatically during startup. Any explicit index repair must be a separate operation with a verified backup and an auditable report.
7. Batch operations must not return a successful partial result after any item fails. Return the failing item and its original cause as an API error.
8. Do not skip malformed rows, unreadable pointers, invalid model outputs, unsupported file types, or failed branches and then present the remaining results as complete. Deduplication is allowed only when content identity is verified and recorded.
9. A configured pipeline must execute every required stage. A legitimate zero-match result is distinct from a stage error and may be returned only after all required stages have run.
10. Do not retry a failed or empty model/parser/tool call at the application layer. Return that first failure with its stage and original cause. Any transport retry policy must be explicitly declared in the provider configuration and visible in the request trace.
11. Ingestion must use one declared parser and encoding per file type. Decode errors, malformed rows/features, unsupported extensions, parser errors, and configured enrichment errors stop that file and fail its batch; do not switch encodings or quietly drop records.
12. If a parser has a configured safety limit, exceeding it is an explicit error. Never truncate layers, bands, sections, columns, or query branches and report the remainder as complete.

## Retrieval contract

For a text or geo Query Tree node, encode the query with the configured BGE service, search the matching persisted HNSW index, run BM25, fuse the two result lists with RRF, then apply the configured cross-encoder when required. If any configured stage cannot execute, fail the request. Image nodes must use the configured CLIP encoder and image HNSW index; they must not be redirected to text retrieval.

The index is searched over its indexed nodes and returns a ranked Top-K subset. Top-K retrieval is not an exhaustive listing of every Description Tree node. Startup must report and validate index coverage so that “global index search” cannot be confused with “all nodes returned.”

## Ingestion contract

- CSV and TSV use strict UTF-8 with optional BOM. Excel and Parquet are not routed through the CSV parser; until dedicated parsers are configured, these extensions return an unsupported-format error.
- GeoJSON input must be a valid non-empty FeatureCollection with valid supported geometries and WGS84 coordinates. Malformed input is an error, never a zero-feature tree.
- PDF ingestion requires the configured MinerU service and fails on missing credentials, request errors, or empty extraction.
- Image ingestion requires the configured vision description path. It does not infer place names from filenames or substitute dimensions for visual content. OCR is an independent optional stage and, when enabled, its errors fail ingestion.
- GIS archives and rasters process every supported layer and band. If a configured limit is exceeded, ingestion fails with the observed count and configured limit.

## Change-control requirement

Changes to a provider, model, modality, index format, tool, parser, or error behavior require explicit configuration and an updated runtime trace. A fallback must not be introduced as an unannounced compatibility fix. Historical documents may describe old behavior, but this policy governs current code and README claims.

