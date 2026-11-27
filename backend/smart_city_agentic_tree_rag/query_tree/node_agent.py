"""Branch Node Agent: retrieve Description Tree evidence for one Query Tree leaf."""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np


logger = logging.getLogger(__name__)


class NodeAgent:
    """Execute the retrieval part of one branch; JEV separately decides tree operations."""

    def __init__(self, description_tree: Any,
                 embedding_service: Optional[Any] = None):
        self.description_tree = description_tree
        self.embedding_service = embedding_service

    def execute(self, node: dict, parent_result: Optional[dict] = None) -> dict:
        """Retrieve candidate sources only. MainAgent is the sole tool caller."""
        is_follow = parent_result is not None
        logger.info("Retrieving branch node: %s (modality=%s, follow=%s)",
                    node.get("query", ""), node.get("modality", "text"), is_follow)
        retrieved = self._retrieve(node)
        if not retrieved:
            return {
                "summary": "No relevant data source was retrieved.",
                "conclusion": "No matching Description Tree source.",
                "tool_used": "none",
                "retrieved_nodes": [],
                "retrieved_sources": [],
                "is_follow": is_follow,
            }

        sources = [{
            "node_id": item.node_id,
            "description": item.description,
            "score": float(score),
            "pointers": list(item.pointers),
        } for item, score in retrieved]
        return {
            "summary": f"Retrieved {len(sources)} candidate data nodes.",
            "conclusion": "Retrieval completed; awaiting MainAgent tool execution.",
            "tool_used": "none",
            "retrieved_nodes": [source["node_id"] for source in sources],
            "scores": [source["score"] for source in sources],
            "retrieved_sources": sources,
            "is_follow": is_follow,
        }

    def _retrieve(self, node: dict) -> list[tuple[Any, float]]:
        query = str(node.get("query", ""))
        target = str(node.get("target", "")).strip()
        if target and target.casefold() not in query.casefold():
            query = f"{query} Target: {target}"
        modality = node.get("modality", "text")
        index_modality = modality
        if self.embedding_service is None:
            raise RuntimeError("Node retrieval requires the configured embedding service.")
        from ..llm_mode import DATASET_REGION
        from .source_scope import matching_target_nodes, nodes_in_region
        all_nodes = self.description_tree.store.get_all_nodes()
        region_nodes = nodes_in_region(all_nodes, DATASET_REGION.get())
        binding_scope_nodes = region_nodes or all_nodes
        target_file = re.search(r"(?<![A-Za-z0-9_-])[A-Za-z0-9_.-]+\.(?:csv|tsv|geojson)(?![A-Za-z0-9_-])",
                                target, re.IGNORECASE)
        search_scope_nodes = region_nodes
        targeted_nodes = matching_target_nodes(region_nodes, target) if region_nodes else []
        if target_file and region_nodes:
            if not targeted_nodes:
                raise LookupError(
                    f"Node target {target!r} does not resolve to a source inside declared geographic "
                    f"scope {DATASET_REGION.get()!r}; refusing cross-region retrieval."
                )
            # Search and rerank descriptions for the declared source instead
            # of returning every regional node with a neutral score. The
            # exact source pointer is restored below if it falls outside top-k.
            search_scope_nodes = targeted_nodes
        scope_hint = node.get("scope_hint", "")
        if scope_hint:
            query = f"{query} scope hint: {scope_hint}"
        if modality == "image":
            query_embedding = self.embedding_service.encode_clip_text(query).astype(np.float32)
        elif modality in {"text", "geo"}:
            query_embedding = self.embedding_service.encode_one(query).astype(np.float32)
        else:
            raise ValueError(f"Unsupported Query Tree retrieval modality: {modality!r}.")

        # A planner may name an exact source file in a node target. Search a
        # wider HNSW-ranked candidate set for those nodes so MainAgent can bind
        # that declared file without substituting another retrieved dataset.
        top_k = 10 if target_file else 5
        retrieved = self.description_tree.flat_search(
            query=query,
            query_embedding=query_embedding,
            modality=index_modality,
            top_k=top_k,
            scope_node_ids={item.node_id for item in search_scope_nodes} if search_scope_nodes else None,
        )
        if target_file:
            # A branch that names a file binds to that exact source, even when
            # semantic top-k contains only another related table. Resolve the
            # basename against the persisted tree, and add a pointer only when
            # it identifies one unambiguous in-scope source path.
            target_nodes = targeted_nodes if region_nodes else matching_target_nodes(all_nodes, target)
            target_paths = {
                str(pointer.get("path", ""))
                for item in target_nodes
                for pointer in (item.pointers or [])
                if str(pointer.get("path", ""))
                and Path(str(pointer.get("path", ""))).name.casefold()
                == target_file.group(0).casefold()
            }
            if len(target_paths) == 1:
                exact_path = next(iter(target_paths))
                source_node = next((item for item in target_nodes
                    if any(str(pointer.get("path", "")) == exact_path
                           and str(pointer.get("type", "")).casefold() in {"csv", "csv_column", "table"}
                           for pointer in (item.pointers or []))), None)
                if source_node is not None and not any(
                    item.node_id == source_node.node_id for item, _ in retrieved
                ):
                    retrieved = [*retrieved, (source_node, 0.0)]
        return self._attach_declared_geosparql_binding(node, retrieved, binding_scope_nodes)

    @staticmethod
    def _attach_declared_geosparql_binding(node: dict, retrieved: list[tuple[Any, float]],
                                           scoped_nodes: list[Any]) -> list[tuple[Any, float]]:
        """Attach a source's declared RDF binding to explicit GeoSPARQL tasks.

        GeoSPARQL pointers are stored on source-description nodes, but a
        relevance top-k can return only the CSV pointer for the same file.
        A planner node with expected_tool=geosparql must still resolve the
        binding for that exact retrieved source rather than failing tool
        selection or searching a different dataset.
        """
        if str(node.get("expected_tool", "")).casefold() != "geosparql":
            return retrieved
        retrieved_paths = {
            str(pointer.get("path", ""))
            for item, _ in retrieved
            for pointer in item.pointers
            if pointer.get("type") in {"csv", "csv_column", "table"}
        }
        all_bindings = []
        seen_bindings = set()
        for item in scoped_nodes:
            for pointer in item.pointers:
                if pointer.get("type") != "geosparql" or not pointer.get("geosparql_manifest"):
                    continue
                key = (str(pointer.get("path", "")), str(pointer.get("geosparql_manifest", "")))
                if key in seen_bindings:
                    continue
                seen_bindings.add(key)
                all_bindings.append((item, pointer, key))
        candidates = [binding for binding in all_bindings if binding[2][0] in retrieved_paths]
        if len(candidates) != 1:
            target = str(node.get("target", "")).casefold()
            target_names = {part for part in re.findall(r"[a-z0-9_.-]+\.(?:csv|tsv)", target)}
            target_matches = [binding for binding in all_bindings
                              if Path(binding[2][0]).name.casefold() in target_names]
            if len(target_matches) == 1:
                candidates = target_matches
            elif len(all_bindings) == 1:
                # The declared region has exactly one RDF binding. Use it when
                # text retrieval returned only CSV pointers or missed the
                # file-level GeoSPARQL node. Ambiguous regions still abstain.
                candidates = all_bindings
        if len(candidates) != 1:
            return retrieved
        source_node, _, _ = candidates[0]
        if not any(item.node_id == source_node.node_id for item, _ in retrieved):
            return [*retrieved, (source_node, 0.0)]
        return retrieved

