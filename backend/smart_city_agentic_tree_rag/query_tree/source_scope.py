"""Resolve an explicit dataset region against persisted source paths."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any


_GENERIC_REGION_WORDS = {"united", "states", "america", "country", "province", "county"}


def region_tokens(region: str | None) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", str(region or "").casefold())
    return [token for token in tokens if len(token) >= 4 and token not in _GENERIC_REGION_WORDS]


def node_source_paths(node: Any) -> list[str]:
    paths = [str(getattr(node, "source_file", "") or "")]
    paths.extend(str(pointer.get("path", "")) for pointer in (getattr(node, "pointers", []) or []))
    return [path for path in paths if path]


def nodes_in_region(nodes: list[Any], region: str | None) -> list[Any]:
    """Return nodes whose persisted source path names an explicit region.

    Empty results mean the corpus does not encode the requested region in its
    paths, so callers may retain their ordinary semantic retrieval behavior.
    """
    tokens = region_tokens(region)
    if not tokens:
        return []
    return [node for node in nodes
            if any(any(token in re.sub(r"[^a-z0-9]+", "_", path.casefold())
                       for token in tokens) for path in node_source_paths(node))]


def matching_target_nodes(nodes: list[Any], target: str) -> list[Any]:
    basenames = {Path(path).name.casefold() for node in nodes for path in node_source_paths(node)}
    target_lower = str(target or "").casefold()
    mentioned = {name for name in basenames if re.search(
        rf"(?<![a-z0-9_-]){re.escape(name)}(?![a-z0-9_-])", target_lower)}
    if not mentioned:
        return []
    return [node for node in nodes
            if any(Path(path).name.casefold() in mentioned for path in node_source_paths(node))]
