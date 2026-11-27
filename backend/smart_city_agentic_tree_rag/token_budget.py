"""Tokenizer-backed budgets for prompts sent to LongCat and local JEV."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any


DEFAULT_LONGCAT_TOKENIZER = (
    Path(__file__).resolve().parent
    / "tokenization_assets"
    / "longcat"
    / "tokenizer.json"
)
DEFAULT_REQUEST_ENVELOPE_TOKENS = 256


@lru_cache(maxsize=2)
def _longcat_tokenizer(path: str):
    from tokenizers import Tokenizer

    tokenizer_path = Path(path)
    if not tokenizer_path.is_file():
        raise RuntimeError(
            "LongCat tokenizer file is missing; token-based request limits cannot be enforced: "
            f"{tokenizer_path}"
        )
    return Tokenizer.from_file(str(tokenizer_path))


def longcat_tokenizer():
    """Load the pinned local LongCat tokenizer without network or code loading."""
    path = os.getenv("CITY_LONGCAT_TOKENIZER_PATH", str(DEFAULT_LONGCAT_TOKENIZER))
    return _longcat_tokenizer(str(Path(path).resolve()))


def count_tokens(text: str, tokenizer: Any | None = None) -> int:
    """Count text tokens with the supplied model tokenizer or bundled LongCat tokenizer."""
    if not isinstance(text, str):
        raise TypeError("Token counting requires text.")
    selected = tokenizer or longcat_tokenizer()
    encoded = selected.encode(text, add_special_tokens=False)
    token_ids = getattr(encoded, "ids", encoded)
    return len(token_ids)


def count_payload_tokens(payload: Any, *, tokenizer: Any | None = None,
                         envelope_tokens: int = 0) -> int:
    """Count a compact JSON payload plus an explicit chat-template reserve."""
    serialized = payload if isinstance(payload, str) else json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), default=str,
    )
    return count_tokens(serialized, tokenizer=tokenizer) + max(0, int(envelope_tokens))


def _offsets(text: str, tokenizer: Any | None = None) -> list[tuple[int, int]]:
    selected = tokenizer or longcat_tokenizer()
    if hasattr(selected, "encode"):
        encoded = selected.encode(text, add_special_tokens=False)
        offsets = getattr(encoded, "offsets", None)
        if offsets is not None:
            return list(offsets)
    encoded = selected(
        text, add_special_tokens=False, return_offsets_mapping=True,
    )
    return [tuple(pair) for pair in encoded["offset_mapping"]]


def prefix_by_tokens(text: str, budget: int, *, tokenizer: Any | None = None) -> str:
    """Return a lossless text prefix ending at a tokenizer boundary."""
    budget = int(budget)
    if budget <= 0 or not text:
        return ""
    offsets = _offsets(text, tokenizer)[:budget]
    end = max((right for left, right in offsets if right > left), default=0)
    prefix = text[:end]
    while prefix and count_tokens(prefix, tokenizer) > budget:
        offsets = _offsets(prefix, tokenizer)
        if len(offsets) <= 1:
            return ""
        end = max((right for left, right in offsets[:-1] if right > left), default=0)
        prefix = prefix[:end]
    return prefix


def suffix_by_tokens(text: str, budget: int, *, tokenizer: Any | None = None) -> str:
    """Return a lossless text suffix beginning at a tokenizer boundary."""
    budget = int(budget)
    if budget <= 0 or not text:
        return ""
    offsets = _offsets(text, tokenizer)
    selected = offsets[-budget:]
    start = min((left for left, right in selected if right > left), default=len(text))
    suffix = text[start:]
    while suffix and count_tokens(suffix, tokenizer) > budget:
        offsets = _offsets(suffix, tokenizer)
        if len(offsets) <= 1:
            return ""
        start = min((left for left, right in offsets[1:] if right > left), default=len(suffix))
        suffix = suffix[start:]
    return suffix


def truncate_to_tokens(text: str, budget: int, *, tokenizer: Any | None = None) -> str:
    """Keep the first budgeted tokens without cutting token-boundary text."""
    if count_tokens(text, tokenizer) <= int(budget):
        return text
    return prefix_by_tokens(text, budget, tokenizer=tokenizer)


def split_text_by_tokens(text: str, budget: int, *, tokenizer: Any | None = None) -> list[str]:
    """Split text into complete, contiguous pieces that each fit a token budget."""
    if budget <= 0:
        raise ValueError("Token chunk budget must be positive.")
    if count_tokens(text, tokenizer) <= budget:
        return [text]
    pieces: list[str] = []
    current = ""

    def flush():
        nonlocal current
        if current:
            pieces.append(current)
            current = ""

    for line in text.splitlines(keepends=True):
        while count_tokens(line, tokenizer) > budget:
            flush()
            piece = prefix_by_tokens(line, budget, tokenizer=tokenizer)
            if not piece:
                raise RuntimeError("Tokenizer could not split an oversized text chunk safely.")
            pieces.append(piece)
            line = line[len(piece):]
        if count_tokens(current + line, tokenizer) > budget:
            flush()
        current += line
    flush()
    return pieces or [text]


def split_around_tokens(text: str, edge_budget: int, *, tokenizer: Any | None = None):
    """Keep token-bounded beginning/end sections and return the middle evidence."""
    if count_tokens(text, tokenizer) <= edge_budget * 2:
        return text, "", ""
    head = prefix_by_tokens(text, edge_budget, tokenizer=tokenizer)
    tail = suffix_by_tokens(text, edge_budget, tokenizer=tokenizer)
    if len(head) + len(tail) >= len(text):
        return text, "", ""
    return head, text[len(head):len(text) - len(tail)], tail
