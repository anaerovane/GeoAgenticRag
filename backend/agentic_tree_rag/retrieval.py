from __future__ import annotations

from typing import Protocol

from .models import RetrievalResult, SearchRequest


class Retriever(Protocol):
    async def search(self, request: SearchRequest) -> RetrievalResult: ...


class EmptyRetriever:
    """No-op adapter until concrete targets and modalities are specified."""

    async def search(self, request: SearchRequest) -> RetrievalResult:
        return RetrievalResult(metadata={"status": "not_configured"})
