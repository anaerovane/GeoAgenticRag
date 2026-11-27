"""Configured visual sub-agent imported from the project's canonical mst-rag runtime."""
from __future__ import annotations

import os
import sys

_MST_RAG_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../mst-rag"))
if _MST_RAG_PATH not in sys.path:
    sys.path.insert(0, _MST_RAG_PATH)

# Import errors are intentional and visible: a stub would falsely report image
# analysis as successful when the configured vision implementation is missing.
from mst_rag.llm.vision import VisionSubAgent, VisionResult, vision_subagent

__all__ = ["VisionSubAgent", "VisionResult", "vision_subagent"]

