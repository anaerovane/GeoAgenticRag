"""Provider-aware latency policy for schema-only JSON generation."""
from ..llm_mode import invoke_llm


def invoke_structured(llm, prompt):
    return invoke_llm(llm, prompt)

