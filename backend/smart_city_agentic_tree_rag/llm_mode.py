"""Request-scoped answer and model latency modes."""
from contextvars import ContextVar
from threading import BoundedSemaphore, Lock
from time import perf_counter
import logging
import json
import os
from .token_budget import (
    count_tokens,
    count_payload_tokens,
    prefix_by_tokens,
    suffix_by_tokens,
    split_around_tokens,
    split_text_by_tokens,
)

QUERY_MODE = ContextVar("query_mode", default="report")
ANSWER_FORMAT = ContextVar("answer_format", default="text")
DATASET_REGION = ContextVar("dataset_region", default=os.getenv("CITY_DATASET_REGION", ""))
QUERY_ID = ContextVar("query_id", default="")
QUERY_USAGE = ContextVar("query_usage", default=None)
logger = logging.getLogger(__name__)
_MAX_CONCURRENT_LLM_REQUESTS = int(os.getenv("CITY_LLM_MAX_CONCURRENT_REQUESTS", "3"))
if not 1 <= _MAX_CONCURRENT_LLM_REQUESTS <= 32:
    raise ValueError("CITY_LLM_MAX_CONCURRENT_REQUESTS must be between 1 and 32.")
_LLM_REQUEST_SLOTS = BoundedSemaphore(_MAX_CONCURRENT_LLM_REQUESTS)


class QueryUsageLedger:
    """Thread-safe LongCat usage totals for one API query and its branch workers."""

    def __init__(self):
        self._lock = Lock()
        self._requests = 0
        self._usage_responses = 0
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._total_tokens = 0

    def record_request(self):
        with self._lock:
            self._requests += 1

    def record_usage(self, usage):
        if not isinstance(usage, dict):
            return
        prompt = usage.get("prompt_tokens")
        completion = usage.get("completion_tokens")
        total = usage.get("total_tokens")
        with self._lock:
            self._usage_responses += 1
            if isinstance(prompt, int):
                self._prompt_tokens += prompt
            if isinstance(completion, int):
                self._completion_tokens += completion
            if isinstance(total, int):
                self._total_tokens += total

    def snapshot(self):
        with self._lock:
            return {
                "provider": "longcat",
                "requests": self._requests,
                "usage_responses": self._usage_responses,
                "prompt_tokens": self._prompt_tokens,
                "completion_tokens": self._completion_tokens,
                "total_tokens": self._total_tokens,
            }


def current_query_id():
    return QUERY_ID.get()


def record_current_llm_request():
    ledger = QUERY_USAGE.get()
    if ledger is not None:
        ledger.record_request()


def record_current_llm_usage(usage):
    ledger = QUERY_USAGE.get()
    if ledger is not None:
        ledger.record_usage(usage)


def _invoke_under_limit(call):
    queued_at = perf_counter()
    with _LLM_REQUEST_SLOTS:
        queue_seconds = perf_counter() - queued_at
        started = perf_counter()
        try:
            result = call()
        except Exception as exc:
            logger.warning(
                "API LLM request failed (queue=%.1fs, call=%.1fs, max_concurrent=%d, error_type=%s, error=%s)",
                queue_seconds, perf_counter() - started, _MAX_CONCURRENT_LLM_REQUESTS,
                type(exc).__name__, str(exc)[:240],
            )
            raise
        else:
            logger.info(
                "API LLM request finished (queue=%.1fs, call=%.1fs, max_concurrent=%d)",
                queue_seconds, perf_counter() - started, _MAX_CONCURRENT_LLM_REQUESTS,
            )
            return result


def compact_prompt_evidence(llm, text, *, purpose, target_tokens, chunk_tokens=8000,
                            max_output_tokens=1536, relevance_compaction=False,
                            allow_empty=False):
    """Use the configured LLM to semantically compact prompt evidence.

    Inputs are split at paragraph/line boundaries into small, complete chunks;
    nothing is sliced off. If a compaction response hits its token limit, that
    source chunk is divided and compacted again. The caller must preserve the
    task instructions and add the compacted evidence back to its prompt.
    """
    if not isinstance(text, str):
        raise TypeError("Prompt evidence to compact must be text.")
    if target_tokens < 1 or chunk_tokens < 1:
        raise ValueError("Prompt compaction token budgets must be positive.")

    def split_complete(text_value, limit):
        return split_text_by_tokens(text_value, limit)

    def compact_one(source, depth=0):
        # Each semantic pass must make measurable progress. Without an explicit
        # per-chunk size target, the model can faithfully restate a chunk at
        # almost its original length and the outer loop will repeat that
        # failure until the full-prompt budget is exceeded.
        chunk_target_tokens = max(
            128,
            int(count_tokens(source) * (0.25 if relevance_compaction else 0.45)),
        )
        if relevance_compaction:
            request = (
                "You are compacting evidence for a real data-agent operation. "
                "This is semantic evidence selection and compaction, not an answer. "
                "Keep only facts that directly help answer the stated purpose. Do "
                "not retain a record merely because it is nearby or came from the "
                "same source. For comparisons, keep the winning candidate and the "
                "comparison facts needed to justify why it wins. Preserve exact "
                "retained names, identifiers, source/file names, values, units, and "
                "uncertainty. Never invent facts or alter numbers. Write dense "
                "fact lines (entity | field=value | source), with no headings, "
                "preamble, explanation, repeated task text, or prose. "
                f"The compacted result MUST be at most {chunk_target_tokens} LongCat tokens "
                f"(input: {count_tokens(source)} LongCat tokens). Return only the compacted facts.\n"
            )
        else:
            request = (
                "You are compacting evidence for a real data-agent operation. "
                "This is semantic compaction, not an answer. Preserve the meaning, "
                "the facts needed for the stated purpose, relevant entity names, "
                "source/file identifiers, relevant field names, exact retained "
                "values, measurements, units, counts, relationships, and stated "
                "uncertainty. Remove repetition and details irrelevant to that "
                "purpose; do not preserve irrelevant records just because they "
                "appear in the source chunk. Never invent facts or change numbers. "
                f"The compacted result MUST be at most {chunk_target_tokens} LongCat tokens "
                f"(the input chunk is {count_tokens(source)} LongCat tokens). If that cannot be "
                "achieved without losing relevant evidence, retain the relevant "
                "evidence and let the caller retry with smaller chunks. Return only "
                "the compacted evidence.\n"
            )
        request += f"Purpose: {purpose}\nEvidence chunk:\n{source}"
        # Compaction is a bounded evidence-transformation task, not a planning
        # or answer-generation task. Explicitly disable provider reasoning so
        # a short summary request does not spend a large hidden reasoning
        # budget before returning the compacted evidence.
        model = str(getattr(llm, "model_name", "")).lower()
        base = str(
            getattr(llm, "openai_api_base", None)
            or getattr(llm, "base_url", None)
            or os.getenv("LONGCAT_BASE_URL", "")
        ).lower()
        extra = getattr(llm, "extra_body", None) or {}
        if "longcat.ai" in base and model.startswith("longcat"):
            bind = getattr(llm, "bind", None)
            if not callable(bind):
                raise TypeError("LongCat semantic compaction requires a bindable API client.")
            compact_llm = bind(
                extra_body={**extra, "thinking": {"type": "disabled"}}
            )
            response = _invoke_under_limit(
                lambda: compact_llm.invoke(request, max_tokens=max_output_tokens)
            )
        else:
            response = invoke_llm(llm, request, max_tokens=max_output_tokens)
        compacted = response.content.strip() if hasattr(response, "content") else str(response).strip()
        metadata = getattr(response, "response_metadata", {}) or {}
        usage = metadata.get("token_usage") or getattr(response, "usage_metadata", {}) or {}
        if isinstance(usage, dict):
            prompt_tokens = usage.get("prompt_tokens", usage.get("input_tokens"))
            completion_tokens = usage.get("completion_tokens", usage.get("output_tokens"))
            total_tokens = usage.get("total_tokens")
        else:
            prompt_tokens = completion_tokens = total_tokens = None
        logger.info(
            "LLM evidence compaction call input_tokens=%d target_tokens=%d output_tokens=%d prompt_tokens=%s completion_tokens=%s total_tokens=%s",
            count_tokens(source), chunk_target_tokens, count_tokens(compacted), prompt_tokens,
            completion_tokens, total_tokens,
        )
        if compacted == "[[NO_RELEVANT_EVIDENCE]]":
            return "" if allow_empty else source
        if metadata.get("finish_reason") == "length" or not compacted:
            if depth >= 8 or count_tokens(source) <= 1:
                raise RuntimeError("LLM evidence compaction could not return a complete result.")
            halves = split_complete(source, max(1, count_tokens(source) // 2))
            return "\n".join(compact_one(part, depth + 1) for part in halves)
        return compacted

    current = text
    for pass_number in range(1, 9):
        input_tokens = count_tokens(current)
        chunks = split_complete(current, chunk_tokens)
        compacted_chunks = [compact_one(chunk) for chunk in chunks]
        current = "\n".join(compacted_chunks)
        logger.info(
            "LLM evidence compaction pass=%d input_tokens=%d output_tokens=%d target_tokens=%d chunks=%d",
            pass_number, input_tokens, count_tokens(current), target_tokens, len(chunks),
        )
        if count_tokens(current) <= target_tokens:
            return current
        # Later passes summarize prior LLM summaries. They remain complete
        # evidence chunks; no evidence is clipped to meet the token budget.
        if relevance_compaction:
            chunk_tokens = max(4_000, min(chunk_tokens // 2, max(4_000, target_tokens)))
        else:
            chunk_tokens = max(500, min(chunk_tokens // 2, max(1000, target_tokens // 3)))
    if count_tokens(current) > target_tokens:
        raise RuntimeError(
            f"LLM evidence compaction remained {count_tokens(current)} tokens; "
            f"the required budget is {target_tokens} tokens."
        )
    return current


def invoke_llm(llm, prompt, **invoke_kwargs):
    """Invoke the request's mode without mutating the shared client."""
    thinking_policy = invoke_kwargs.pop("_thinking_policy", "disabled")
    if thinking_policy not in {"enabled", "disabled"}:
        raise ValueError("Invalid request-scoped thinking policy.")
    prompt_text = prompt if isinstance(prompt, str) else None
    if prompt_text is None and callable(getattr(prompt, "to_string", None)):
        prompt_text = prompt.to_string()
    if prompt_text is not None:
        # Final request-wide check catches large prompts from any caller, even
        # when local evidence builders each stayed within their own budgets.
        # The bundled LongCat tokenizer estimates request-body tokens before
        # sending. The HTTP hook applies the same tokenizer to the exact JSON
        # body and adds the configured chat-envelope reserve.
        request_payload = {
            "messages": [{"role": "user", "content": prompt_text}],
            **invoke_kwargs,
        }
        estimated_wire_tokens = count_payload_tokens(
            request_payload, envelope_tokens=256,
        )
        if estimated_wire_tokens >= int(os.getenv("CITY_LONGCAT_AUTO_COMPACT_THRESHOLD_TOKENS", "44000")):
            # Keep the task framing available to every evidence chunk. Without
            # this context, later chunks can only preserve their contents
            # verbatim because they cannot tell which records answer the task.
            # Keep the beginning and ending of the prompt verbatim so system
            # instructions/schema and the actual user task cannot be lost.
            # Only the middle evidence is summarized by the model.
            preserved_head, evidence_text, preserved_tail = split_around_tokens(prompt_text, 2_000)
            evidence_budget = 18_000 - count_tokens(preserved_head) - count_tokens(preserved_tail) - 100
            if evidence_budget < 1:
                raise RuntimeError("No budget remains for semantically compacted evidence.")
            # The complete task framing remains intact in the final prompt.
            # For chunk relevance decisions, include only short excerpts here:
            # repeating several thousand tokens in every chunk multiplies
            # provider input tokens without adding evidence.
            context_hint = (
                "Task/instructions excerpt: "
                + prefix_by_tokens(preserved_head, 400)
                + "\nQuestion/constraints excerpt: "
                + suffix_by_tokens(preserved_tail, 800)
            )
            compacted_prompt = compact_prompt_evidence(
                llm,
                evidence_text,
                purpose=(
                    "Semantically compact evidence for the task. Preserve facts, identifiers, measurements, "
                    "source names, and limitations needed to answer, along with any required output constraints. "
                    "From the evidence, "
                    "retain only facts, entities, identifiers, values, units, sources, and limitations relevant to "
                    "that task; preserve exact details for retained evidence. Remove irrelevant records and fields, "
                    "not only repeated wording. Never invent facts or change retained values. Do not repeat the task "
                    "context in your output. Use this short context only to judge relevance:\n"
                    f"{context_hint}"
                ),
                target_tokens=evidence_budget,
                chunk_tokens=24_000,
                max_output_tokens=4096,
                relevance_compaction=True,
                allow_empty=True,
            )
            compacted_prompt = (
                preserved_head
                + "\n[Semantically compacted relevant evidence]\n"
                + compacted_prompt
                + "\n"
                + preserved_tail
            )
            prompt = compacted_prompt
            estimated_wire_tokens = count_payload_tokens(
                {"messages": [{"role": "user", "content": compacted_prompt}], **invoke_kwargs},
                envelope_tokens=256,
            )
            logger.info(
                "LLM prompt semantically compacted before provider call: input_tokens=%d output_tokens=%d preserved_context_tokens=%d estimated_wire_tokens=%d",
                count_tokens(prompt_text), count_tokens(compacted_prompt),
                count_tokens(preserved_head) + count_tokens(preserved_tail), estimated_wire_tokens,
            )
            if estimated_wire_tokens >= int(os.getenv("CITY_LONGCAT_POST_COMPACTION_MAX_TOKENS", "46000")):
                raise RuntimeError(
                    "Prompt remains above the LongCat token budget after LLM compaction; "
                    "request was not sent."
                )
    if QUERY_MODE.get() == "fast":
        model = str(getattr(llm, "model_name", "")).lower()
        base = str(getattr(llm, "openai_api_base", None) or getattr(llm, "base_url", None) or
                   os.getenv("LONGCAT_BASE_URL", "")).lower()
        extra = getattr(llm, "extra_body", None) or {}
        if ("longcat.chat" in base or "longcat.ai" in base) and model.startswith("longcat"):
            bind = getattr(llm, "bind", None)
            if not callable(bind):
                raise TypeError("LongCat fast mode requires a bindable API client.")
            return _invoke_under_limit(
                lambda: bind(extra_body={**extra, "thinking": {"type": thinking_policy}}).invoke(
                    prompt, **invoke_kwargs
                )
            )
        if model.startswith("mimo") and "xiaomimimo.com" in base and not (isinstance(extra, dict) and "thinking" in extra):
            bind = getattr(llm, "bind", None)
            if callable(bind):
                return _invoke_under_limit(
                    lambda: bind(extra_body={**extra, "thinking": {"type": "disabled"}}).invoke(
                        prompt, **invoke_kwargs
                    )
                )
    return _invoke_under_limit(lambda: llm.invoke(prompt, **invoke_kwargs))

