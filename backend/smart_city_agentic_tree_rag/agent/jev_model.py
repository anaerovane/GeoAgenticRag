"""Strict loader and deterministic generation wrapper for the frozen JEV 0.8B model."""
from __future__ import annotations

import os
import json
import threading
from types import SimpleNamespace
from typing import Any


class _MaskPaddedVocab:
    """Prevent unused lm_head padding IDs from bypassing constrained decoding."""

    def __init__(self, first_unused_id: int):
        self.first_unused_id = first_unused_id

    def __call__(self, input_ids, scores):
        if scores.shape[-1] > self.first_unused_id:
            scores[..., self.first_unused_id:] = float("-inf")
        return scores


class JEVModel:
    def __init__(self, model: Any, tokenizer: Any, device: Any, model_id: str):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.device = device
        self.model_id = model_id
        import xgrammar as xgr

        self._xgr = xgr
        tokenizer_info = xgr.TokenizerInfo.from_huggingface(
            tokenizer,
            vocab_size=int(getattr(self.model.config, "vocab_size", 0)) or None,
            stop_token_ids=tokenizer.eos_token_id,
        )
        self._grammar_compiler = xgr.GrammarCompiler(tokenizer_info)
        self._generation_lock = threading.RLock()

    @classmethod
    def from_pretrained(cls, model_id: str, device_name: str = "cpu") -> "JEVModel":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if device_name not in {"cpu", "cuda"}:
            raise ValueError("CITY_JEV_DEVICE must explicitly be 'cpu' or 'cuda'.")
        if device_name == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("JEV was configured for CUDA, but CUDA is unavailable.")
        device = torch.device(device_name)
        if device.type == "cpu":
            cpu_threads = max(1, min(
                os.cpu_count() or 1,
                int(os.getenv("CITY_JEV_CPU_THREADS", "4")),
            ))
            torch.set_num_threads(cpu_threads)
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        # Load the requested local Qwen checkpoint directly. Never attach an
        # unrelated task adapter or fall back to another model.
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
            local_files_only=True,
            low_cpu_mem_usage=False,
        )
        if bool(getattr(model.config, "tie_word_embeddings", False)):
            model.tie_weights()
            output_embeddings = model.get_output_embeddings()
            input_embeddings = model.get_input_embeddings()
            if (output_embeddings is not None and input_embeddings is not None
                    and output_embeddings.weight.is_meta
                    and not input_embeddings.weight.is_meta):
                # This checkpoint intentionally omits a duplicate lm_head
                # tensor because config.json declares tied token embeddings.
                output_embeddings.weight = input_embeddings.weight
        meta_parameters = [name for name, parameter in model.named_parameters() if parameter.is_meta]
        if meta_parameters:
            raise RuntimeError(
                "Configured local Qwen checkpoint contains unloaded meta parameters after weight tying: "
                + ", ".join(meta_parameters[:12])
            )
        model = model.to(device).eval()
        tokenizer = AutoTokenizer.from_pretrained(
            model_id, padding_side="left", local_files_only=True,
        )
        if tokenizer.pad_token is None:
            raise RuntimeError("Configured JEV tokenizer has no pad_token.")
        return cls(model, tokenizer, device, model_id)

    def generate_json(self, prompt: str, schema: dict, max_new_tokens: int = 384) -> str:
        import torch
        from xgrammar.contrib.hf import LogitsProcessor

        if not isinstance(schema, dict) or not schema:
            raise TypeError("JEV constrained generation requires a non-empty JSON schema.")
        schema_text = json.dumps(schema, ensure_ascii=False, sort_keys=True)
        try:
            grammar = self._grammar_compiler.compile_json_schema(
                schema_text, any_whitespace=False, separators=(",", ":"),
            )
        except Exception as exc:
            raise RuntimeError(f"XGrammar could not compile the JEV decision schema: {exc}") from exc

        encoded = self.tokenizer(prompt, return_tensors="pt", truncation=False)
        model_config = self.model.config
        text_config = getattr(model_config, "text_config", None)
        max_positions = int(
            getattr(model_config, "max_position_embeddings", 0)
            or getattr(text_config, "max_position_embeddings", 0)
        )
        if max_positions <= 0:
            raise RuntimeError("Configured JEV model does not declare max_position_embeddings.")
        if encoded["input_ids"].shape[1] + max_new_tokens > max_positions:
            raise ValueError(
                f"JEV decision input plus output budget exceeds model limit {max_positions}."
            )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with self._generation_lock, torch.inference_mode():
            output = self.model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                logits_processor=[
                    LogitsProcessor(grammar),
                    _MaskPaddedVocab(len(self.tokenizer)),
                ],
            )
        generated = output[0, encoded["input_ids"].shape[1]:]
        if generated.shape[0] >= max_new_tokens:
            partial = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
            raise RuntimeError(
                f"XGrammar-constrained JEV generation reached max_new_tokens={max_new_tokens} "
                f"before producing a complete decision object; partial output={partial[:500]!r}."
            )
        text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        try:
            payload = json.loads(text)
        except Exception as exc:
            raise ValueError(f"XGrammar-constrained JEV output was not valid JSON: {text!r}") from exc
        if not isinstance(payload, dict):
            raise TypeError("XGrammar-constrained JEV output must be a JSON object.")
        return text


class JEVVLLMModel:
    """Keep tokenizer/schema checks local while routing generation to vLLM."""

    def __init__(self, model_id: str, base_url: str | None = None, served_model: str | None = None):
        import urllib.request
        from transformers import AutoConfig, AutoTokenizer

        self.model_id = model_id
        self.base_url = (base_url or os.getenv("CITY_JEV_VLLM_URL", "http://127.0.0.1:8100")).rstrip("/")
        self.served_model = served_model or os.getenv("CITY_JEV_VLLM_MODEL", "jev")
        self.config = AutoConfig.from_pretrained(model_id, local_files_only=True)
        self.model = SimpleNamespace(config=self.config)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left", local_files_only=True)
        if self.tokenizer.pad_token is None:
            raise RuntimeError("Configured JEV tokenizer has no pad_token.")
        with urllib.request.urlopen(f"{self.base_url}/health", timeout=5) as response:
            if response.status != 200:
                raise RuntimeError(f"vLLM JEV health check failed: HTTP {response.status}.")

    def generate_json(self, prompt: str, schema: dict, max_new_tokens: int = 384) -> str:
        import urllib.request

        if not isinstance(schema, dict) or not schema:
            raise TypeError("JEV constrained generation requires a non-empty JSON schema.")
        output_budget = max(
            max_new_tokens, int(os.getenv("CITY_JEV_VLLM_MAX_TOKENS", "512"))
        )
        context_limit = int(getattr(self.config, "max_position_embeddings", 0))
        input_tokens = len(self.tokenizer(prompt, add_special_tokens=True)["input_ids"])
        if context_limit and input_tokens + output_budget > context_limit:
            raise ValueError(
                f"JEV decision input plus output budget exceeds model limit {context_limit}."
            )
        payload = {
            "model": self.served_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": output_budget,
            # Require the vLLM server to use xgrammar (or guidance) and disable
            # optional JSON whitespace so a small model cannot spend the output
            # budget repeating indentation between fixed decision fields.
            "structured_outputs": {"json": schema, "disable_any_whitespace": True},
        }
        request = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        timeout = float(os.getenv("CITY_JEV_VLLM_TIMEOUT", "180"))
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
        choices = result.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError("vLLM JEV returned no choices.")
        choice = choices[0]
        content = choice.get("message", {}).get("content")
        if choice.get("finish_reason") == "length":
            raise RuntimeError(
                f"vLLM JEV reached its output token limit before completing the decision JSON: {content!r}"
            )
        try:
            parsed = json.loads(content)
        except Exception as exc:
            raise ValueError(f"vLLM JEV returned invalid JSON: {content!r}") from exc
        if not isinstance(parsed, dict):
            raise TypeError("vLLM JEV output must be a JSON object.")
        return content


class JEVChatModel:
    """Expose the already loaded local JEV model through the chat invoke contract.

    Structured calls keep the caller's JSON schema and are grammar constrained.
    Plain text calls use a one-field JSON envelope and return its text field.
    This lets the local JEV checkpoint serve as the selected planner/tool model
    without silently falling back to a remote provider.
    """

    def __init__(self, model: JEVModel):
        if not isinstance(model, (JEVModel, JEVVLLMModel)):
            raise TypeError("JEVChatModel requires a loaded local or vLLM JEV model adapter.")
        self.model = model
        self.model_name = f"local-jev:{model.model_id}"
        self.base_url = None

    @staticmethod
    def _prompt_text(prompt: Any) -> str:
        if isinstance(prompt, str):
            return prompt
        to_string = getattr(prompt, "to_string", None)
        if callable(to_string):
            return str(to_string())
        return str(prompt)

    def invoke(self, prompt: Any, **kwargs: Any):
        from langchain_core.messages import AIMessage

        text = self._prompt_text(prompt)
        response_format = kwargs.get("response_format") or {}
        schema = None
        if isinstance(response_format, dict) and response_format.get("type") == "json_schema":
            schema = (response_format.get("json_schema") or {}).get("schema")
        structured = isinstance(schema, dict) and bool(schema)
        if not structured:
            schema = {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
                "additionalProperties": False,
            }

        requested = int(kwargs.get("max_tokens", 1024))
        config = getattr(self.model.model, "config", None)
        text_config = getattr(config, "text_config", None)
        context_limit = int(
            getattr(config, "max_position_embeddings", 0)
            or getattr(text_config, "max_position_embeddings", 0)
        )
        input_tokens = len(self.model.tokenizer(text, add_special_tokens=True)["input_ids"])
        available = context_limit - input_tokens - 32
        if available < 64:
            raise ValueError(
                f"Local JEV prompt uses {input_tokens} tokens and leaves fewer than 64 output tokens "
                f"in its {context_limit}-token context."
            )
        output_budget = min(requested, available, int(os.getenv("CITY_JEV_CHAT_MAX_NEW_TOKENS", "4096")))
        raw = self.model.generate_json(text, schema=schema, max_new_tokens=output_budget)
        if structured:
            content = raw
        else:
            payload = json.loads(raw)
            content = str(payload["text"])
        return AIMessage(
            content=content,
            response_metadata={"model_name": self.model_name, "finish_reason": "stop", "provider": "local-jev"},
        )

