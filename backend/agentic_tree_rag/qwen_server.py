"""Minimal OpenAI-compatible CPU inference server for Qwen3.5-0.8B."""

from __future__ import annotations

import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from transformers import AutoModelForMultimodalLM, AutoTokenizer


MODEL_PATH = os.getenv("QWEN_MODEL_PATH", str(Path(__file__).resolve().parents[1] / "models" / "Qwen3.5-0.8B"))
HOST = os.getenv("QWEN_HOST", "127.0.0.1")
PORT = int(os.getenv("QWEN_PORT", "8001"))
torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
print(f"Loading Qwen model from {MODEL_PATH} on CPU...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForMultimodalLM.from_pretrained(
    MODEL_PATH, torch_dtype=torch.float32, low_cpu_mem_usage=True, trust_remote_code=True
).eval()
print("Qwen model loaded.", flush=True)


class Handler(BaseHTTPRequestHandler):
    def _json(self, status: int, body: dict) -> None:
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:
        if self.path in ("/health", "/v1/models"):
            self._json(200, {"status": "ok", "data": [{"id": "Qwen/Qwen3.5-0.8B"}]})
        else:
            self._json(404, {"error": "not_found"})

    def do_POST(self) -> None:
        if self.path.rstrip("/") != "/v1/chat/completions":
            self._json(404, {"error": "not_found"})
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            messages = body.get("messages", [])
            prompt = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False,
            )
            inputs = tokenizer(prompt, return_tensors="pt")
            started = time.perf_counter()
            with torch.inference_mode():
                output = model.generate(
                    **inputs, max_new_tokens=int(body.get("max_tokens", 256)),
                    do_sample=float(body.get("temperature", 0)) > 0,
                    temperature=max(float(body.get("temperature", 0.7)), 0.01),
                )
            input_length = inputs["input_ids"].shape[-1]
            text = tokenizer.decode(output[0][input_length:], skip_special_tokens=True)
            elapsed = time.perf_counter() - started
            self._json(200, {
                "id": "qwen-local", "object": "chat.completion", "created": int(time.time()),
                "model": "Qwen/Qwen3.5-0.8B",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": input_length,
                          "completion_tokens": int(output.shape[-1] - input_length),
                          "elapsed_seconds": round(elapsed, 3)},
            })
        except Exception as exc:
            self._json(500, {"error": {"message": str(exc), "type": type(exc).__name__}})

    def log_message(self, fmt: str, *args: object) -> None:
        print(f"{self.address_string()} - {fmt % args}", flush=True)


print(f"Serving Qwen at http://{HOST}:{PORT}/v1", flush=True)
ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
