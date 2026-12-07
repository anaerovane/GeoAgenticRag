from api_support import run_endpoint
"""HTTP inference adapter for the retained MapQA DPR checkpoints."""
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import HTTPException

from api_support import Request, rows, service, setting

app = service("DPR", "DPR_ENCODER_DIR")

CHECKPOINTS = {
    # The file-to-role mapping is verified against the original run's SHA-256 manifest.
    "bert": {
        "question": "model__b7fa0e80d1.safetensors",
        "passage": "model__746315e1d0.safetensors",
        "config": "config__3c74c85c02.json",
    },
    "geolm": {
        "question": "model.safetensors",
        "passage": "model__629a709752.safetensors",
        "config": "config.json",
    },
}


class DPRRequest(Request):
    encoder: Literal["bert", "geolm"] = "bert"


@lru_cache(maxsize=2)
def load(directory: str, variant: str):
    import torch
    from safetensors.torch import load_file
    from transformers import BertConfig, BertModel, BertTokenizerFast

    root = Path(directory)
    if variant not in CHECKPOINTS:
        raise ValueError(f"Unsupported DPR encoder {variant!r}.")
    files = CHECKPOINTS[variant]
    config = BertConfig.from_json_file(root / files["config"])
    tokenizer = BertTokenizerFast(tokenizer_file=str(root / "tokenizer.json"), do_lower_case=False)
    requested_device = __import__("os").getenv("DPR_DEVICE", "auto")
    if requested_device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(requested_device)
    models = []
    for role in ("question", "passage"):
        model = BertModel(config)
        weights = load_file(str(root / files[role]), device="cpu")
        # The 2026 training artifacts retain Transformers' older gamma/beta names.
        weights = {key[:-5] + "weight" if key.endswith(".gamma") else
                   key[:-4] + "bias" if key.endswith(".beta") else key: value
                   for key, value in weights.items()}
        model.load_state_dict(weights, strict=True)
        del weights
        model.to(device).eval()
        models.append(model)
    return tokenizer, models, device


def embed(model, tokenizer, texts, device, batch_size=128, max_length=64):
    import torch
    import torch.nn.functional as F

    vectors = []
    input_tokens = 0
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            encoded = tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                                max_length=max_length, return_tensors="pt")
            input_tokens += int(encoded["attention_mask"].sum())
            encoded = {key: value.to(device) for key, value in encoded.items()}
            vectors.append(F.normalize(model(**encoded).last_hidden_state[:, 0].float(), dim=1).cpu())
    result = torch.cat(vectors) if vectors else torch.empty((0, model.config.hidden_size))
    return result, input_tokens


@run_endpoint(app, "DPR")
def run(request: DPRRequest):
    root = setting("DPR_ENCODER_DIR")
    records, ref = rows(request)
    if not records:
        return {"source_ref": ref, "encoder": request.encoder, "candidates": []}
    if any(request.text_field not in row for row in records):
        raise HTTPException(422, f"Every record must contain {request.text_field!r}.")
    try:
        tokenizer, models, device = load(root, request.encoder)
        query, query_tokens = embed(models[0], tokenizer, [request.question], device)
        passages, passage_tokens = embed(models[1], tokenizer,
                         [str(row[request.text_field] or "") for row in records], device)
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(503, f"Could not load or run the configured {request.encoder} DPR checkpoint.") from exc
    scores = (passages @ query.T).flatten()
    indices = scores.argsort(descending=True)[:request.top_k].tolist()
    return {"source_ref": ref, "encoder": request.encoder, "device": str(device),
            "encoder_input_tokens": {"query": query_tokens, "passages": passage_tokens},
            "candidates": [{"row": records[i], "score": float(scores[i])} for i in indices]}
