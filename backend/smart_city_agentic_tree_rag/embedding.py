"""Strict embedding service for the explicitly configured BGE/CLIP models."""
from __future__ import annotations

import logging
import os
from pathlib import Path
from threading import Lock
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class EmbeddingService:
    """统一的 Embedding 服务封装"""

    def __init__(self, method: str = "bge", **kwargs):
        self.method = method
        self._service = None
        self._kwargs = kwargs
        self._clip_model = None
        self._clip_processor = None
        self._clip_device = None

    @property
    def service(self):
        if self._service is None:
            self._service = self._load_service()
        return self._service

    def _load_service(self):
        """Load only the configured BGE implementation; provider errors are fatal."""
        if self.method != "bge":
            raise ValueError(f"Unsupported embedding method {self.method!r}; configure 'bge'.")
        from sentence_transformers import SentenceTransformer
        model_name = os.getenv("CITY_TEXT_EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
        device = os.getenv("CITY_TEXT_EMBEDDING_DEVICE") or None
        if device not in {None, "cpu", "cuda"}:
            raise ValueError("CITY_TEXT_EMBEDDING_DEVICE must be cpu or cuda when set.")
        if device == "cuda":
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("Text embedding was configured for CUDA, but CUDA is unavailable.")
        model = SentenceTransformer(model_name, device=device)
        dim = model.get_sentence_embedding_dimension()
        if not dim:
            raise RuntimeError(f"Embedding model {model_name} reported no vector dimension.")
        logger.info("Embedding: configured BGE model loaded (%s, dim=%s)", model_name, dim)
        return _STWrapper(model, dim)

    def encode(self, texts: list[str]) -> np.ndarray:
        svc = self.service
        if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Embedding input must contain non-empty text strings.")
        vectors = svc.encode(texts).astype(np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(texts) or not np.isfinite(vectors).all():
            raise RuntimeError("Configured embedding provider returned invalid vectors.")
        return vectors

    def encode_one(self, text: str) -> np.ndarray:
        result = self.encode([text])
        return result[0]

    def encode_clip_text(self, text: str) -> np.ndarray:
        """Encode text in the same CLIP space used for image nodes."""
        self._ensure_clip()
        import torch
        tokens = self._clip_processor.tokenizer(text, truncation=False, add_special_tokens=True)
        if len(tokens["input_ids"]) > 77:
            raise ValueError(
                f"CLIP text input has {len(tokens['input_ids'])} tokens; configured model limit is 77."
            )
        inputs = self._clip_processor(text=[text], return_tensors="pt", padding=True,
                                      truncation=False)
        inputs = {key: value.to(self._clip_device) for key, value in inputs.items()}
        with torch.inference_mode():
            output = self._clip_model.get_text_features(**inputs)
        vector = self._clip_projected_features(output, "text")[0]
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm == 0:
            raise RuntimeError("Configured CLIP text encoder returned a zero or invalid vector.")
        return (vector / norm).astype(np.float32)

    def encode_image(self, image_path: str | Path) -> np.ndarray:
        """Encode an image in the shared CLIP text-image space."""
        self._ensure_clip()
        from PIL import Image
        import torch
        with Image.open(image_path) as source:
            image = source.convert("RGB")
            inputs = self._clip_processor(images=image, return_tensors="pt")
        inputs = {key: value.to(self._clip_device) for key, value in inputs.items()}
        with torch.inference_mode():
            output = self._clip_model.get_image_features(**inputs)
        vector = self._clip_projected_features(output, "image")[0]
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm == 0:
            raise RuntimeError("Configured CLIP image encoder returned a zero or invalid vector.")
        return (vector / norm).astype(np.float32)

    @staticmethod
    def _clip_projected_features(output, modality: str) -> np.ndarray:
        """Read the projected CLIP vectors from the configured Transformers API."""
        projected = getattr(output, "pooler_output", None)
        if projected is None:
            raise RuntimeError(
                f"Configured CLIP {modality} encoder did not return pooler_output."
            )
        values = projected.float().cpu().numpy()
        if values.ndim != 2 or values.shape[0] != 1 or values.shape[1] != 512:
            raise RuntimeError(
                f"Configured CLIP {modality} encoder returned shape {values.shape}; expected (1, 512)."
            )
        return values

    def _ensure_clip(self):
        if self._clip_model is not None:
            return
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor
        except ImportError as exc:
            raise RuntimeError(
                "Image-text embeddings require torch, transformers and Pillow."
            ) from exc
        model_name = os.getenv("CITY_CLIP_MODEL", "openai/clip-vit-base-patch32")
        device_name = os.getenv("CITY_CLIP_DEVICE", "cpu")
        if device_name not in {"cpu", "cuda"}:
            raise ValueError("CITY_CLIP_DEVICE must explicitly be 'cpu' or 'cuda'.")
        if device_name == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CLIP was configured for CUDA, but CUDA is unavailable.")
        self._clip_processor = CLIPProcessor.from_pretrained(model_name)
        self._clip_model = CLIPModel.from_pretrained(model_name).eval().to(device_name)
        self._clip_device = torch.device(device_name)
        logger.info("CLIP text-image embedding ready: %s on %s", model_name, device_name)

    @property
    def dim(self) -> int:
        return self.service.dim


class _STWrapper:
    """sentence-transformers 包装器"""

    def __init__(self, model, dim: int):
        self._model = model
        self._dim = dim
        # Hugging Face fast tokenizers mutate truncation/padding state during
        # encode. Sharing one SentenceTransformer across concurrent tree
        # branches otherwise raises RuntimeError("Already borrowed").
        self._encode_lock = Lock()

    def encode(self, texts: list[str]) -> np.ndarray:
        with self._encode_lock:
            max_length = int(self._model.max_seq_length)
            for index, text in enumerate(texts):
                tokenized = self._model.tokenizer(text, add_special_tokens=True, truncation=False)
                if len(tokenized["input_ids"]) > max_length:
                    raise ValueError(
                        f"BGE input {index} has {len(tokenized['input_ids'])} tokens; "
                        f"configured model limit is {max_length}."
                    )
            return self._model.encode(
                texts,
                batch_size=32,
                show_progress_bar=False,
                normalize_embeddings=True,
            ).astype(np.float32)

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]

    @property
    def dim(self) -> int:
        return self._dim


def get_embedding_service(method: str = "bge", **kwargs) -> EmbeddingService:
    """工厂函数"""
    return EmbeddingService(method=method, **kwargs)

