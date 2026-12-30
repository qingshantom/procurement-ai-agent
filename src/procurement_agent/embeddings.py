"""Embedding abstraction and local ONNX FastEmbedder implementation."""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"
DEFAULT_EMBEDDING_DIM = 512
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "fastembed"


@runtime_checkable
class Embedder(Protocol):
    """Unified text embedding contract (decouples retrieval from concrete providers)."""

    @property
    def model_name(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedder:
    """Local CPU ONNX embedder backed by fastembed (zero API cost, offline-reproducible)."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        *,
        dimension: int = DEFAULT_EMBEDDING_DIM,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        _model: Any | None = None,
    ) -> None:
        self._model_name = model_name
        self._dimension = dimension
        self._cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
        self._local_files_only = local_files_only
        self._model: Any | None = _model

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def _get_model(self) -> Any:
        if self._model is None:
            # Avoid Xet CAS stalls on some domestic networks and Windows symlink warnings.
            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            from fastembed import TextEmbedding

            self._model = TextEmbedding(
                model_name=self._model_name,
                cache_dir=str(self._cache_dir),
                local_files_only=self._local_files_only,
            )
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        cleaned = [t.strip() for t in texts]
        if any(not t for t in cleaned):
            raise ValueError("Document texts to embed must not be empty or whitespace-only.")
        model = self._get_model()
        vectors = list(model.embed(cleaned))
        result = [vec.tolist() if hasattr(vec, "tolist") else list(vec) for vec in vectors]
        if result and len(result[0]) != self._dimension:
            self._dimension = len(result[0])
        return result

    def embed_query(self, text: str) -> list[float]:
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Query text to embed must not be empty or whitespace-only.")
        return self.embed_documents([cleaned])[0]


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length non-zero vectors."""
    if len(vec_a) != len(vec_b):
        raise ValueError(f"Vector length mismatch: {len(vec_a)} != {len(vec_b)}")
    if not vec_a:
        raise ValueError("Vectors must not be empty.")
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        raise ValueError("Cosine similarity is undefined for zero-norm vectors.")
    return dot / (norm_a * norm_b)
