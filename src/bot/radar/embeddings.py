"""Embedding backends for semantic deduplication and interest ranking."""

from __future__ import annotations

import hashlib
import re
from typing import Literal, Protocol

import numpy as np

EmbedderBackend = Literal["auto", "fastembed", "hash"]
_TOKEN_RE = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    """Protocol returning L2-normalized embedding vectors of shape (N, D)."""

    backend_name: str

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Encode a list of texts into L2-normalized float32 embeddings."""


class HashNgramEmbedder:
    """Zero-download NumPy hashing embedder (word + char 3-gram features)."""

    backend_name = "hash"

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = _TOKEN_RE.findall(text.lower())
            if not tokens:
                continue
            for tok in tokens:
                self._accumulate(matrix[row_idx], f"w:{tok}", weight=1.5)
                if len(tok) >= 3:
                    for i in range(len(tok) - 2):
                        self._accumulate(matrix[row_idx], f"c:{tok[i:i + 3]}", weight=0.45)

        return _l2_normalize(matrix)

    def _accumulate(self, row: np.ndarray, feature: str, *, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        idx = val % self.dim
        sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
        row[idx] += sign * weight


class FastEmbedder:
    """Semantic ONNX embedder backed by fastembed (default BAAI/bge-small-en-v1.5)."""

    backend_name = "fastembed"

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        cache_dir: str | None = "models/fastembed",
    ) -> None:
        from fastembed import TextEmbedding  # type: ignore[import-not-found]

        self._model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        vectors = list(self._model.embed(texts))
        arr = np.asarray(vectors, dtype=np.float32)
        return _l2_normalize(arr)


def create_embedder(backend: EmbedderBackend = "auto") -> Embedder:
    """Create requested embedder, falling back to HashNgramEmbedder if fastembed is absent."""
    if backend == "hash":
        return HashNgramEmbedder()
    if backend == "fastembed":
        return FastEmbedder()

    try:
        import fastembed  # noqa: F401
    except ImportError:
        return HashNgramEmbedder()
    return FastEmbedder()


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return (arr / safe_norms).astype(np.float32)
