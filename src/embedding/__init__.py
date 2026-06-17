"""
Embedding Module — Local Model Loading (No API Keys Needed)
=============================================================
All models loaded via sentence-transformers from HuggingFace.
First run downloads the model (~2-3GB each), then runs locally.

Models:
  - BGE-M3   (BAAI/bge-m3)                   1024d, multilingual
  - GTE      (Alibaba-NLP/gte-Qwen2-1.5B-instruct)  1536d, Chinese-optimized
  - Jina v3  (jinaai/jina-embeddings-v3)      1024d, multilingual
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import numpy as np
from loguru import logger

from src.ingestion import Chunk
from src.utils import has_gpu


# ── Data Models ──────────────────────────────────────────────


@dataclass
class EmbeddingResult:
    """Result of an embedding operation."""

    model_name: str
    dimension: int
    vectors: np.ndarray
    texts: list[str]
    elapsed_seconds: float = 0.0


# ── Base Class ─────────────────────────────────────────────────


class BaseEmbedding(ABC):
    """Unified embedding interface."""

    def __init__(self, model_name: str, dimension: int):
        self.model_name = model_name
        self.dimension = dimension

    @abstractmethod
    def embed(self, texts: list[str]) -> EmbeddingResult:
        """Embed a list of texts, returning normalized vectors."""

    def embed_chunks(self, chunks: list[Chunk]) -> tuple[np.ndarray, list[str]]:
        """Embed chunks and return vectors + chunk IDs."""
        texts = [chunk.text for chunk in chunks]
        result = self.embed(texts)
        ids = [chunk.id for chunk in chunks]
        return result.vectors, ids

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string."""
        result = self.embed([query])
        return result.vectors[0]


# ── Local Embedding Base ──────────────────────────────────────


class LocalSentenceEmbedding(BaseEmbedding):
    """
    Load a sentence-transformers model from HuggingFace locally.

    Model is downloaded on first use, cached in ~/.cache/huggingface/.
    GPU auto-detected; falls back to CPU if no GPU available.
    """

    def __init__(
        self,
        hf_model_id: str,
        model_name: str,
        dimension: int,
        trust_remote_code: bool = False,
        batch_size: int = 32,
    ):
        from sentence_transformers import SentenceTransformer

        self.hf_model_id = hf_model_id
        self._batch_size = batch_size

        device = "cuda" if has_gpu() else "cpu"
        logger.info(f"Loading {model_name} ({hf_model_id}) on {device}...")

        # fp16 to save VRAM (especially important for GTE-1.5B on 8GB GPU)
        model_kwargs = {}
        if device == "cuda":
            try:
                import torch
                model_kwargs["dtype"] = torch.float16
            except ImportError:
                pass

        self._model = SentenceTransformer(
            hf_model_id,
            trust_remote_code=trust_remote_code,
            device=device,
            model_kwargs=model_kwargs,
        )

        try:
            actual_dim = self._model.get_embedding_dimension()
        except AttributeError:
            actual_dim = self._model.get_sentence_embedding_dimension()
        if actual_dim != dimension:
            logger.warning(
                f"Dimension mismatch: expected {dimension}, got {actual_dim}"
            )
            dimension = actual_dim

        super().__init__(model_name=model_name, dimension=dimension)
        logger.info(f"  {model_name} ready — {dimension}d")

    def embed(self, texts: list[str]) -> EmbeddingResult:
        t0 = time.time()
        vectors = self._model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 50,
            batch_size=self._batch_size,
        )
        elapsed = time.time() - t0

        logger.info(
            f"[{self.model_name}] {len(texts)} texts → {self.dimension}d "
            f"in {elapsed:.1f}s ({len(texts) / elapsed:.0f} texts/s)"
        )

        return EmbeddingResult(
            model_name=self.model_name,
            dimension=self.dimension,
            vectors=np.array(vectors, dtype=np.float32),
            texts=texts,
            elapsed_seconds=elapsed,
        )


# ── BGE-M3 ────────────────────────────────────────────────────


class BGEM3Embedding(LocalSentenceEmbedding):
    """BGE-M3 by BAAI — 1024-dim multilingual, strong Chinese support."""

    def __init__(self):
        super().__init__(
            hf_model_id="BAAI/bge-m3",
            model_name="bge-m3",
            dimension=1024,
            trust_remote_code=False,
        )


# ── GTE ───────────────────────────────────────────────────────


class GTEEmbedding(LocalSentenceEmbedding):
    """GTE-Qwen2-1.5B by Alibaba — 1536-dim, Chinese-optimized."""

    def __init__(self):
        super().__init__(
            hf_model_id="Alibaba-NLP/gte-Qwen2-1.5B-instruct",
            model_name="gte",
            dimension=1536,
            trust_remote_code=True,
        )

    def embed(self, texts: list[str]) -> EmbeddingResult:
        # GTE-Qwen2 needs a prompt prefix for best results
        prefixed = [f"query: {t}" for t in texts]
        return super().embed(prefixed)


# ── Jina Embeddings v3 ────────────────────────────────────────


class JinaLocalEmbedding(LocalSentenceEmbedding):
    """Jina Embeddings v3 — 1024-dim multilingual, task-specific prefixes."""

    def __init__(self):
        super().__init__(
            hf_model_id="jinaai/jina-embeddings-v3",
            model_name="jina-embeddings-v3",
            dimension=1024,
            trust_remote_code=True,
        )


# ── Custom Embedding (for user-registered models) ──────────────


class CustomLocalEmbedding(LocalSentenceEmbedding):
    """A LocalSentenceEmbedding constructed entirely from user-provided parameters.

    Enables dynamic model registration without writing new Python classes.
    """

    def __init__(
        self,
        model_name: str,
        hf_model_id: str,
        dimension: int,
        trust_remote_code: bool = False,
        batch_size: int = 32,
    ):
        super().__init__(
            hf_model_id=hf_model_id,
            model_name=model_name,
            dimension=dimension,
            trust_remote_code=trust_remote_code,
            batch_size=batch_size,
        )


# ── Registry & Factory ────────────────────────────────────────


# Maps short names → classes (lazy-loaded on first use)
EMBEDDING_REGISTRY: dict[str, type[BaseEmbedding]] = {
    "bge-m3": BGEM3Embedding,
    "gte": GTEEmbedding,
    "jina-embeddings-v3": JinaLocalEmbedding,
}

# Cache: loaded model instances (avoid reloading the same model)
_embedding_cache: dict[str, BaseEmbedding] = {}


def create_embedding(model_name: str | None = None) -> BaseEmbedding:
    """
    Factory: create/get a locally-loaded embedding model.

    Models are cached in memory — calling create_embedding("bge-m3")
    twice returns the same instance.

    Usage:
        emb = create_embedding("bge-m3")
        result = emb.embed(["hello world", "你好世界"])
    """
    from src.config import get_settings

    settings = get_settings()
    model_name = model_name or settings.default_embedding_model

    if model_name not in EMBEDDING_REGISTRY:
        available = list(EMBEDDING_REGISTRY.keys())
        raise ValueError(
            f"Unknown embedding model '{model_name}'. Available: {available}"
        )

    if model_name in _embedding_cache:
        return _embedding_cache[model_name]

    cls = EMBEDDING_REGISTRY[model_name]
    instance = cls()
    _embedding_cache[model_name] = instance
    return instance


def list_embedding_models() -> list[str]:
    """List all available local embedding model names."""
    return list(EMBEDDING_REGISTRY.keys())


def clear_embedding_cache() -> None:
    """Release loaded models from memory."""
    global _embedding_cache
    _embedding_cache = {}
    import gc
    gc.collect()
    logger.info("Embedding cache cleared")


# ── Built-in model set (cannot be removed) ─────────────────────

_BUILTIN_MODELS: set[str] = {"bge-m3", "gte", "jina-embeddings-v3"}


# ── Dynamic Model Registry ─────────────────────────────────────


def register_model(
    model_name: str,
    hf_model_id: str,
    dimension: int,
    trust_remote_code: bool = False,
    batch_size: int = 32,
    persist: bool = True,
) -> dict:
    """Register a new embedding model at runtime.

    Args:
        model_name: Short name for the model (e.g. "e5-large")
        hf_model_id: HuggingFace model ID (e.g. "intfloat/e5-large")
        dimension: Embedding vector dimension
        trust_remote_code: Whether to trust remote code
        batch_size: Batch size for encoding
        persist: If True, save to config/models_registry.json

    Returns:
        dict with model metadata

    Raises:
        ValueError: If model_name already exists
    """
    if model_name in EMBEDDING_REGISTRY:
        raise ValueError(f"Model '{model_name}' is already registered")

    # Validate by attempting to load the model
    logger.info(f"Validating new model '{model_name}' from {hf_model_id}...")
    try:
        test_model = CustomLocalEmbedding(
            model_name=model_name,
            hf_model_id=hf_model_id,
            dimension=dimension,
            trust_remote_code=trust_remote_code,
            batch_size=batch_size,
        )
        # Quick smoke test
        _ = test_model.embed(["test"])
        logger.info(f"Model '{model_name}' validated successfully ({dimension}d)")
    except Exception as e:
        logger.error(f"Failed to load model '{model_name}': {e}")
        raise ValueError(f"Failed to load model '{model_name}': {e}") from e

    # Register the model
    from functools import partial

    EMBEDDING_REGISTRY[model_name] = partial(
        CustomLocalEmbedding,
        model_name=model_name,
        hf_model_id=hf_model_id,
        dimension=dimension,
        trust_remote_code=trust_remote_code,
        batch_size=batch_size,
    )

    # Persist to config
    if persist:
        _persist_custom_models()

    # Don't keep the test model in memory — only remove this specific model
    del test_model
    if model_name in _embedding_cache:
        del _embedding_cache[model_name]
    import gc
    gc.collect()

    return get_model_info(model_name)


def remove_model(model_name: str, persist: bool = True) -> None:
    """Remove a custom model from the registry.

    Built-in models (bge-m3, gte, jina-embeddings-v3) cannot be removed.

    Args:
        model_name: Name of the model to remove
        persist: If True, update config/models_registry.json

    Raises:
        ValueError: If model is built-in or not found
    """
    if model_name in _BUILTIN_MODELS:
        raise ValueError(
            f"Cannot remove built-in model '{model_name}'. "
            f"Built-in models: {sorted(_BUILTIN_MODELS)}"
        )

    if model_name not in EMBEDDING_REGISTRY:
        raise ValueError(f"Model '{model_name}' not found in registry")

    del EMBEDDING_REGISTRY[model_name]

    # Remove from cache if loaded
    if model_name in _embedding_cache:
        del _embedding_cache[model_name]

    if persist:
        _persist_custom_models()

    logger.info(f"Model '{model_name}' removed from registry")


def get_all_models() -> list[dict]:
    """Get detailed information about all registered models."""
    models = []
    for name in EMBEDDING_REGISTRY:
        models.append(get_model_info(name))
    # Sort: built-in first, then custom, alphabetical within each group
    models.sort(key=lambda m: (not m["builtin"], m["name"]))
    return models


def get_model_info(model_name: str) -> dict:
    """Get detailed info for a single model."""
    if model_name not in EMBEDDING_REGISTRY:
        raise ValueError(f"Model '{model_name}' not found")

    # Get dimension from YAML config for built-in models, or from the registry entry
    from src.config import get_yaml_config

    yaml_cfg = get_yaml_config()
    yaml_models = yaml_cfg.get("embedding", {}).get("models", {})

    is_builtin = model_name in _BUILTIN_MODELS

    if is_builtin and model_name in yaml_models:
        model_cfg = yaml_models[model_name]
        dimension = model_cfg.get("dimension", 1024)
        hf_model_id = model_cfg.get("hf_model_id", "")
    else:
        # For custom models, get info from the registry constructor
        entry = EMBEDDING_REGISTRY[model_name]
        # functools.partial stores kwargs
        if hasattr(entry, "keywords"):
            dimension = entry.keywords.get("dimension", 0)
            hf_model_id = entry.keywords.get("hf_model_id", "")
        else:
            # Built-in class — try to instantiate temporarily to get dim
            dimension = 0
            hf_model_id = ""

    return {
        "name": model_name,
        "dimension": dimension,
        "hf_model_id": hf_model_id,
        "builtin": is_builtin,
        "loaded": model_name in _embedding_cache,
    }


def _get_custom_models_config() -> dict:
    """Extract custom model definitions from EMBEDDING_REGISTRY."""
    custom = {}
    for name in EMBEDDING_REGISTRY:
        if name in _BUILTIN_MODELS:
            continue
        entry = EMBEDDING_REGISTRY[name]
        if hasattr(entry, "keywords"):
            kw = entry.keywords
            custom[name] = {
                "hf_model_id": kw.get("hf_model_id", ""),
                "dimension": kw.get("dimension", 1024),
                "trust_remote_code": kw.get("trust_remote_code", False),
                "batch_size": kw.get("batch_size", 32),
            }
    return custom


def _persist_custom_models() -> None:
    """Save custom models to config/models_registry.json."""
    import json
    from src.config import resolve_path

    registry_path = resolve_path("config/models_registry.json")
    registry_path.parent.mkdir(parents=True, exist_ok=True)

    custom = _get_custom_models_config()
    with open(registry_path, "w", encoding="utf-8") as f:
        json.dump(custom, f, ensure_ascii=False, indent=2)

    logger.info(f"Custom models saved: {list(custom.keys())}")


def load_custom_models() -> None:
    """Load custom models from config/models_registry.json on startup.

    Public API — replaces the former private _load_custom_models().
    """
    import json
    from src.config import resolve_path

    registry_path = resolve_path("config/models_registry.json")
    if not registry_path.exists():
        logger.info("No custom models registry found, skipping")
        return

    try:
        with open(registry_path, encoding="utf-8") as f:
            custom = json.load(f)
    except (json.JSONDecodeError, IOError) as e:
        logger.warning(f"Failed to load custom models registry: {e}")
        return

    from functools import partial

    loaded_count = 0
    for name, cfg in custom.items():
        if name in EMBEDDING_REGISTRY:
            logger.warning(f"Custom model '{name}' conflicts with existing, skipping")
            continue

        EMBEDDING_REGISTRY[name] = partial(
            CustomLocalEmbedding,
            model_name=name,
            hf_model_id=cfg.get("hf_model_id", ""),
            dimension=cfg.get("dimension", 1024),
            trust_remote_code=cfg.get("trust_remote_code", False),
            batch_size=cfg.get("batch_size", 32),
        )
        loaded_count += 1

    if loaded_count:
        logger.info(f"Loaded {loaded_count} custom model(s): {list(custom.keys())}")
    else:
        logger.info("No custom models to load")


# Keep backward-compatible alias
_load_custom_models = load_custom_models


# ── Helpers ───────────────────────────────────────────────────
# has_gpu() lives in src.utils to avoid duplication
