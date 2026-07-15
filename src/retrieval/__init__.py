"""
Retrieval Module — FAISS Vector Store, Search & Reranker
===========================================================
Vector index management, similarity search, optional reranking.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
from loguru import logger

from src.config import get_retrieval_config, resolve_path
from src.embedding import BaseEmbedding, EmbeddingResult
from src.ingestion import Chunk, IngestionResult
from src.utils import has_gpu


# ── Data Models ──────────────────────────────────────────────


@dataclass
class SearchHit:
    """A single search result before reranking."""

    chunk_id: str
    document_id: str
    text: str
    score: float  # similarity score (higher = more relevant)
    rank: int
    metadata: dict


@dataclass
class SearchResult:
    """Complete search result set."""

    query: str
    hits: list[SearchHit]
    total_candidates: int
    top_k: int
    elapsed_seconds: float = 0.0
    reranked: bool = False


# ── FAISS Vector Store ───────────────────────────────────────


class FAISSVectorStore:
    """Manages a FAISS index for document chunks.

    Supports multiple index types:
      - "flat": Brute-force exact search (IndexFlatIP)
      - "hnsw": Approximate nearest neighbor graph (IndexHNSWFlat)
      - "ivf": Inverted file index for large datasets (IndexIVFFlat)
    """

    INDEX_TYPES = ("flat", "hnsw", "ivf")

    def __init__(
        self,
        dimension: int = 1024,
        index_path: str | None = None,
        index_type: str = "flat",
    ):
        self.dimension = dimension
        self.index_type = index_type if index_type in self.INDEX_TYPES else "flat"
        self._index: Optional[faiss.Index] = None
        self._id_to_chunk: dict[int, Chunk] = {}
        self._chunk_id_to_idx: dict[str, int] = {}
        self._next_idx = 0

        if index_path:
            self.load(index_path)

    def _create_index(self) -> faiss.Index:
        """Create FAISS index based on index_type."""
        if self.index_type == "hnsw":
            # HNSW: graph-based approximate search
            index = faiss.IndexHNSWFlat(self.dimension, 32)  # M=32 neighbors
            index.hnsw.efConstruction = 200
            index.hnsw.efSearch = 64
            logger.info(f"Created HNSW index (d={self.dimension}, M=32)")
            return index
        elif self.index_type == "ivf":
            # IVF: inverted file index with clustering
            quantizer = faiss.IndexFlatIP(self.dimension)
            # nlist calculated from expected vector count (rule: sqrt(N))
            # Will be finalized during train()
            nlist = max(1, 8)  # sensible default, adjusted in train
            index = faiss.IndexIVFFlat(
                quantizer, self.dimension, nlist, faiss.METRIC_INNER_PRODUCT
            )
            index.nprobe = 5
            logger.info(f"Created IVF index (d={self.dimension}, nlist={nlist})")
            return index
        else:
            # Flat: brute-force exact search
            return faiss.IndexFlatIP(self.dimension)

    @property
    def index(self) -> faiss.Index:
        if self._index is None:
            self._index = self._create_index()
        return self._index

    @property
    def count(self) -> int:
        return self.index.ntotal

    def add_embeddings(
        self,
        vectors: np.ndarray,
        chunk_ids: list[str],
        chunks: list[Chunk],
    ) -> None:
        """
        Add pre-computed embeddings to the index.

        IVF indexes require a train() step before add().
        If the vector count is too small for IVF, falls back to flat.

        Args:
            vectors: (n, d) normalized float32 array
            chunk_ids: list of chunk IDs matching vectors
            chunks: list of Chunk objects
        """
        if vectors.shape[0] != len(chunk_ids):
            raise ValueError(
                f"Mismatch: {vectors.shape[0]} vectors vs {len(chunk_ids)} IDs"
            )

        vectors_f32 = vectors.astype(np.float32)

        # IVF requires training
        if self.index_type == "ivf" and not self.index.is_trained:
            n_vectors = vectors_f32.shape[0]
            # Rule of thumb: nlist should be ~sqrt(N), with at least 39
            # vectors per cluster. If too few vectors, fall back to flat.
            recommended_nlist = max(1, int(np.sqrt(n_vectors)))
            nlist = max(1, min(recommended_nlist, n_vectors // 39))
            if nlist < 4:
                logger.warning(
                    f"Too few vectors ({n_vectors}) for IVF index. "
                    f"Falling back to Flat index."
                )
                self.index_type = "flat"
                self._index = self._create_index()
            else:
                self.index.nlist = nlist
                self.index.nprobe = min(10, nlist)
                logger.info(f"Training IVF index with {n_vectors} vectors, nlist={nlist}")
                self.index.train(vectors_f32)

        chunk_map = {c.id: c for c in chunks}

        for i, chunk_id in enumerate(chunk_ids):
            idx = self._next_idx
            self._id_to_chunk[idx] = chunk_map[chunk_id]
            self._chunk_id_to_idx[chunk_id] = idx
            self._next_idx += 1

        self.index.add(vectors_f32)

        logger.info(
            f"Added {vectors_f32.shape[0]} vectors to index "
            f"(total: {self.index.ntotal}, type: {self.index_type})"
        )

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
    ) -> list[SearchHit]:
        """Search for nearest neighbors by cosine similarity."""
        config = get_retrieval_config()
        top_k = min(top_k, config["max_fetch_k"])

        t0 = time.time()
        query_vector = query_vector.reshape(1, -1).astype(np.float32)

        if self.index.ntotal == 0:
            logger.warning("FAISS index is empty")
            return []

        # Set IVF nprobe for search quality
        if self.index_type == "ivf" and hasattr(self.index, "nprobe"):
            self.index.nprobe = min(10, self.index.nlist if hasattr(self.index, "nlist") else 10)

        scores, indices = self.index.search(query_vector, top_k)
        elapsed = time.time() - t0

        hits: list[SearchHit] = []
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0])):
            if idx < 0 or idx not in self._id_to_chunk:
                continue
            chunk = self._id_to_chunk[int(idx)]
            hits.append(
                SearchHit(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    text=chunk.text,
                    score=float(score),
                    rank=rank + 1,
                    metadata=chunk.metadata,
                )
            )

        logger.debug(
            f"Search: '{query_vector.shape[0]}d' → {len(hits)} hits "
            f"in {elapsed:.3f}s"
        )
        return hits

    def search_by_text(
        self,
        query: str,
        embedding_model: BaseEmbedding,
        top_k: int = 5,
    ) -> SearchResult:
        """Convenience: embed query then search."""
        t0 = time.time()
        query_vec = embedding_model.embed_query(query)
        hits = self.search(query_vec, top_k)
        elapsed = time.time() - t0

        return SearchResult(
            query=query,
            hits=hits,
            total_candidates=self.index.ntotal,
            top_k=top_k,
            elapsed_seconds=elapsed,
        )

    def save(self, path: str | Path) -> None:
        """Persist the FAISS index and ID mapping to disk.

        Uses a temp file to work around FAISS C++ not supporting
        Unicode (CJK) file paths on Windows.
        """
        import tempfile
        import shutil

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Save FAISS index via temp file (ASCII-safe path)
        index_path = str(path.with_suffix(".faiss"))
        with tempfile.NamedTemporaryFile(suffix=".faiss", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            faiss.write_index(self.index, tmp_path)
            shutil.copy(tmp_path, index_path)
        finally:
            os.remove(tmp_path)

        # Save ID mapping as JSON
        mapping = {
            str(idx): {
                "chunk_id": chunk.id,
                "document_id": chunk.document_id,
                "text": chunk.text,
                "chunk_index": chunk.chunk_index,
                "char_count": chunk.char_count,
                "metadata": chunk.metadata,
            }
            for idx, chunk in self._id_to_chunk.items()
        }
        mapping_path = str(path.with_suffix(".json"))
        with open(mapping_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "dimension": self.dimension,
                    "index_type": self.index_type,
                    "next_idx": self._next_idx,
                    "count": self.index.ntotal,
                    "chunks": mapping,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

        logger.info(
            f"Saved index ({self.index.ntotal} vectors) to {path}"
        )

    def load(self, path: str | Path) -> None:
        """Load a persisted FAISS index and ID mapping.

        Uses a temp file to work around FAISS C++ not supporting
        Unicode (CJK) file paths on Windows.
        """
        import tempfile
        import shutil

        path = Path(path)
        index_path = str(path.with_suffix(".faiss"))
        mapping_path = str(path.with_suffix(".json"))

        if not os.path.exists(index_path) or not os.path.exists(mapping_path):
            logger.warning(f"Index files not found at {path}")
            return

        # Load FAISS index via temp file (ASCII-safe path)
        with tempfile.NamedTemporaryFile(suffix=".faiss", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            shutil.copy(index_path, tmp_path)
            self._index = faiss.read_index(tmp_path)
        finally:
            os.remove(tmp_path)

        self.dimension = self._index.d

        with open(mapping_path, encoding="utf-8") as f:
            data = json.load(f)

        # Restore index_type from saved config (backward compat: old files default to "flat")
        self.index_type = data.get("index_type", "flat")
        self._next_idx = data["next_idx"]
        self._id_to_chunk = {}
        self._chunk_id_to_idx = {}

        for idx_str, chunk_data in data["chunks"].items():
            idx = int(idx_str)
            chunk = Chunk(
                id=chunk_data["chunk_id"],
                document_id=chunk_data["document_id"],
                text=chunk_data["text"],
                chunk_index=chunk_data["chunk_index"],
                char_count=chunk_data["char_count"],
                metadata=chunk_data["metadata"],
            )
            self._id_to_chunk[idx] = chunk
            self._chunk_id_to_idx[chunk.id] = idx

        logger.info(
            f"Loaded index ({self.index.ntotal} vectors) from {path}"
        )

    def add_incremental(
        self,
        new_vectors: np.ndarray,
        new_chunk_ids: list[str],
        new_chunks: list[Chunk],
    ) -> None:
        """Add new vectors to an existing index without full rebuild.

        For IVF indexes: if already trained, skips re-training.
        New vectors are appended in-place.

        Args:
            new_vectors: (n, d) normalized float32 array
            new_chunk_ids: list of chunk IDs matching vectors
            new_chunks: list of Chunk objects
        """
        if new_vectors.shape[0] != len(new_chunk_ids):
            raise ValueError(
                f"Mismatch: {new_vectors.shape[0]} vectors vs {len(new_chunk_ids)} IDs"
            )

        vectors_f32 = new_vectors.astype(np.float32)

        # IVF: only train if not already trained
        if self.index_type == "ivf" and not self.index.is_trained:
            n_vectors = vectors_f32.shape[0]
            recommended_nlist = max(1, int(np.sqrt(n_vectors)))
            nlist = max(1, min(recommended_nlist, n_vectors // 39))
            if nlist < 4:
                logger.warning(
                    f"Too few new vectors ({n_vectors}) for IVF. "
                    f"Skipping incremental add; build index from scratch instead."
                )
                return
            self.index.nlist = nlist
            self.index.nprobe = min(10, nlist)
            self.index.train(vectors_f32)

        chunk_map = {c.id: c for c in new_chunks}

        for i, chunk_id in enumerate(new_chunk_ids):
            idx = self._next_idx
            self._id_to_chunk[idx] = chunk_map[chunk_id]
            self._chunk_id_to_idx[chunk_id] = idx
            self._next_idx += 1

        self.index.add(vectors_f32)

        logger.info(
            f"Added {vectors_f32.shape[0]} vectors incrementally "
            f"(total: {self.index.ntotal}, type: {self.index_type})"
        )

    def clear(self) -> None:
        """Reset the index."""
        self._index = self._create_index()
        self._id_to_chunk = {}
        self._chunk_id_to_idx = {}
        self._next_idx = 0
        logger.info(f"FAISS index cleared (type: {self.index_type})")

# ── Reranker ─────────────────────────────────────────────────


class Reranker:
    """
    Rerank search results using a local cross-encoder model.

    Loads BGE-Reranker from HuggingFace — no API key needed.
    Default: BAAI/bge-reranker-v2-m3 (~2.2GB, GPU-friendly).
    """

    # Shorter max_length so the cross-encoder fits easily in 8GB VRAM
    _RERANKER_MODELS = {
        "bge-reranker-v2-m3": ("BAAI/bge-reranker-v2-m3", 512),
        "bge-reranker-base": ("BAAI/bge-reranker-base", 512),
        "bge-reranker-large": ("BAAI/bge-reranker-large", 512),
    }

    _instance_cache: dict[str, "Reranker"] = {}

    def __init__(self, model_name: str = "bge-reranker-v2-m3"):
        from sentence_transformers import CrossEncoder

        hf_id, max_len = self._RERANKER_MODELS.get(
            model_name,
            (model_name, 512),
        )
        self.model_name = model_name

        device = "cuda" if has_gpu() else "cpu"
        logger.info(f"Loading reranker {hf_id} on {device}...")
        self._model = CrossEncoder(hf_id, max_length=max_len, device=device)
        logger.info(f"  Reranker ready")

    def rerank(
        self,
        query: str,
        hits: list[SearchHit],
        top_n: int | None = None,
    ) -> list[SearchHit]:
        if not hits:
            return hits

        if top_n is None:
            top_n = len(hits)

        t0 = time.time()

        pairs = [[query, h.text[:1024]] for h in hits]
        raw_scores = self._model.predict(pairs, show_progress_bar=False)
        scores = (1 / (1 + np.exp(-np.array(raw_scores)))).tolist()

        scored = list(zip(hits, scores))
        scored.sort(key=lambda x: x[1], reverse=True)

        reranked: list[SearchHit] = []
        for rank, (hit, score) in enumerate(scored[:top_n]):
            reranked.append(SearchHit(
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                text=hit.text,
                score=float(score),
                rank=rank + 1,
                metadata={**hit.metadata, "original_rank": hit.rank},
            ))

        elapsed = time.time() - t0
        logger.info(
            f"Reranker [{self.model_name}]: "
            f"{len(hits)} → {len(reranked)} results in {elapsed:.2f}s"
        )
        return reranked


# ── Retrieval Pipeline ────────────────────────────────────────


class RetrievalPipeline:
    """End-to-end retrieval: embed → search → optionally rerank."""

    def __init__(
        self,
        vector_store: FAISSVectorStore,
        embedding_model: BaseEmbedding,
        reranker: Reranker | None = None,
    ):
        self.store = vector_store
        self.embedding = embedding_model
        self.reranker = reranker

    def search(
        self,
        query: str,
        top_k: int | None = None,
        use_reranker: bool = True,
        fetch_k: int | None = None,
        reranker_top_n: int | None = None,
    ) -> SearchResult:
        """Search and optionally rerank."""
        if top_k is None:
            config = get_retrieval_config()
            top_k = config["top_k"]

        # Initial retrieval
        fetch_k = fetch_k or (top_k * 3 if use_reranker and self.reranker else top_k)
        fetch_k = max(top_k, fetch_k)
        result = self.store.search_by_text(query, self.embedding, fetch_k)

        # Rerank if enabled
        if use_reranker and self.reranker and result.hits:
            output_k = reranker_top_n or top_k
            result.hits = self.reranker.rerank(query, result.hits, top_n=output_k)
            result.top_k = output_k
            result.reranked = True

        return result

    def batch_search(
        self,
        queries: list[str],
        top_k: int | None = None,
        use_reranker: bool = True,
    ) -> list[SearchResult]:
        """Run search for multiple queries."""
        results: list[SearchResult] = []
        for query in queries:
            results.append(self.search(query, top_k, use_reranker))
        return results


# ── Index Builder (convenience) ───────────────────────────────


def build_index_from_results(
    embedding_model: BaseEmbedding,
    ingestion_results: list[IngestionResult],
    index_path: str | None = None,
    index_type: str = "flat",
) -> FAISSVectorStore:
    """
    Build a FAISS index from ingestion results.

    Args:
        embedding_model: The embedding model to use
        ingestion_results: Results from the ingestion pipeline
        index_path: Optional path to persist the index
        index_type: "flat", "hnsw", or "ivf"

    Returns:
        A populated FAISSVectorStore
    """
    # Collect all chunks
    all_chunks: list[Chunk] = []
    for result in ingestion_results:
        all_chunks.extend(result.chunks)

    logger.info(
        f"Building index from {len(all_chunks)} chunks "
        f"(model: {embedding_model.model_name}, type: {index_type})"
    )

    # Embed all chunks
    texts = [c.text for c in all_chunks]
    embed_result = embedding_model.embed(texts)

    # Build FAISS index
    store = FAISSVectorStore(
        dimension=embedding_model.dimension,
        index_type=index_type,
    )
    chunk_ids = [c.id for c in all_chunks]
    store.add_embeddings(embed_result.vectors, chunk_ids, all_chunks)

    # Persist if path given
    if index_path:
        store.save(index_path)

    logger.info(f"Index built: {store.count} vectors (type: {store.index_type})")
    return store
