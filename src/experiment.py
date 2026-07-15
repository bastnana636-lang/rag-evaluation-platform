"""
Shared Experiment Utilities
============================
Common logic for BenchmarkRunner and ComparisonRunner to avoid duplication.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from loguru import logger

from src.ingestion import IngestionPipeline, IngestionResult, Chunk
from src.embedding import create_embedding, clear_embedding_cache, BaseEmbedding
from src.retrieval import (
    FAISSVectorStore,
    Reranker,
    RetrievalPipeline,
    build_index_from_results,
)
from src.generation import DeepSeekClient, RAGPipeline
from src.evaluation import (
    EvaluationPipeline,
    EvaluationReport,
    TestQuestion,
)
from src.runtime import document_fingerprint, experiment_manifest, stable_hash
from src.config import resolve_path
from src.config import get_settings


# ── Data Models ──────────────────────────────────────────────


@dataclass
class ExperimentOutcome:
    """Unified result from a single experiment run."""

    label: str = ""
    embedding_model: str = ""
    chunk_size: int = 0
    top_k: int = 5
    use_reranker: bool = False
    metrics: dict[str, float] = field(default_factory=dict)
    index_count: int = 0
    indexing_time_s: float = 0.0
    total_time_s: float = 0.0
    error: str = ""
    answered_questions: int = 0
    total_questions: int = 0
    experiment_config: dict = field(default_factory=dict)
    report: Optional[EvaluationReport] = None
    manifest: dict = field(default_factory=dict)


# ── Ingestion Cache ──────────────────────────────────────────


def get_or_create_ingestion(
    chunk_size: int,
    chunk_overlap: int,
    documents_dir: str,
    cache: dict[str, list[IngestionResult]],
) -> list[IngestionResult]:
    """Get cached ingestion results or create new ones.

    Shared by both BenchmarkRunner and ComparisonRunner.
    """
    dataset_hash = document_fingerprint(documents_dir)
    cache_key = stable_hash({
        "dataset": dataset_hash,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "splitter": "recursive-v1",
    })
    if cache_key in cache:
        return cache[cache_key]

    pipeline = IngestionPipeline(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    results = pipeline.ingest_directory(documents_dir)
    cache[cache_key] = results
    return results


# ── Single Experiment Runner ─────────────────────────────────


def run_single_experiment(
    model_name: str,
    chunk_size: int,
    top_k: int,
    use_reranker: bool,
    test_questions: list[TestQuestion],
    documents_dir: str,
    ingestion_cache: dict[str, list[IngestionResult]],
    reranker_model: str = "bge-reranker-v2-m3",
    label_prefix: str = "",
    compute_ragas: bool = False,
    fetch_k_multiplier: int = 3,
    reranker_top_n: int | None = None,
    random_seed: int = 42,
    cancel_check=None,
) -> ExperimentOutcome:
    """Execute a single experiment configuration.

    This is the shared core logic used by both BenchmarkRunner
    and ComparisonRunner, eliminating ~80% code duplication.

    Args:
        model_name: Embedding model short name
        chunk_size: Chunk size for text splitting
        top_k: Number of documents to retrieve
        use_reranker: Whether to apply reranking
        test_questions: Test question set
        documents_dir: Path to PDF documents
        ingestion_cache: Shared ingestion result cache
        reranker_model: Reranker model name (if use_reranker)
        label_prefix: Optional prefix for the experiment label
        compute_ragas: Whether to compute LLM-judge metrics

    Returns:
        ExperimentOutcome with metrics and metadata
    """
    overlap = chunk_size // 10
    reranker_label = "on" if use_reranker else "off"
    label = f"{label_prefix}{model_name}/chunk={chunk_size}/topk={top_k}/reranker={reranker_label}"

    t0 = time.time()

    try:
        # 1. Ingestion (cached)
        ingestion_results = get_or_create_ingestion(
            chunk_size, overlap, documents_dir, ingestion_cache
        )

        # 2. Embedding & Index building
        t_index = time.time()
        embedding = create_embedding(model_name)
        dataset_hash = document_fingerprint(documents_dir)
        index_key = stable_hash({
            "dataset": dataset_hash,
            "model": model_name,
            "model_revision": getattr(embedding, "hf_model_id", model_name),
            "dimension": embedding.dimension,
            "chunk_size": chunk_size,
            "overlap": overlap,
            "index_type": "flat",
        })
        index_path = resolve_path(f"data/cache/indexes/{index_key}/index")
        cache_exists = Path(str(index_path) + ".faiss").exists() and Path(str(index_path) + ".json").exists()
        if cache_exists:
            try:
                store = FAISSVectorStore(dimension=embedding.dimension)
                store.load(str(index_path))
            except Exception as exc:
                logger.warning("Ignoring invalid index cache {}: {}", index_key, exc)
                cache_exists = False
        if not cache_exists:
            index_path.parent.mkdir(parents=True, exist_ok=True)
            store = build_index_from_results(embedding, ingestion_results, str(index_path))
        indexing_time = time.time() - t_index

        # 3. Reranker (optional)
        reranker = None
        if use_reranker:
            reranker = Reranker(model_name=reranker_model)

        # 4. Retrieval pipeline
        retrieval = RetrievalPipeline(
            vector_store=store,
            embedding_model=embedding,
            reranker=reranker,
        )

        # 5. LLM + RAG
        llm = DeepSeekClient()
        rag = RAGPipeline(retrieval, llm)

        # 6. Evaluation
        settings = get_settings()
        judge = DeepSeekClient(model=settings.deepseek_judge_model) if settings.deepseek_judge_model else llm
        if compute_ragas and judge.model == llm.model:
            logger.warning("Generator and judge use the same model; configure DEEPSEEK_JUDGE_MODEL to reduce evaluation bias")
        eval_pipeline = EvaluationPipeline(rag, test_questions, judge)
        eval_report = eval_pipeline.run(
            top_k=top_k,
            use_reranker=use_reranker,
            compute_ragas=compute_ragas,
            fetch_k=top_k * fetch_k_multiplier,
            reranker_top_n=reranker_top_n,
            cancel_check=cancel_check,
        )

        # Extract metrics
        metrics = {}
        for metric_name, stats in eval_report.metrics_summary.items():
            metrics[metric_name] = stats.get("mean", 0)

        total_time = time.time() - t0

        # Build experiment config dict
        experiment_config = {
            "embedding_model": model_name,
            "chunk_size": chunk_size,
            "chunk_overlap": overlap,
            "use_reranker": use_reranker,
            "reranker_model": reranker_model if use_reranker else "",
            "top_k": top_k,
            "index_count": store.count,
            "fetch_k_multiplier": fetch_k_multiplier,
            "reranker_top_n": reranker_top_n or top_k,
        }
        eval_report.experiment_config = experiment_config
        manifest = experiment_manifest(experiment_config, dataset_hash, random_seed)

        return ExperimentOutcome(
            label=label,
            embedding_model=model_name,
            chunk_size=chunk_size,
            top_k=top_k,
            use_reranker=use_reranker,
            metrics=metrics,
            index_count=store.count,
            indexing_time_s=indexing_time,
            total_time_s=total_time,
            answered_questions=eval_report.answered_questions,
            total_questions=eval_report.total_questions,
            experiment_config=experiment_config,
            report=eval_report,
            manifest=manifest,
        )

    except Exception as e:
        logger.error(f"Experiment failed: {label} — {e}")
        import traceback
        traceback.print_exc()
        clear_embedding_cache()
        return ExperimentOutcome(
            label=label,
            embedding_model=model_name,
            chunk_size=chunk_size,
            top_k=top_k,
            use_reranker=use_reranker,
            error=str(e),
            total_time_s=time.time() - t0,
        )
