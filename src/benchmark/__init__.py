"""
Benchmark Module — Embedding / Chunk / Reranker Experiments
=============================================================
Systematic comparison of different RAG configurations.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from loguru import logger

from src.embedding import create_embedding, clear_embedding_cache, list_embedding_models
from src.evaluation import TestQuestion
from src.experiment import run_single_experiment, ExperimentOutcome
from src.config import get_chunking_config, resolve_path


# ── Data Models ──────────────────────────────────────────────


@dataclass
class ExperimentConfig:
    """Configuration for one experiment run."""

    name: str
    embedding_model: str = "bge-m3"
    chunk_size: int = 512
    chunk_overlap: int = 50
    top_k: int = 5
    use_reranker: bool = False
    reranker_model: str = ""


@dataclass
class ExperimentResult:
    """Result of a single experiment."""

    config: ExperimentConfig
    report: Optional[Any] = None  # EvaluationReport
    indexing_time_s: float = 0.0
    total_time_s: float = 0.0
    error: str = ""


@dataclass
class BenchmarkReport:
    """Aggregated benchmark results across experiments."""

    experiments: list[ExperimentResult]
    comparison: dict[str, Any] = field(default_factory=dict)
    best_config: str = ""
    generated_at: str = ""


# ── Benchmark Runner ─────────────────────────────────────────


class BenchmarkRunner:
    """
    Run systematic benchmark experiments.

    Usage:
        runner = BenchmarkRunner(test_questions)
        results = runner.run_embedding_benchmark(["bge-m3", "gte", "jina-embeddings-v3"])
        results = runner.run_chunk_benchmark([256, 512, 1024])
        results = runner.run_reranker_benchmark(with_reranker=True)
        report = runner.run_full_benchmark()
    """

    def __init__(
        self,
        test_questions: list[TestQuestion],
        documents_dir: str | None = None,
        llm_api_key: str | None = None,
    ):
        from src.config import get_settings
        settings = get_settings()

        self.test_questions = test_questions
        self.documents_dir = documents_dir or str(
            resolve_path(settings.documents_path)
        )
        self._llm_api_key = llm_api_key
        self._ingestion_cache: dict[str, list] = {}

    # ── Individual Benchmarks ───────────────────────────────

    def run_embedding_benchmark(
        self,
        model_names: list[str] | None = None,
        chunk_size: int = 512,
        top_k: int = 5,
        compute_ragas: bool = False,
    ) -> BenchmarkReport:
        """Compare different embedding models on the same data."""
        if model_names is None:
            model_names = list_embedding_models()

        logger.info(f"Embedding Benchmark: {len(model_names)} models")
        experiments: list[ExperimentResult] = []

        for model_name in model_names:
            config = ExperimentConfig(
                name=f"embedding_{model_name}",
                embedding_model=model_name,
                chunk_size=chunk_size,
            )

            logger.info(f"  Running: {config.name}")
            outcome = run_single_experiment(
                model_name=model_name,
                chunk_size=chunk_size,
                top_k=top_k,
                use_reranker=False,
                test_questions=self.test_questions,
                documents_dir=self.documents_dir,
                ingestion_cache=self._ingestion_cache,
                label_prefix="embedding_",
                compute_ragas=compute_ragas,
            )
            result = self._outcome_to_result(outcome, config)
            experiments.append(result)

            # Free GPU VRAM before loading the next model
            clear_embedding_cache()

            if result.report:
                r5 = result.report.metrics_summary.get("recall_at_5", {}).get("mean", 0)
                f1 = result.report.metrics_summary.get("f1_score", {}).get("mean", 0)
                logger.info(f"    Recall@5: {r5:.3f}, F1: {f1:.3f}")

        return self._build_report(experiments, "Embedding Model Comparison")

    def run_chunk_benchmark(
        self,
        chunk_sizes: list[int] | None = None,
        embedding_model: str = "bge-m3",
        top_k: int = 5,
        compute_ragas: bool = False,
    ) -> BenchmarkReport:
        """Compare different chunk sizes."""
        if chunk_sizes is None:
            chunk_sizes = get_chunking_config()["experiment_sizes"]

        logger.info(f"Chunk Benchmark: sizes {chunk_sizes}")
        experiments: list[ExperimentResult] = []

        for chunk_size in chunk_sizes:
            config = ExperimentConfig(
                name=f"chunk_{chunk_size}",
                embedding_model=embedding_model,
                chunk_size=chunk_size,
                chunk_overlap=chunk_size // 10,
            )

            logger.info(f"  Running: {config.name}")
            outcome = run_single_experiment(
                model_name=embedding_model,
                chunk_size=chunk_size,
                top_k=top_k,
                use_reranker=False,
                test_questions=self.test_questions,
                documents_dir=self.documents_dir,
                ingestion_cache=self._ingestion_cache,
                label_prefix="chunk_",
                compute_ragas=compute_ragas,
            )
            result = self._outcome_to_result(outcome, config)
            experiments.append(result)

            if result.report:
                r5 = result.report.metrics_summary.get("recall_at_5", {}).get("mean", 0)
                f1 = result.report.metrics_summary.get("f1_score", {}).get("mean", 0)
                logger.info(
                    f"    Chunk={chunk_size}, Recall@5: {r5:.3f}, F1: {f1:.3f}, "
                    f"Index: {result.indexing_time_s:.1f}s"
                )

        return self._build_report(experiments, "Chunk Size Comparison")

    def run_reranker_benchmark(
        self,
        embedding_model: str = "bge-m3",
        chunk_size: int = 512,
        top_k: int = 5,
        compute_ragas: bool = False,
    ) -> BenchmarkReport:
        """Compare with and without reranker."""
        logger.info("Reranker Benchmark: with vs without")
        experiments: list[ExperimentResult] = []

        for use_reranker in [False, True]:
            config = ExperimentConfig(
                name=f"reranker_{'on' if use_reranker else 'off'}",
                embedding_model=embedding_model,
                chunk_size=chunk_size,
                use_reranker=use_reranker,
                reranker_model="bge-reranker-v2-m3" if use_reranker else "",
            )

            logger.info(f"  Running: {config.name}")
            outcome = run_single_experiment(
                model_name=embedding_model,
                chunk_size=chunk_size,
                top_k=top_k,
                use_reranker=use_reranker,
                test_questions=self.test_questions,
                documents_dir=self.documents_dir,
                ingestion_cache=self._ingestion_cache,
                reranker_model="bge-reranker-v2-m3" if use_reranker else "",
                compute_ragas=compute_ragas,
            )
            result = self._outcome_to_result(outcome, config)
            experiments.append(result)

            if result.report:
                r5 = result.report.metrics_summary.get("recall_at_5", {}).get("mean", 0)
                f1 = result.report.metrics_summary.get("f1_score", {}).get("mean", 0)
                logger.info(f"    Reranker={use_reranker}, Recall@5: {r5:.3f}, F1: {f1:.3f}")

        return self._build_report(experiments, "Reranker Comparison")

    def run_full_benchmark(
        self,
        embedding_models: list[str] | None = None,
        chunk_sizes: list[int] | None = None,
        with_reranker: bool = True,
        compute_ragas: bool = False,
    ) -> dict[str, BenchmarkReport]:
        """Run all benchmarks: embedding × chunk × reranker."""
        logger.info("=".center(60, "="))
        logger.info("FULL BENCHMARK SUITE")
        logger.info("=".center(60, "="))

        reports: dict[str, BenchmarkReport] = {}

        reports["embedding"] = self.run_embedding_benchmark(
            model_names=embedding_models,
            compute_ragas=compute_ragas,
        )
        reports["chunk"] = self.run_chunk_benchmark(
            chunk_sizes=chunk_sizes,
            compute_ragas=compute_ragas,
        )
        if with_reranker:
            reports["reranker"] = self.run_reranker_benchmark(
                compute_ragas=compute_ragas,
            )

        return reports

    # ── Internal ─────────────────────────────────────────────

    @staticmethod
    def _outcome_to_result(outcome: ExperimentOutcome, config: ExperimentConfig) -> ExperimentResult:
        """Convert shared ExperimentOutcome to Benchmark's ExperimentResult."""
        # Carry the report back for benchmark's own _build_report logic
        report = outcome.report
        if report is not None and not outcome.error:
            report.experiment_config = outcome.experiment_config

        return ExperimentResult(
            config=config,
            report=report,
            indexing_time_s=outcome.indexing_time_s,
            total_time_s=outcome.total_time_s,
            error=outcome.error,
        )

    def _build_report(
        self,
        experiments: list[ExperimentResult],
        title: str,
    ) -> BenchmarkReport:
        """Build a comparison report from experiment results."""
        comparison: dict[str, Any] = {"title": title, "ranking": []}

        rows: list[dict] = []
        for exp in experiments:
            row = {
                "name": exp.config.name,
                "embedding_model": exp.config.embedding_model,
                "chunk_size": exp.config.chunk_size,
                "use_reranker": exp.config.use_reranker,
                "indexing_time_s": exp.indexing_time_s,
                "total_time_s": exp.total_time_s,
                "error": exp.error,
            }
            if exp.report:
                for metric_name, stats in exp.report.metrics_summary.items():
                    row[f"_{metric_name}"] = stats["mean"]
            rows.append(row)

        def _ranking_key(r: dict) -> float:
            return (
                r.get("_recall_at_5", 0)
                or r.get("_recall_at_k", 0)
                or r.get("_f1_score", 0)
                or r.get("_exact_match", 0)
            )

        ranked = sorted(
            [r for r in rows if not r.get("error")],
            key=_ranking_key,
            reverse=True,
        )

        comparison["ranking"] = [
            {
                "rank": i + 1,
                "name": r["name"],
                "recall_at_5": r.get("_recall_at_5", r.get("_recall_at_k", 0)),
                "f1_score": r.get("_f1_score", 0),
                "exact_match": r.get("_exact_match", 0),
            }
            for i, r in enumerate(ranked)
        ]

        best = ranked[0]["name"] if ranked else "unknown"
        return BenchmarkReport(
            experiments=experiments,
            comparison=comparison,
            best_config=best,
            generated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        )


# ── Convenience Functions ────────────────────────────────────


def save_benchmark_report(
    report: BenchmarkReport,
    file_path: str | Path,
) -> None:
    """Save a benchmark report as JSON."""
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "best_config": report.best_config,
        "generated_at": report.generated_at,
        "comparison": report.comparison,
        "experiments": [],
    }

    for exp in report.experiments:
        exp_data = {
            "name": exp.config.name,
            "config": {
                "embedding_model": exp.config.embedding_model,
                "chunk_size": exp.config.chunk_size,
                "chunk_overlap": exp.config.chunk_overlap,
                "top_k": exp.config.top_k,
                "use_reranker": exp.config.use_reranker,
                "reranker_model": exp.config.reranker_model,
            },
            "indexing_time_s": exp.indexing_time_s,
            "total_time_s": exp.total_time_s,
            "error": exp.error,
        }
        if exp.report:
            exp_data["metrics_summary"] = exp.report.metrics_summary
            exp_data["answered_questions"] = exp.report.answered_questions
        data["experiments"].append(exp_data)

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    logger.info(f"Benchmark report saved to {file_path}")
