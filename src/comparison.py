"""
Comparison Module — User-Defined Multi-Strategy Experiments
=============================================================
Run arbitrary combinations of embedding models × chunk sizes ×
top-k values × reranker settings, and compare results side by side.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

from src.embedding import clear_embedding_cache
from src.evaluation import TestQuestion
from src.experiment import run_single_experiment, ExperimentOutcome
from src.optimizer import BayesianOptimizer, SearchSpace, OptimizationResult
from src.config import resolve_path


# ── Data Models ──────────────────────────────────────────────


@dataclass
class ComparisonConfig:
    """User-defined comparison grid."""

    embedding_models: list[str]
    chunk_sizes: list[int]
    top_k_values: list[int]
    use_reranker_options: list[bool]
    test_questions: list[TestQuestion]
    compute_ragas: bool = False
    strategy: str = "grid"
    objective_weights: dict[str, float] = field(default_factory=lambda: {
        "retrieval": 0.35,
        "answer_quality": 0.35,
        "faithfulness": 0.20,
        "latency": 0.05,
        "cost": 0.05,
    })
    fetch_k_multipliers: list[int] = field(default_factory=lambda: [3])
    reranker_top_n_values: list[int] = field(default_factory=list)
    reranker_models: list[str] = field(default_factory=lambda: ["bge-reranker-v2-m3"])
    random_seed: int = 42

    @property
    def total_experiments(self) -> int:
        base = len(self.embedding_models) * len(self.chunk_sizes) * len(self.top_k_values)
        rerank_variants = 0
        if False in self.use_reranker_options:
            rerank_variants += 1
        if True in self.use_reranker_options:
            rerank_variants += len(self.fetch_k_multipliers) * len(self.reranker_models) * max(1, len(self.reranker_top_n_values))
        return base * rerank_variants


@dataclass
class ComparisonCell:
    """Result of one comparison experiment."""

    label: str
    embedding_model: str
    chunk_size: int
    top_k: int
    use_reranker: bool
    metrics: dict[str, float] = field(default_factory=dict)
    index_count: int = 0
    indexing_time_s: float = 0.0
    total_time_s: float = 0.0
    error: str = ""
    answered_questions: int = 0
    total_questions: int = 0
    system_metrics: dict[str, float] = field(default_factory=dict)
    recommendation_score: float = 0.0
    manifest: dict = field(default_factory=dict)
    stability_score: float = 0.0


@dataclass
class ComparisonReport:
    """Aggregated comparison results."""

    config: dict[str, Any] = field(default_factory=dict)
    cells: list[ComparisonCell] = field(default_factory=list)
    best_by_metric: dict[str, str] = field(default_factory=dict)
    overall_best: str = ""
    generated_at: str = ""
    total_experiments: int = 0
    total_time_s: float = 0.0
    pareto_frontier: list[str] = field(default_factory=list)


# ── Comparison Runner ────────────────────────────────────────


class ComparisonRunner:
    """Run user-defined comparison experiments."""

    def __init__(
        self,
        documents_dir: str | None = None,
        llm_api_key: str | None = None,
        progress_callback=None,
        cancel_check=None,
    ):
        from src.config import get_settings

        settings = get_settings()
        self.documents_dir = documents_dir or str(
            resolve_path(settings.documents_path)
        )
        self._llm_api_key = llm_api_key
        self._ingestion_cache: dict[str, list] = {}
        self._progress_callback = progress_callback
        self._cancel_check = cancel_check

    def run(self, config: ComparisonConfig) -> ComparisonReport:
        """Execute all experiments in the comparison grid.

        Supports two strategies:
          - "grid": Exhaustive Cartesian product (default)
          - "bayesian": Bayesian optimization for efficient search
        """
        t_start = time.time()
        total = config.total_experiments

        if config.strategy == "bayesian":
            return self._run_bayesian(config, t_start)

        # Grid search (original behavior)
        logger.info(
            f"Comparison (grid): {len(config.embedding_models)} models × "
            f"{len(config.chunk_sizes)} chunks × "
            f"{len(config.top_k_values)} top-k × "
            f"{len(config.use_reranker_options)} reranker = {total} experiments"
        )

        cells: list[ComparisonCell] = []
        completed = 0

        for model_name in config.embedding_models:
            for chunk_size in config.chunk_sizes:
                for top_k in config.top_k_values:
                    for use_reranker in config.use_reranker_options:
                        multipliers = config.fetch_k_multipliers if use_reranker else [1]
                        models = config.reranker_models if use_reranker else [""]
                        top_ns = (
                            (config.reranker_top_n_values or [top_k])
                            if use_reranker else [top_k]
                        )
                        for multiplier in multipliers:
                            for reranker_model in models:
                                for reranker_top_n in top_ns:
                                    if self._cancel_check and self._cancel_check():
                                        raise RuntimeError("experiment cancelled")
                                    completed += 1
                                    if self._progress_callback:
                                        self._progress_callback(completed - 1, total, f"evaluating {completed}/{total}")
                                    logger.info(
                                        f"[{completed}/{total}] {model_name} | "
                                        f"chunk={chunk_size} | topk={top_k} | "
                                        f"reranker={use_reranker}"
                                    )
                                    outcome = run_single_experiment(
                                        model_name=model_name,
                                        chunk_size=chunk_size,
                                        top_k=top_k,
                                        use_reranker=use_reranker,
                                        test_questions=config.test_questions,
                                        documents_dir=self.documents_dir,
                                        ingestion_cache=self._ingestion_cache,
                                        compute_ragas=config.compute_ragas,
                                        fetch_k_multiplier=multiplier,
                                        reranker_top_n=reranker_top_n,
                                        reranker_model=reranker_model or "bge-reranker-v2-m3",
                                        random_seed=config.random_seed,
                                        cancel_check=self._cancel_check,
                                    )
                                    if use_reranker:
                                        outcome.label += (
                                            f"/fetch={top_k * multiplier}"
                                            f"/rerank_top={reranker_top_n}"
                                        )
                                    cells.append(self._outcome_to_cell(outcome))
                                    clear_embedding_cache()
                                    if self._progress_callback:
                                        self._progress_callback(completed, total, f"completed {completed}/{total}")

        total_time = time.time() - t_start
        logger.info(
            f"Comparison complete: {total} experiments in {total_time:.1f}s"
        )

        return self._build_report(cells, config, total_time)

    def _run_bayesian(
        self, config: ComparisonConfig, t_start: float
    ) -> ComparisonReport:
        """Run Bayesian optimization over the comparison grid."""
        space = SearchSpace(
            embedding_models=config.embedding_models,
            chunk_sizes=config.chunk_sizes,
            top_k_values=config.top_k_values,
            use_reranker_options=config.use_reranker_options,
        )

        optimizer = BayesianOptimizer(
            search_space=space,
            objective_metric="f1_score",
            n_initial=5,
            n_iterations=max(5, min(15, config.total_experiments - 5)),
            random_state=config.random_seed,
        )

        logger.info(
            f"Comparison (bayesian): optimizing over "
            f"{len(space.use_reranker_options) * len(space.embedding_models) * len(space.chunk_sizes) * len(space.top_k_values)} combos"
        )

        result = optimizer.optimize(
            config.test_questions,
            self.documents_dir,
            self._ingestion_cache,
        )

        # Convert evaluated points to ComparisonCells
        cells: list[ComparisonCell] = []
        for point, metrics in result.all_evaluated:
            cells.append(
                ComparisonCell(
                    label=point.label,
                    embedding_model=point.embedding_model,
                    chunk_size=point.chunk_size,
                    top_k=point.top_k,
                    use_reranker=point.use_reranker,
                    metrics=metrics,
                )
            )

        total_time = time.time() - t_start
        logger.info(
            f"Bayesian comparison complete: {len(cells)} evaluations in {total_time:.1f}s, "
            f"best: {result.best_point.label} = {result.best_score:.4f}"
        )

        return self._build_report(cells, config, total_time)

    # ── Internal ─────────────────────────────────────────────

    @staticmethod
    def _outcome_to_cell(outcome: ExperimentOutcome) -> ComparisonCell:
        """Convert shared ExperimentOutcome to Comparison's ComparisonCell."""
        return ComparisonCell(
            label=outcome.label,
            embedding_model=outcome.embedding_model,
            chunk_size=outcome.chunk_size,
            top_k=outcome.top_k,
            use_reranker=outcome.use_reranker,
            metrics=outcome.metrics,
            index_count=outcome.index_count,
            indexing_time_s=outcome.indexing_time_s,
            total_time_s=outcome.total_time_s,
            error=outcome.error,
            answered_questions=outcome.answered_questions,
            total_questions=outcome.total_questions,
            system_metrics=outcome.report.system_metrics if outcome.report else {},
            manifest=outcome.manifest,
        )

    @staticmethod
    def _build_report(
        cells: list[ComparisonCell],
        config: ComparisonConfig,
        total_time_s: float,
    ) -> ComparisonReport:
        """Build final comparison report from cells."""
        metric_names: set[str] = set()
        for cell in cells:
            if not cell.error:
                metric_names.update(cell.metrics.keys())

        best_by_metric: dict[str, str] = {}
        for metric in sorted(metric_names):
            best_cell = None
            best_val = -float("inf")
            for cell in cells:
                if cell.error:
                    continue
                val = cell.metrics.get(metric, 0)
                if val > best_val:
                    best_val = val
                    best_cell = cell
            if best_cell:
                best_by_metric[metric] = best_cell.label

        # Normalize resource penalties across successful cells, then score quality,
        # latency and token cost together instead of selecting on one metric.
        successful = [cell for cell in cells if not cell.error]
        max_latency = max((cell.system_metrics.get("latency_p95_s", 0) for cell in successful), default=1) or 1
        max_tokens = max((cell.system_metrics.get("total_tokens", 0) for cell in successful), default=1) or 1
        weights = config.objective_weights
        requested_k = max(config.top_k_values) if config.top_k_values else 5
        for cell in successful:
            retrieval = cell.metrics.get(f"ndcg_at_{cell.top_k}", cell.metrics.get(f"recall_at_{cell.top_k}", 0))
            quality = (cell.metrics.get("f1_score", 0) + cell.metrics.get("exact_match", 0)) / 2
            faithfulness = cell.metrics.get("faithfulness", quality)
            latency_penalty = cell.system_metrics.get("latency_p95_s", 0) / max_latency
            cost_penalty = cell.system_metrics.get("total_tokens", 0) / max_tokens
            cell.recommendation_score = (
                weights.get("retrieval", 0.35) * retrieval
                + weights.get("answer_quality", 0.35) * quality
                + weights.get("faithfulness", 0.20) * faithfulness
                - weights.get("latency", 0.05) * latency_penalty
                - weights.get("cost", 0.05) * cost_penalty
            )
            # Penalize unstable small-sample estimates using the F1 confidence width.
            # CI data is retained in the experiment report and summarized here via
            # question count when older reports do not expose it on the cell.
            cell.stability_score = min(1.0, cell.answered_questions / 30.0)
            cell.recommendation_score *= 0.8 + 0.2 * cell.stability_score

        overall_best = ""
        overall_best_val = -float("inf")
        for cell in successful:
            val = cell.recommendation_score
            if val > overall_best_val:
                overall_best_val = val
                overall_best = cell.label

        pareto = []
        for candidate in successful:
            dominated = any(
                other.recommendation_score >= candidate.recommendation_score
                and other.system_metrics.get("latency_p95_s", float("inf")) <= candidate.system_metrics.get("latency_p95_s", float("inf"))
                and (other.recommendation_score > candidate.recommendation_score
                     or other.system_metrics.get("latency_p95_s", 0) < candidate.system_metrics.get("latency_p95_s", 0))
                for other in successful if other is not candidate
            )
            if not dominated:
                pareto.append(candidate.label)

        return ComparisonReport(
            config={
                "embedding_models": config.embedding_models,
                "chunk_sizes": config.chunk_sizes,
                "top_k_values": config.top_k_values,
                "use_reranker_options": config.use_reranker_options,
                "fetch_k_multipliers": config.fetch_k_multipliers,
                "reranker_top_n_values": config.reranker_top_n_values,
                "reranker_models": config.reranker_models,
            },
            cells=cells,
            best_by_metric=best_by_metric,
            overall_best=overall_best,
            generated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            total_experiments=len(cells),
            total_time_s=total_time_s,
            pareto_frontier=pareto,
        )


# ── Persistence ──────────────────────────────────────────────


def save_comparison_report(report: ComparisonReport, file_path: str | Path) -> None:
    """Save a comparison report as JSON."""
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    cells_data = []
    for cell in report.cells:
        cells_data.append(
            {
                "label": cell.label,
                "embedding_model": cell.embedding_model,
                "chunk_size": cell.chunk_size,
                "top_k": cell.top_k,
                "use_reranker": cell.use_reranker,
                "metrics": cell.metrics,
                "index_count": cell.index_count,
                "indexing_time_s": cell.indexing_time_s,
                "total_time_s": cell.total_time_s,
                "error": cell.error,
                "answered_questions": cell.answered_questions,
                "total_questions": cell.total_questions,
                "system_metrics": cell.system_metrics,
                "recommendation_score": cell.recommendation_score,
                "manifest": cell.manifest,
                "stability_score": cell.stability_score,
            }
        )

    data = {
        "type": "comparison",
        "config": report.config,
        "best_by_metric": report.best_by_metric,
        "overall_best": report.overall_best,
        "generated_at": report.generated_at,
        "total_experiments": report.total_experiments,
        "total_time_s": report.total_time_s,
        "pareto_frontier": report.pareto_frontier,
        "cells": cells_data,
    }

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    logger.info(f"Comparison report saved to {file_path}")
