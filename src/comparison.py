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

    @property
    def total_experiments(self) -> int:
        return (
            len(self.embedding_models)
            * len(self.chunk_sizes)
            * len(self.top_k_values)
            * len(self.use_reranker_options)
        )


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


# ── Comparison Runner ────────────────────────────────────────


class ComparisonRunner:
    """Run user-defined comparison experiments."""

    def __init__(
        self,
        documents_dir: str | None = None,
        llm_api_key: str | None = None,
    ):
        from src.config import get_settings

        settings = get_settings()
        self.documents_dir = documents_dir or str(
            resolve_path(settings.documents_path)
        )
        self._llm_api_key = llm_api_key
        self._ingestion_cache: dict[str, list] = {}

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
                        completed += 1
                        logger.info(
                            f"[{completed}/{total}] "
                            f"{model_name} | chunk={chunk_size} | "
                            f"topk={top_k} | reranker={use_reranker}"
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
                        )
                        cells.append(self._outcome_to_cell(outcome))

                        # Free GPU VRAM between experiments
                        clear_embedding_cache()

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
            objective_metric="recall_at_5",
            n_initial=5,
            n_iterations=max(5, config.total_experiments - 5),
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

        primary_metric = "recall_at_5" if "recall_at_5" in metric_names else "f1_score"
        overall_best = ""
        overall_best_val = -float("inf")
        for cell in cells:
            if cell.error:
                continue
            val = cell.metrics.get(primary_metric, 0)
            if val > overall_best_val:
                overall_best_val = val
                overall_best = cell.label

        return ComparisonReport(
            config={
                "embedding_models": config.embedding_models,
                "chunk_sizes": config.chunk_sizes,
                "top_k_values": config.top_k_values,
                "use_reranker_options": config.use_reranker_options,
            },
            cells=cells,
            best_by_metric=best_by_metric,
            overall_best=overall_best,
            generated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            total_experiments=len(cells),
            total_time_s=total_time_s,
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
        "cells": cells_data,
    }

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    logger.info(f"Comparison report saved to {file_path}")
