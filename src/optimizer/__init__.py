"""
Optimizer Module — Bayesian search for RAG hyperparameter tuning
===================================================================
Uses scikit-optimize (skopt) to efficiently search the RAG configuration
space using Gaussian Process surrogate models with Expected Improvement.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from loguru import logger
from skopt import forest_minimize
from skopt.space import Categorical, Integer
from skopt.utils import use_named_args

from src.evaluation import TestQuestion
from src.experiment import run_single_experiment, ExperimentOutcome
from src.embedding import clear_embedding_cache


# ── Data Models ──────────────────────────────────────────────


@dataclass
class SearchSpace:
    """Defines the parameter search space."""

    embedding_models: list[str]
    chunk_sizes: list[int]
    top_k_values: list[int]
    use_reranker_options: list[bool]


@dataclass
class ParameterPoint:
    """A single point in the parameter space."""

    embedding_model: str
    chunk_size: int
    top_k: int
    use_reranker: bool

    @property
    def label(self) -> str:
        reranker_label = "on" if self.use_reranker else "off"
        return f"{self.embedding_model}/chunk={self.chunk_size}/topk={self.top_k}/reranker={reranker_label}"


@dataclass
class OptimizationResult:
    """Result from Bayesian optimization."""

    best_point: ParameterPoint
    best_score: float
    best_metrics: dict[str, float] = field(default_factory=dict)
    all_evaluated: list[tuple[ParameterPoint, dict[str, float]]] = field(
        default_factory=list
    )
    total_evaluations: int = 0
    total_time_s: float = 0.0


# ── Bayesian Optimizer ──────────────────────────────────────


class BayesianOptimizer:
    """Bayesian optimization for RAG hyperparameter search.

    Uses a Gaussian Process surrogate model with Expected Improvement
    acquisition function to efficiently explore the configuration space.

    Usage:
        space = SearchSpace(
            embedding_models=["bge-m3"],
            chunk_sizes=[256, 512, 1024],
            top_k_values=[3, 5, 10],
            use_reranker_options=[True, False],
        )
        optimizer = BayesianOptimizer(space, n_initial=5, n_iterations=15)
        result = optimizer.optimize(test_questions, documents_dir, cache)
    """

    def __init__(
        self,
        search_space: SearchSpace,
        objective_metric: str = "recall_at_5",
        n_initial: int = 5,
        n_iterations: int = 15,
        reranker_model: str = "bge-reranker-v2-m3",
        random_state: int = 42,
    ):
        self.search_space = search_space
        self.objective_metric = objective_metric
        self.n_initial = n_initial
        self.n_iterations = n_iterations
        self.reranker_model = reranker_model
        self.random_state = random_state
        self._all_combinations = self._enumerate_all()
        self._evaluated: set[str] = set()

        # Build skopt dimensions
        self._dimensions, self._dim_names = self._build_skopt_dimensions()

        logger.info(
            f"BayesianOptimizer: space={len(self._all_combinations)} combinations, "
            f"objective={objective_metric}, n_initial={n_initial}, n_iterations={n_iterations}"
        )

    def _enumerate_all(self) -> list[ParameterPoint]:
        """Enumerate all possible parameter combinations."""
        points = []
        for model in self.search_space.embedding_models:
            for chunk_size in self.search_space.chunk_sizes:
                for top_k in self.search_space.top_k_values:
                    for use_reranker in self.search_space.use_reranker_options:
                        points.append(
                            ParameterPoint(
                                embedding_model=model,
                                chunk_size=chunk_size,
                                top_k=top_k,
                                use_reranker=use_reranker,
                            )
                        )
        return points

    def _build_skopt_dimensions(self):
        """Build skopt dimensions from search space.

        Maps discrete/categorical parameters to skopt dimensions.
        If only one option exists for a dimension, it's treated as constant.
        """
        dims = []
        names = []

        # Embedding model as categorical
        if len(self.search_space.embedding_models) > 1:
            dims.append(Categorical(self.search_space.embedding_models, name="embedding_model"))
            names.append("embedding_model")

        # Chunk size as integer or categorical
        if len(self.search_space.chunk_sizes) > 1:
            dims.append(Categorical(self.search_space.chunk_sizes, name="chunk_size"))
            names.append("chunk_size")

        # Top-K as integer
        if len(self.search_space.top_k_values) > 1:
            dims.append(Categorical(self.search_space.top_k_values, name="top_k"))
            names.append("top_k")

        # Reranker as boolean categorical
        if len(self.search_space.use_reranker_options) > 1:
            dims.append(
                Categorical(self.search_space.use_reranker_options, name="use_reranker")
            )
            names.append("use_reranker")

        # If no dimensions are variable, add a dummy dimension
        if not dims:
            dims.append(Categorical(["fixed"], name="_fixed"))
            names.append("_fixed")

        return dims, names

    def _vector_to_point(self, x: list) -> ParameterPoint:
        """Convert skopt vector back to ParameterPoint."""
        defaults = {
            "embedding_model": self.search_space.embedding_models[0],
            "chunk_size": self.search_space.chunk_sizes[0],
            "top_k": self.search_space.top_k_values[0],
            "use_reranker": self.search_space.use_reranker_options[0],
        }
        # Update from named result
        for i, name in enumerate(self._dim_names):
            if i < len(x):
                val = x[i]
                if name == "use_reranker":
                    val = bool(val)
                elif name == "chunk_size":
                    val = int(val)
                elif name == "top_k":
                    val = int(val)
                defaults[name] = val

        return ParameterPoint(
            embedding_model=defaults["embedding_model"],
            chunk_size=int(defaults["chunk_size"]),
            top_k=int(defaults["top_k"]),
            use_reranker=bool(defaults["use_reranker"]),
        )

    def optimize(
        self,
        test_questions: list[TestQuestion],
        documents_dir: str,
        ingestion_cache: dict[str, list],
    ) -> OptimizationResult:
        """Run Bayesian optimization.

        Args:
            test_questions: Test questions for evaluation
            documents_dir: Path to documents
            ingestion_cache: Shared ingestion result cache

        Returns:
            OptimizationResult with best configuration found
        """
        t_start = time.time()
        self._evaluated = set()
        evaluated_points: list[tuple[ParameterPoint, dict[str, float]]] = []

        # If search space is very small, just evaluate all
        if len(self._all_combinations) <= self.n_initial + self.n_iterations:
            logger.info(
                f"Small search space ({len(self._all_combinations)} combos), "
                f"evaluating all directly"
            )
            for point in self._all_combinations:
                metrics = self._evaluate_point(
                    point, test_questions, documents_dir, ingestion_cache
                )
                evaluated_points.append((point, metrics))
                clear_embedding_cache()

        else:
            # Use a deterministic pilot subset for screening, then fully evaluate
            # the finalists. This is successive halving for expensive RAG runs.
            pilot_count = min(len(test_questions), max(12, len(test_questions) // 3))
            pilot_questions = sorted(test_questions, key=lambda q: q.id)[:pilot_count]
            # Run Bayesian optimization with skopt
            @use_named_args(self._dimensions)
            def _objective(**params) -> float:
                # Remove dummy dimension
                params.pop("_fixed", None)

                point = ParameterPoint(
                    embedding_model=params.get("embedding_model", self.search_space.embedding_models[0]),
                    chunk_size=int(params.get("chunk_size", self.search_space.chunk_sizes[0])),
                    top_k=int(params.get("top_k", self.search_space.top_k_values[0])),
                    use_reranker=bool(params.get("use_reranker", self.search_space.use_reranker_options[0])),
                )

                # Check if already evaluated
                point_key = point.label
                if point_key in self._evaluated:
                    # Return previously computed score
                    for p, m in evaluated_points:
                        if p.label == point_key:
                            score = m.get(self.objective_metric, 0)
                            return -score  # skopt minimizes, so negate
                    return 0

                metrics = self._evaluate_point(
                    point, pilot_questions, documents_dir, ingestion_cache
                )
                evaluated_points.append((point, metrics))
                self._evaluated.add(point_key)
                clear_embedding_cache()

                score = metrics.get(self.objective_metric, 0)
                return -score  # skopt minimizes, we want to maximize

            try:
                result = forest_minimize(
                    func=_objective,
                    dimensions=self._dimensions,
                    n_calls=self.n_initial + self.n_iterations,
                    n_initial_points=self.n_initial,
                    random_state=self.random_state,
                    n_jobs=1,  # Sequential to avoid GPU conflicts
                    verbose=False,
                )
                logger.info(
                    f"Bayesian opt complete: {len(result.func_vals)} evaluations, "
                    f"best score: {-result.fun:.4f}"
                )
                finalists = sorted(
                    evaluated_points,
                    key=lambda item: item[1].get(self.objective_metric, 0),
                    reverse=True,
                )[: min(5, len(evaluated_points))]
                finalist_labels = {point.label for point, _ in finalists}
                evaluated_points = [item for item in evaluated_points if item[0].label not in finalist_labels]
                for point, _ in finalists:
                    full_metrics = self._evaluate_point(
                        point, test_questions, documents_dir, ingestion_cache
                    )
                    evaluated_points.append((point, full_metrics))
                    clear_embedding_cache()
            except Exception as e:
                logger.error(f"Staged optimization failed: {e}; using a bounded deterministic fallback")
                remaining_budget = max(1, self.n_initial + self.n_iterations - len(evaluated_points))
                for point in self._all_combinations:
                    if point.label not in self._evaluated:
                        metrics = self._evaluate_point(
                            point, test_questions, documents_dir, ingestion_cache
                        )
                        evaluated_points.append((point, metrics))
                        clear_embedding_cache()
                        remaining_budget -= 1
                        if remaining_budget == 0:
                            break

        # Find best
        best_point = None
        best_score = -float("inf")
        best_metrics = {}

        for point, metrics in evaluated_points:
            score = metrics.get(self.objective_metric, 0)
            if score > best_score:
                best_score = score
                best_point = point
                best_metrics = metrics

        total_time = time.time() - t_start
        logger.info(
            f"Optimization complete: {len(evaluated_points)} evaluations, "
            f"best: {best_point.label if best_point else 'N/A'} = {best_score:.4f}"
        )

        return OptimizationResult(
            best_point=best_point or ParameterPoint("", 0, 0, False),
            best_score=best_score,
            best_metrics=best_metrics,
            all_evaluated=evaluated_points,
            total_evaluations=len(evaluated_points),
            total_time_s=total_time,
        )

    # ── Internal ─────────────────────────────────────────────

    def _evaluate_point(
        self,
        point: ParameterPoint,
        test_questions: list[TestQuestion],
        documents_dir: str,
        ingestion_cache: dict[str, list],
    ) -> dict[str, float]:
        """Run a single experiment for the given point."""
        logger.info(f"Evaluating: {point.label}")

        outcome = run_single_experiment(
            model_name=point.embedding_model,
            chunk_size=point.chunk_size,
            top_k=point.top_k,
            use_reranker=point.use_reranker,
            test_questions=test_questions,
            documents_dir=documents_dir,
            ingestion_cache=ingestion_cache,
            reranker_model=self.reranker_model,
            label_prefix="opt_",
        )

        if outcome.error:
            logger.warning(f"Experiment failed: {point.label} — {outcome.error}")
            return {self.objective_metric: 0.0}

        return outcome.metrics
