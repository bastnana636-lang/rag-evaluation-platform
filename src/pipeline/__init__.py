"""
Pipeline Module — One-Click Auto-Optimization
================================================
Orchestrates the full RAG optimization workflow:
  1. Upload files to isolated session directory
  2. Document parsing (only from session directory)
  3. Auto test set generation (saved to isolated file)
  4. Multi-experiment comparison (all model combinations)
  5. Best configuration recommendation

Key design: each pipeline run operates on a user-uploaded folder only,
never touching the global agent_docs/ nor the shared questions.json.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger

from src.config import resolve_path, get_settings
from src.ingestion import IngestionPipeline
from src.testgen import TestGenEngine, TestGenConfig
from src.evaluation import TestQuestion, TestSetManager
from src.comparison import ComparisonRunner, ComparisonConfig, save_comparison_report
from src.generation import DeepSeekClient
from src.experiment import run_single_experiment


# ── Data Models ──────────────────────────────────────────────


@dataclass
class PipelineConfig:
    """Configuration for the one-click optimization pipeline.

    embedding_models / chunk_sizes / top_k_values are auto-populated
    at API level to include ALL registered models and options.
    """

    embedding_models: list[str] = field(default_factory=list)
    chunk_sizes: list[int] = field(default_factory=lambda: [256, 512, 1024, 2048])
    top_k_values: list[int] = field(default_factory=lambda: [3, 5, 10, 20])
    testgen_count: int = 20
    compute_ragas: bool = False
    strategy: str = "grid"
    random_seed: int = 42


@dataclass
class PipelineStep:
    """Status of a single pipeline step."""

    name: str
    status: str = "pending"  # pending, running, completed, failed
    message: str = ""
    elapsed_seconds: float = 0.0
    result: dict = field(default_factory=dict)


@dataclass
class PipelineRun:
    """Complete pipeline run state."""

    run_id: str
    config: PipelineConfig
    steps: list[PipelineStep]
    current_step: int = 0
    status: str = "pending"
    best_config: dict = field(default_factory=dict)
    started_at: str = ""
    completed_at: str = ""
    total_time_s: float = 0.0


# ── Auto Pipeline ───────────────────────────────────────────


class AutoPipeline:
    """Orchestrate full RAG optimization from user-uploaded documents.

    Each pipeline run operates on an isolated document set (uploaded
    by the user to a unique session directory). It auto-generates a
    test set from those documents, then runs experiments over ALL
    model combinations to find the best performing configuration.

    Usage:
        config = PipelineConfig(
            embedding_models=["bge-m3", "gte"],
            chunk_sizes=[256, 512, 1024],
            top_k_values=[5, 10],
            testgen_count=20,
            strategy="bayesian",
        )
        pipeline = AutoPipeline()
        result = pipeline.run(config, documents_dir_override="data/uploads/sess_abc123")
        print(f"Best: {result.best_config}")
    """

    def __init__(self, documents_dir: str | None = None):
        settings = get_settings()
        self.documents_dir = documents_dir or str(
            resolve_path(settings.documents_path)
        )
        self._state: dict[str, PipelineRun] = {}

    def run(
        self,
        config: PipelineConfig,
        documents_dir_override: str | None = None,
        cancel_check=None,
        progress_callback=None,
    ) -> PipelineRun:
        """Execute the full optimization pipeline.

        Args:
            config: Pipeline configuration (models, chunk sizes, etc.)
            documents_dir_override: If provided, ONLY ingest from this
                directory (e.g., a user-uploaded session folder).
                Otherwise falls back to self.documents_dir.

        Returns:
            PipelineRun that can be polled for progress via get_run().
        """
        work_dir = documents_dir_override or self.documents_dir
        work_dir_path = Path(work_dir)

        run_id = uuid.uuid4().hex[:8]
        steps = [
            PipelineStep(name="ingest", status="pending"),
            PipelineStep(name="testgen", status="pending"),
            PipelineStep(name="experiment", status="pending"),
            PipelineStep(name="recommend", status="pending"),
        ]

        run = PipelineRun(
            run_id=run_id,
            config=config,
            steps=steps,
            status="running",
            started_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        )
        self._state[run_id] = run

        t_start = time.time()

        def checkpoint(progress: float, message: str) -> None:
            if cancel_check and cancel_check():
                raise RuntimeError("pipeline cancelled")
            if progress_callback:
                progress_callback(progress, message)

        try:
            checkpoint(0.05, "parsing documents")
            # ── Step 1: Ingest documents ────────────────────
            self._update_step(
                run, 0, "running",
                f"正在解析 {work_dir_path.name} 中的文档…"
            )

            checkpoint(0.20, "generating test set")
            t_step = time.time()

            if not work_dir_path.exists() or not list(work_dir_path.iterdir()):
                raise FileNotFoundError(
                    f"文档目录为空或不存在: {work_dir_path}"
                )

            ingestion = IngestionPipeline()
            ingestion_results = ingestion.ingest_directory(work_dir)

            all_chunks = []
            for r in ingestion_results:
                all_chunks.extend(r.chunks)

            doc_count = len(ingestion_results)
            chunk_count = len(all_chunks)

            if not all_chunks:
                raise ValueError("未能从文档中提取任何文本片段，请检查文件内容")

            self._update_step(
                run, 0, "completed",
                f"解析完成: {doc_count} 文档, {chunk_count} 个片段",
                elapsed=time.time() - t_step,
                result={"documents": doc_count, "chunks": chunk_count},
            )

            checkpoint(0.35, "searching configurations")

            # ── Step 2: Generate test set ───────────────────
            self._update_step(run, 1, "running", "正在自动生成测试问题…")
            t_step = time.time()

            testgen_config = TestGenConfig(
                question_count=config.testgen_count,
                question_types=["factual", "reasoning", "definition"],
                difficulty_distribution={"easy": 0.3, "medium": 0.5, "hard": 0.2},
            )

            llm = DeepSeekClient()
            engine = TestGenEngine(llm)
            questions = engine.generate_from_chunks(all_chunks, testgen_config)

            # Convert to TestQuestion — save to PIPELINE-ISOLATED file
            test_questions = []
            for i, q in enumerate(questions):
                test_questions.append(
                    TestQuestion(
                        id=f"pipeline_{run_id}_{i:04d}",
                        question=q.question,
                        ground_truth=q.ground_truth,
                        category=q.category,
                        difficulty=q.difficulty,
                        source_chunk_ids=[q.source_chunk_id] if q.source_chunk_id else [],
                        source_documents=[q.source_document] if q.source_document else [],
                        evidence_texts=[q.evidence_text] if q.evidence_text else [],
                        split="validation",
                    )
                )

            # Save to isolated testset file (NOT merged into questions.json)
            split_summary = TestSetManager.assign_splits(test_questions, config.random_seed)
            isolated_testset_path = resolve_path(
                f"data/testset/pipeline_{run_id}.json"
            )
            TestSetManager.save(test_questions, isolated_testset_path)

            self._update_step(
                run, 1, "completed",
                f"生成了 {len(questions)} 个测试问题",
                elapsed=time.time() - t_step,
                result={
                    "generated": len(questions),
                    "testset_path": str(isolated_testset_path),
                    "evaluation_protocol": split_summary,
                },
            )

            # ── Step 3: Run experiments ─────────────────────
            self._update_step(
                run, 2, "running",
                f"正在评测 {len(config.embedding_models)}×{len(config.chunk_sizes)}×"
                f"{len(config.top_k_values)}×2 = "
                f"{len(config.embedding_models) * len(config.chunk_sizes) * len(config.top_k_values) * 2} 种组合…"
            )
            t_step = time.time()

            development_questions = [q for q in test_questions if q.split in {"development", "cross_validation"}]
            tuning_questions = development_questions or [q for q in test_questions if q.split != "holdout"]
            comparison_config = ComparisonConfig(
                embedding_models=config.embedding_models,
                chunk_sizes=config.chunk_sizes,
                top_k_values=config.top_k_values,
                use_reranker_options=[True, False],
                test_questions=tuning_questions,
                compute_ragas=config.compute_ragas,
                strategy=config.strategy,
                random_seed=config.random_seed,
            )

            # Use the isolated work directory, NOT the global agent_docs
            runner = ComparisonRunner(
                documents_dir=work_dir,
                progress_callback=(
                    lambda done, total, message: checkpoint(
                        0.35 + 0.55 * done / max(1, total), message
                    )
                ),
                cancel_check=cancel_check,
            )
            report = runner.run(comparison_config)

            # Confirm the selected configuration on data not used by the search.
            validation_metrics = {}
            holdout_metrics = {}
            best_cell = next((cell for cell in report.cells if cell.label == report.overall_best), None)
            if best_cell:
                validation_questions = [q for q in test_questions if q.split == "validation"]
                holdout_questions = [q for q in test_questions if q.split == "holdout"]
                verification_cache = {}
                if validation_questions:
                    validation = run_single_experiment(
                        best_cell.embedding_model, best_cell.chunk_size, best_cell.top_k,
                        best_cell.use_reranker, validation_questions, work_dir, verification_cache,
                        random_seed=config.random_seed,
                    )
                    validation_metrics = validation.metrics
                if holdout_questions:
                    holdout = run_single_experiment(
                        best_cell.embedding_model, best_cell.chunk_size, best_cell.top_k,
                        best_cell.use_reranker, holdout_questions, work_dir, verification_cache,
                        random_seed=config.random_seed,
                    )
                    holdout_metrics = holdout.metrics

            # Save comparison report
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            report_path = resolve_path(
                f"data/results/pipeline_{timestamp}.json"
            )
            save_comparison_report(report, report_path)

            self._update_step(
                run, 2, "completed",
                f"完成 {report.total_experiments} 个实验 ({report.total_time_s:.1f}s)",
                elapsed=time.time() - t_step,
                result={
                    "total_experiments": report.total_experiments,
                    "total_time_s": report.total_time_s,
                    "report_path": str(report_path),
                },
            )

            # ── Step 4: Recommend best config ───────────────
            self._update_step(run, 3, "running", "正在分析最优配置…")
            checkpoint(0.92, "validating best configuration")
            t_step = time.time()

            run.best_config = {
                "overall_best": report.overall_best,
                "best_by_metric": report.best_by_metric,
                "total_experiments": report.total_experiments,
                "total_time_s": report.total_time_s,
                "documents_used": doc_count,
                "chunks_used": chunk_count,
                "questions_generated": len(questions),
                "evaluation_protocol": split_summary,
                "validation_metrics": validation_metrics,
                "holdout_metrics": holdout_metrics,
                "report_path": str(report_path),
            }

            self._update_step(
                run, 3, "completed",
                f"最优配置: {report.overall_best}",
                elapsed=time.time() - t_step,
                result=run.best_config,
            )

            run.status = "completed"
            run.total_time_s = time.time() - t_start
            run.completed_at = time.strftime("%Y-%m-%d %H:%M:%S")

            logger.info(
                f"Pipeline {run_id} completed: best={report.overall_best}, "
                f"time={run.total_time_s:.1f}s"
            )

        except Exception as e:
            logger.error(f"Pipeline {run_id} failed: {e}")
            import traceback
            traceback.print_exc()
            current_step_idx = run.current_step
            if 0 <= current_step_idx < len(run.steps):
                self._update_step(
                    run, current_step_idx, "failed",
                    f"步骤失败: {str(e)[:120]}"
                )
            run.status = "failed"
            run.total_time_s = time.time() - t_start

        return run

    def get_run(self, run_id: str) -> PipelineRun | None:
        """Get the current state of a pipeline run."""
        return self._state.get(run_id)

    @property
    def latest_run(self) -> PipelineRun | None:
        """Return the most recently started pipeline run, if any."""
        if not self._state:
            return None
        return max(
            self._state.values(),
            key=lambda r: r.started_at or "",
        )

    # ── Internal ─────────────────────────────────────────────

    @staticmethod
    def _update_step(
        run: PipelineRun,
        step_idx: int,
        status: str,
        message: str,
        elapsed: float = 0.0,
        result: dict | None = None,
    ):
        """Update a pipeline step's state."""
        if 0 <= step_idx < len(run.steps):
            step = run.steps[step_idx]
            step.status = status
            step.message = message
            if elapsed:
                step.elapsed_seconds = elapsed
            if result:
                step.result = result
            run.current_step = step_idx
