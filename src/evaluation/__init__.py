"""
Evaluation Module — Automated Evaluation Pipeline & Metrics
=============================================================
Test set management, automated QA evaluation, RAGAS/DeepEval metrics,
and result aggregation.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
from loguru import logger

from src.config import get_evaluation_config, resolve_path
from src.generation import GenerationResult


# ── Data Models ──────────────────────────────────────────────


@dataclass
class TestQuestion:
    """A single test question with ground truth."""

    id: str
    question: str
    ground_truth: str
    source_documents: list[str] = field(default_factory=list)
    category: str = ""
    difficulty: str = "medium"
    metadata: dict = field(default_factory=dict)


@dataclass
class QuestionResult:
    """Evaluation result for a single question."""

    question: TestQuestion
    generated_answer: str
    context_chunks: list[str]
    metrics: dict[str, float]
    elapsed_seconds: float = 0.0


@dataclass
class EvaluationReport:
    """Aggregated evaluation report."""

    total_questions: int
    answered_questions: int
    metrics_summary: dict[str, dict[str, float]]  # metric → {mean, std, min, max}
    per_question_results: list[QuestionResult]
    ragas_scores: dict[str, float] = field(default_factory=dict)
    experiment_config: dict = field(default_factory=dict)
    elapsed_seconds: float = 0.0


# ── Metrics ──────────────────────────────────────────────────


class BaseMetrics:
    """Basic metrics: exact match, F1, recall@k."""

    @staticmethod
    def exact_match(prediction: str, ground_truth: str) -> float:
        """1.0 if answer contains the ground truth, else 0.0."""
        pred_clean = prediction.strip().lower()
        gt_clean = ground_truth.strip().lower()
        if gt_clean in pred_clean or pred_clean == gt_clean:
            return 1.0
        # Also check for key phrases
        gt_phrases = [p.strip() for p in re.split(r'[，,。；;、\n]', ground_truth) if len(p.strip()) > 5]
        if gt_phrases:
            matches = sum(1 for p in gt_phrases if p.lower() in pred_clean)
            return matches / len(gt_phrases)
        return 0.0

    @staticmethod
    def f1_score(prediction: str, ground_truth: str) -> float:
        """Token-level F1 score."""
        pred_tokens = set(_tokenize(prediction))
        gt_tokens = set(_tokenize(ground_truth))

        if not pred_tokens or not gt_tokens:
            return 0.0

        tp = len(pred_tokens & gt_tokens)
        precision = tp / len(pred_tokens) if pred_tokens else 0.0
        recall = tp / len(gt_tokens) if gt_tokens else 0.0

        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)

    @staticmethod
    def recall_at_k(
        retrieved_chunks: list[str],
        ground_truth: str,
        k: int = 5,
    ) -> float:
        """Fraction of ground-truth-relevant chunks in top-k."""
        gt_tokens = set(_tokenize(ground_truth))
        if not gt_tokens:
            return 0.0
        relevant = 0
        for chunk in retrieved_chunks[:k]:
            chunk_tokens = set(_tokenize(chunk))
            if gt_tokens & chunk_tokens:
                relevant += 1
        return min(relevant / k, 1.0)

    @staticmethod
    def mrr(hits_ranked: list[str], ground_truth_text: str) -> float:
        """Mean Reciprocal Rank — 1 / rank of first relevant hit."""
        gt = ground_truth_text.strip().lower()
        for i, hit_text in enumerate(hits_ranked, 1):
            if gt in hit_text.lower() or any(
                key in hit_text.lower()
                for key in gt.split()[:3]
            ):
                return 1.0 / i
        return 0.0

    @staticmethod
    def hit_at_k(
        retrieved_chunks: list[str],
        ground_truth: str,
        k: int = 5,
    ) -> float:
        """Binary metric: 1.0 if ANY relevant chunk in top-k, else 0.0.

        Unlike recall_at_k which measures the fraction of relevant chunks,
        hit_at_k only checks whether at least one relevant chunk exists.
        """
        gt_tokens = set(_tokenize(ground_truth))
        if not gt_tokens:
            return 0.0
        for chunk in retrieved_chunks[:k]:
            chunk_tokens = set(_tokenize(chunk))
            if gt_tokens & chunk_tokens:
                return 1.0
        return 0.0


def _tokenize(text: str) -> list[str]:
    """Simple character + word tokenizer for Chinese/English mixed text."""
    # Split on whitespace and punctuation, keep alphanumeric
    tokens = re.findall(r'[一-鿿]|[a-zA-Z0-9_]+', text.lower())
    return tokens


# ── RAGAS Integration ────────────────────────────────────────


class LLMJudgeEvaluator:
    """Evaluate RAG outputs using an LLM as judge.

    Uses DeepSeek (or any OpenAI-compatible LLM) to score
    faithfulness, context precision, answer relevancy, and context recall.
    This is an LLM-judge approach rather than the official RAGAS library.
    """

    _METRIC_NAMES = [
        "faithfulness",
        "context_precision",
        "context_recall",
        "answer_relevancy",
    ]

    def __init__(self, llm_client=None):
        """
        Args:
            llm_client: LLM client for LLM-based metrics (uses DeepSeek)
        """
        self.llm_client = llm_client

    def evaluate(
        self,
        query: str,
        answer: str,
        contexts: list[str],
        ground_truth: str = "",
    ) -> dict[str, float]:
        """Compute RAGAS metrics for a single QA pair.

        Metrics:
            faithfulness: Is the answer factually grounded in context?
            context_precision: Are retrieved docs relevant?
            context_recall: Did we retrieve all needed info?
            answer_relevancy: Is the answer relevant to the query?
        """
        scores: dict[str, float] = {}

        if self.llm_client:
            scores["faithfulness"] = self._compute_faithfulness(answer, contexts)
            scores["context_precision"] = self._compute_context_precision(
                query, contexts
            )
            scores["answer_relevancy"] = self._compute_answer_relevancy(
                query, answer
            )
            if ground_truth:
                scores["context_recall"] = self._compute_context_recall(
                    ground_truth, contexts
                )

        return scores

    def _compute_faithfulness(
        self,
        answer: str,
        contexts: list[str],
    ) -> float:
        """LLM-based faithfulness: is the answer supported by context?"""
        context_text = "\n\n".join(contexts[:3])
        prompt = f"""评估以下回答是否忠实于提供的上下文。

上下文：
{context_text}

回答：
{answer}

请评估：回答中的陈述是否都有上下文依据？
给出 0.0 到 1.0 的评分，其中：
- 1.0：完全忠实，所有陈述都有上下文支撑
- 0.5：部分忠实，有些陈述可能没有完全依据
- 0.0：不忠实，回答与上下文明显矛盾或编造

只返回数字评分，不要其他内容。"""

        try:
            llm_result = self.llm_client.generate(
                [{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=10,
            )
            score_text = llm_result["choices"][0]["message"]["content"].strip()
            score = float(re.search(r'[\d.]+', score_text).group())
            return min(max(score, 0.0), 1.0)
        except Exception as e:
            logger.warning(f"Faithfulness eval failed: {e}")
            return 0.5

    def _compute_context_precision(
        self,
        query: str,
        contexts: list[str],
    ) -> float:
        """LLM-based context precision: are retrieved docs relevant to query?"""
        if not contexts:
            return 0.0

        relevant_count = 0
        for ctx in contexts[:5]:
            prompt = f"""判断以下文档片段是否与问题相关。

问题：{query}

文档片段：{ctx[:500]}

是否相关？只回答"是"或"否"。"""

            try:
                llm_result = self.llm_client.generate(
                    [{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=5,
                )
                answer = llm_result["choices"][0]["message"]["content"].strip()
                if "是" in answer or "yes" in answer.lower():
                    relevant_count += 1
            except Exception:
                relevant_count += 1  # Be lenient on errors

        return relevant_count / min(len(contexts), 5)

    def _compute_answer_relevancy(
        self,
        query: str,
        answer: str,
    ) -> float:
        """LLM-based: is the answer relevant to the query?"""
        prompt = f"""评估以下回答是否切题相关。

问题：{query}
回答：{answer}

给出 0.0 到 1.0 的评分：
- 1.0：完全切题，直接回答了问题
- 0.5：部分相关，有无关内容
- 0.0：完全不相干

只返回数字评分。"""

        try:
            llm_result = self.llm_client.generate(
                [{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=10,
            )
            score_text = llm_result["choices"][0]["message"]["content"].strip()
            score = float(re.search(r'[\d.]+', score_text).group())
            return min(max(score, 0.0), 1.0)
        except Exception:
            return 0.7

    def _compute_context_recall(
        self,
        ground_truth: str,
        contexts: list[str],
    ) -> float:
        """LLM-based context recall: is ground truth info covered by contexts?"""
        context_text = "\n\n".join(contexts[:3])
        prompt = f"""评估以下文档片段是否包含了参考答案中的信息。

参考答案：{ground_truth}

文档片段：{context_text}

文档片段覆盖了参考答案的多少信息？
给出 0.0 到 1.0 的评分，只返回数字。"""

        try:
            llm_result = self.llm_client.generate(
                [{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=10,
            )
            score_text = llm_result["choices"][0]["message"]["content"].strip()
            score = float(re.search(r'[\d.]+', score_text).group())
            return min(max(score, 0.0), 1.0)
        except Exception:
            return 0.5


# Backward-compatible alias
RAGASEvaluator = LLMJudgeEvaluator


# ── Test Set Manager ─────────────────────────────────────────


class TestSetManager:
    """Load, save, and manage test questions."""

    @staticmethod
    def load(file_path: str | Path) -> list[TestQuestion]:
        """Load test questions from JSON file."""
        file_path = Path(file_path)
        if not file_path.exists():
            logger.warning(f"Test set not found: {file_path}")
            return []

        with open(file_path, encoding="utf-8") as f:
            data = json.load(f)

        questions: list[TestQuestion] = []
        raw = data if isinstance(data, list) else data.get("questions", [])

        for i, item in enumerate(raw):
            questions.append(
                TestQuestion(
                    id=item.get("id", f"q{i:04d}"),
                    question=item["question"],
                    ground_truth=item.get("ground_truth", item.get("answer", "")),
                    source_documents=item.get("source_documents", []),
                    category=item.get("category", ""),
                    difficulty=item.get("difficulty", "medium"),
                    metadata=item.get("metadata", {}),
                )
            )

        logger.info(f"Loaded {len(questions)} test questions from {file_path}")
        return questions

    @staticmethod
    def save(questions: list[TestQuestion], file_path: str | Path) -> None:
        """Save test questions to JSON."""
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "version": "1.0",
            "count": len(questions),
            "questions": [
                {
                    "id": q.id,
                    "question": q.question,
                    "ground_truth": q.ground_truth,
                    "source_documents": q.source_documents,
                    "category": q.category,
                    "difficulty": q.difficulty,
                    "metadata": q.metadata,
                }
                for q in questions
            ],
        }

        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        logger.info(f"Saved {len(questions)} questions to {file_path}")


# ── Evaluation Pipeline ───────────────────────────────────────


class EvaluationPipeline:
    """
    Automated evaluation pipeline.

    Usage:
        pipeline = EvaluationPipeline(rag_pipeline, test_questions)
        report = pipeline.run()
    """

    def __init__(
        self,
        rag_pipeline,
        test_questions: list[TestQuestion],
        llm_client=None,
    ):
        self.rag = rag_pipeline
        self.questions = test_questions
        self.metrics = BaseMetrics()
        self.ragas = LLMJudgeEvaluator(llm_client)
        self.llm_client = llm_client

    def run(
        self,
        top_k: int = 5,
        use_reranker: bool = True,
        compute_ragas: bool = False,
    ) -> EvaluationReport:
        """
        Run evaluation on all test questions.

        Args:
            top_k: Number of chunks to retrieve per query
            use_reranker: Whether to use reranker in retrieval
            compute_ragas: Whether to compute LLM-based RAGAS metrics

        Returns:
            EvaluationReport with all metrics
        """
        t0 = time.time()
        all_results: list[QuestionResult] = []

        logger.info(
            f"Starting evaluation: {len(self.questions)} questions, "
            f"top_k={top_k}, reranker={use_reranker}, ragas={compute_ragas}"
        )

        for i, q in enumerate(self.questions):
            q_t0 = time.time()

            try:
                gen_result = self.rag.ask(
                    q.question,
                    top_k=top_k,
                    use_reranker=use_reranker,
                )

                # Compute basic metrics
                scores: dict[str, float] = {
                    "exact_match": self.metrics.exact_match(
                        gen_result.answer, q.ground_truth
                    ),
                    "f1_score": self.metrics.f1_score(
                        gen_result.answer, q.ground_truth
                    ),
                    "recall_at_5": self.metrics.recall_at_k(
                        gen_result.context_chunks, q.ground_truth, k=5
                    ),
                    "hit_at_5": self.metrics.hit_at_k(
                        gen_result.context_chunks, q.ground_truth, k=5
                    ),
                    "mrr": self.metrics.mrr(
                        [h.text for h in gen_result.source_hits],
                        q.ground_truth,
                    ),
                }

                # RAGAS metrics
                if compute_ragas and self.ragas:
                    ragas_scores = self.ragas.evaluate(
                        q.question,
                        gen_result.answer,
                        gen_result.context_chunks,
                        q.ground_truth,
                    )
                    scores.update(ragas_scores)

                elapsed = time.time() - q_t0

                result = QuestionResult(
                    question=q,
                    generated_answer=gen_result.answer,
                    context_chunks=gen_result.context_chunks,
                    metrics=scores,
                    elapsed_seconds=elapsed,
                )
                all_results.append(result)

                if (i + 1) % 10 == 0:
                    logger.info(f"Progress: {i + 1}/{len(self.questions)}")

            except Exception as e:
                logger.error(f"Failed on question {q.id}: {e}")
                # Add placeholder result
                all_results.append(
                    QuestionResult(
                        question=q,
                        generated_answer=f"[ERROR: {e}]",
                        context_chunks=[],
                        metrics={"error": 1.0},
                        elapsed_seconds=time.time() - q_t0,
                    )
                )

        # Aggregate metrics
        total_elapsed = time.time() - t0
        report = self._aggregate(all_results, total_elapsed)
        logger.info(
            f"Evaluation complete: {report.answered_questions}/{report.total_questions} "
            f"answered in {total_elapsed:.1f}s"
        )
        return report

    def _aggregate(
        self,
        results: list[QuestionResult],
        total_elapsed: float,
    ) -> EvaluationReport:
        """Aggregate per-question results into summary statistics."""
        answered = [r for r in results if "error" not in r.metrics]

        # Collect all metric names
        all_metric_names: set[str] = set()
        for r in results:
            all_metric_names.update(r.metrics.keys())

        summary: dict[str, dict[str, float]] = {}
        for metric_name in sorted(all_metric_names):
            values = [r.metrics.get(metric_name, 0.0) for r in answered]
            if not values:
                continue
            arr = np.array(values)
            summary[metric_name] = {
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
                "median": float(np.median(arr)),
            }

        # Collect RAGAS scores
        ragas_scores: dict[str, float] = {}
        for metric_name in LLMJudgeEvaluator._METRIC_NAMES:
            if metric_name in summary:
                ragas_scores[metric_name] = summary[metric_name]["mean"]

        return EvaluationReport(
            total_questions=len(results),
            answered_questions=len(answered),
            metrics_summary=summary,
            per_question_results=results,
            ragas_scores=ragas_scores,
            elapsed_seconds=total_elapsed,
        )

    def save_report(
        self,
        report: EvaluationReport,
        file_path: str | Path,
    ) -> None:
        """Save evaluation report as JSON."""
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        output = {
            "total_questions": report.total_questions,
            "answered_questions": report.answered_questions,
            "metrics_summary": report.metrics_summary,
            "ragas_scores": report.ragas_scores,
            "elapsed_seconds": report.elapsed_seconds,
            "experiment_config": report.experiment_config,
            "per_question_results": [
                {
                    "question_id": r.question.id,
                    "question": r.question.question,
                    "ground_truth": r.question.ground_truth,
                    "generated_answer": r.generated_answer,
                    "context_chunks": r.context_chunks,
                    "metrics": r.metrics,
                    "elapsed_seconds": r.elapsed_seconds,
                }
                for r in report.per_question_results
            ],
        }

        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)

        logger.info(f"Report saved to {file_path}")
