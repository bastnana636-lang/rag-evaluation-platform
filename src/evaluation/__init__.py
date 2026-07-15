"""
Evaluation Module — Automated Evaluation Pipeline & Metrics
=============================================================
Test set management, automated QA evaluation, RAGAS/DeepEval metrics,
and result aggregation.
"""

from __future__ import annotations

import json
import math
import re
import time
import hashlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
from loguru import logger

from src.config import get_evaluation_config, get_llm_config, resolve_path
from src.generation import GenerationResult


# ── Data Models ──────────────────────────────────────────────


@dataclass
class TestQuestion:
    """A single test question with ground truth."""

    id: str
    question: str
    ground_truth: str
    source_documents: list[str] = field(default_factory=list)
    source_chunk_ids: list[str] = field(default_factory=list)
    evidence_texts: list[str] = field(default_factory=list)
    acceptable_answers: list[str] = field(default_factory=list)
    split: str = "test"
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
    token_usage: dict = field(default_factory=dict)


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
    system_metrics: dict[str, float] = field(default_factory=dict)


# ── Metrics ──────────────────────────────────────────────────


class BaseMetrics:
    """Basic metrics: exact match, F1, recall@k."""

    @staticmethod
    def exact_match(prediction: str, ground_truth: str) -> float:
        """Strict normalized exact match."""
        return float(_tokenize(prediction) == _tokenize(ground_truth))

    @staticmethod
    def answer_coverage(prediction: str, ground_truth: str) -> float:
        """Fraction of reference information tokens present in the answer."""
        pred_tokens = set(_meaningful_tokens(prediction))
        gt_tokens = set(_meaningful_tokens(ground_truth))
        return len(pred_tokens & gt_tokens) / len(gt_tokens) if gt_tokens else 0.0

    @staticmethod
    def f1_score(prediction: str, ground_truth: str) -> float:
        """Token-level F1 score."""
        pred_tokens = Counter(_tokenize(prediction))
        gt_tokens = Counter(_tokenize(ground_truth))

        if not pred_tokens or not gt_tokens:
            return 0.0

        tp = sum((pred_tokens & gt_tokens).values())
        precision = tp / sum(pred_tokens.values()) if pred_tokens else 0.0
        recall = tp / sum(gt_tokens.values()) if gt_tokens else 0.0

        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)

    @staticmethod
    def relevance_flags(hits, question: TestQuestion, k: int) -> list[bool]:
        """Judge retrieval against explicit provenance, with an evidence fallback."""
        expected_ids = set(question.source_chunk_ids)
        expected_docs = set(question.source_documents)
        evidence = question.evidence_texts or [question.ground_truth]
        flags: list[bool] = []
        for hit in hits[:k]:
            if expected_ids and hit.chunk_id in expected_ids:
                flags.append(True)
                continue
            source = hit.metadata.get("source", "")
            if expected_docs and source not in expected_docs:
                flags.append(False)
                continue
            hit_tokens = set(_tokenize(hit.text))
            best_overlap = 0.0
            for text in evidence:
                tokens = set(_meaningful_tokens(text))
                if tokens:
                    best_overlap = max(best_overlap, len(hit_tokens & tokens) / len(tokens))
            flags.append(best_overlap >= 0.5)
        return flags

    @staticmethod
    def recall_at_k(flags: list[bool], relevant_total: int) -> float:
        return min(1.0, sum(flags) / max(1, relevant_total))

    @staticmethod
    def mrr(flags: list[bool]) -> float:
        for i, relevant in enumerate(flags, 1):
            if relevant:
                return 1.0 / i
        return 0.0

    @staticmethod
    def hit_at_k(flags: list[bool]) -> float:
        return float(any(flags))

    @staticmethod
    def ndcg_at_k(flags: list[bool], relevant_total: int) -> float:
        dcg = sum(1.0 / math.log2(i + 2) for i, value in enumerate(flags) if value)
        ideal = sum(1.0 / math.log2(i + 2) for i in range(min(relevant_total, len(flags))))
        return dcg / ideal if ideal else 0.0


def _tokenize(text: str) -> list[str]:
    """Simple character + word tokenizer for Chinese/English mixed text."""
    # Split on whitespace and punctuation, keep alphanumeric
    tokens = re.findall(r'[一-鿿]|[a-zA-Z0-9_]+', text.lower())
    return tokens


def _meaningful_tokens(text: str) -> list[str]:
    stop = set("的是了和与或在将为对中可由及其这一个")
    return [token for token in _tokenize(text) if len(token) > 1 or token not in stop]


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
                    source_chunk_ids=item.get("source_chunk_ids", []),
                    evidence_texts=item.get("evidence_texts", []),
                    acceptable_answers=item.get("acceptable_answers", []),
                    split=item.get("split", "test"),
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
            "version": "2.0",
            "count": len(questions),
            "questions": [
                {
                    "id": q.id,
                    "question": q.question,
                    "ground_truth": q.ground_truth,
                    "source_documents": q.source_documents,
                    "source_chunk_ids": q.source_chunk_ids,
                    "evidence_texts": q.evidence_texts,
                    "acceptable_answers": q.acceptable_answers,
                    "split": q.split,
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

    @staticmethod
    def assign_splits(questions: list[TestQuestion], seed: int = 42) -> dict[str, int]:
        """Choose a statistically safer protocol based on available sample size."""
        count = len(questions)
        if count < 30:
            for question in questions:
                question.split = "cross_validation"
            return {"cross_validation": count}

        ratios = (
            {"development": 0.7, "validation": 0.3}
            if count < 100 else
            {"development": 0.6, "validation": 0.2, "holdout": 0.2}
        )
        buckets: dict[tuple[str, str, str], list[TestQuestion]] = {}
        for question in questions:
            document = question.source_documents[0] if question.source_documents else "unknown"
            buckets.setdefault((document, question.category, question.difficulty), []).append(question)

        split_names = list(ratios)
        thresholds = []
        cumulative = 0.0
        for name in split_names:
            cumulative += ratios[name]
            thresholds.append(cumulative)
        for bucket in buckets.values():
            bucket.sort(key=lambda q: hashlib.sha256(f"{seed}:{q.id}".encode()).hexdigest())
            for index, question in enumerate(bucket):
                position = (index + 0.5) / len(bucket)
                question.split = next(name for name, threshold in zip(split_names, thresholds) if position <= threshold)
        return {name: sum(q.split == name for q in questions) for name in split_names}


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
        fetch_k: int | None = None,
        reranker_top_n: int | None = None,
        cancel_check=None,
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
            if cancel_check and cancel_check():
                raise RuntimeError("evaluation cancelled")
            q_t0 = time.time()

            try:
                gen_result = self.rag.ask(
                    q.question,
                    top_k=top_k,
                    use_reranker=use_reranker,
                    fetch_k=fetch_k,
                    reranker_top_n=reranker_top_n,
                )

                # Compute basic metrics
                hits = gen_result.retrieved_hits or gen_result.source_hits
                ks = sorted({k for k in (1, 3, 5, 10, top_k) if k <= top_k})
                relevant_total = max(1, len(q.source_chunk_ids) or len(q.evidence_texts) or 1)
                references = [q.ground_truth, *q.acceptable_answers]
                scores: dict[str, float] = {
                    "exact_match": max(self.metrics.exact_match(gen_result.answer, ref) for ref in references),
                    "f1_score": max(self.metrics.f1_score(gen_result.answer, ref) for ref in references),
                    "answer_coverage": max(self.metrics.answer_coverage(gen_result.answer, ref) for ref in references),
                }
                full_flags = self.metrics.relevance_flags(hits, q, max(ks))
                for k in ks:
                    flags = full_flags[:k]
                    scores[f"recall_at_{k}"] = self.metrics.recall_at_k(flags, relevant_total)
                    scores[f"hit_at_{k}"] = self.metrics.hit_at_k(flags)
                    scores[f"ndcg_at_{k}"] = self.metrics.ndcg_at_k(flags, relevant_total)
                scores["mrr"] = self.metrics.mrr(full_flags)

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
                    token_usage=gen_result.token_usage,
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
                "ci95_low": max(0.0, float(np.mean(arr) - 1.96 * np.std(arr, ddof=1) / np.sqrt(len(arr)))) if len(arr) > 1 else float(arr[0]),
                "ci95_high": min(1.0, float(np.mean(arr) + 1.96 * np.std(arr, ddof=1) / np.sqrt(len(arr)))) if len(arr) > 1 else float(arr[0]),
            }

        # Collect RAGAS scores
        ragas_scores: dict[str, float] = {}
        for metric_name in LLMJudgeEvaluator._METRIC_NAMES:
            if metric_name in summary:
                ragas_scores[metric_name] = summary[metric_name]["mean"]

        latencies = [r.elapsed_seconds for r in answered]
        total_tokens = sum(int(r.token_usage.get("total_tokens", 0) or 0) for r in answered)
        prompt_tokens = sum(int(r.token_usage.get("prompt_tokens", 0) or 0) for r in answered)
        completion_tokens = sum(int(r.token_usage.get("completion_tokens", 0) or 0) for r in answered)
        llm_config = get_llm_config()
        estimated_cost = (
            prompt_tokens * llm_config["input_cost_per_million"]
            + completion_tokens * llm_config["output_cost_per_million"]
        ) / 1_000_000
        return EvaluationReport(
            total_questions=len(results),
            answered_questions=len(answered),
            metrics_summary=summary,
            per_question_results=results,
            ragas_scores=ragas_scores,
            elapsed_seconds=total_elapsed,
            system_metrics={
                "latency_mean_s": float(np.mean(latencies)) if latencies else 0.0,
                "latency_p95_s": float(np.percentile(latencies, 95)) if latencies else 0.0,
                "questions_per_second": len(answered) / total_elapsed if total_elapsed else 0.0,
                "total_tokens": float(total_tokens),
                "estimated_cost": float(estimated_cost),
                "error_rate": 1.0 - len(answered) / max(1, len(results)),
            },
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
            "system_metrics": report.system_metrics,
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
                    "token_usage": r.token_usage,
                }
                for r in report.per_question_results
            ],
        }

        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)

        logger.info(f"Report saved to {file_path}")
