from pathlib import Path

from src.comparison import ComparisonConfig
from src.evaluation import BaseMetrics, TestQuestion as EvalQuestion, TestSetManager
from src.ingestion import Chunk
from src.retrieval import SearchHit
from src.runtime import PersistentCache, document_fingerprint, stable_hash


def hit(chunk_id: str, text: str = "irrelevant", source: str = "doc.md") -> SearchHit:
    return SearchHit(chunk_id, "doc", text, 1.0, 1, {"source": source})


def test_relevance_prefers_explicit_chunk_provenance():
    question = EvalQuestion(
        id="q1", question="question", ground_truth="answer",
        source_chunk_ids=["expected"], evidence_texts=["answer evidence"],
    )
    flags = BaseMetrics.relevance_flags(
        [hit("wrong", "unrelated material"), hit("expected", "nothing")], question, 2
    )
    assert flags == [False, True]
    assert BaseMetrics.mrr(flags) == 0.5
    assert BaseMetrics.hit_at_k(flags) == 1.0


def test_evidence_fallback_supports_alternative_chunking():
    question = EvalQuestion(
        id="q1", question="question", ground_truth="specific answer",
        source_chunk_ids=["old-chunk"], evidence_texts=["specific answer evidence"],
    )
    assert BaseMetrics.relevance_flags(
        [hit("new-chunk", "specific answer evidence")], question, 1
    ) == [True]


def test_dynamic_recall_uses_relevant_count_not_requested_k():
    assert BaseMetrics.recall_at_k([True, False, True], relevant_total=2) == 1.0


def test_small_testset_uses_cross_validation_protocol():
    questions = [EvalQuestion(str(i), f"q{i}", "a") for i in range(10)]
    summary = TestSetManager.assign_splits(questions)
    assert summary == {"cross_validation": 10}
    assert {question.split for question in questions} == {"cross_validation"}


def test_large_testset_reserves_holdout():
    questions = [
        EvalQuestion(str(i), f"q{i}", "a", category="fact", difficulty="medium")
        for i in range(120)
    ]
    summary = TestSetManager.assign_splits(questions)
    assert summary["holdout"] > 0
    assert sum(summary.values()) == 120


def test_comparison_counts_reranker_variants():
    config = ComparisonConfig(
        embedding_models=["a"], chunk_sizes=[256], top_k_values=[3, 5],
        use_reranker_options=[False, True], test_questions=[],
        fetch_k_multipliers=[2, 3], reranker_models=["r1", "r2"],
        reranker_top_n_values=[2],
    )
    assert config.total_experiments == 10


def test_document_fingerprint_changes_with_content(tmp_path: Path):
    file = tmp_path / "doc.txt"
    file.write_text("one")
    first = document_fingerprint(tmp_path)
    file.write_text("two")
    assert document_fingerprint(tmp_path) != first


def test_stable_hash_ignores_mapping_order():
    assert stable_hash({"a": 1, "b": 2}) == stable_hash({"b": 2, "a": 1})
