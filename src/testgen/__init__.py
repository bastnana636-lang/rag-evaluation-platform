"""
Test Generation Module — Auto-generate evaluation QA pairs from chunks
==========================================================================
Uses LLM (DeepSeek) to generate diverse test questions with ground truth
from document chunks. Supports 3 question types and 3 difficulty levels.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger

from src.ingestion import Chunk, IngestionResult
from src.generation import DeepSeekClient


# ── Data Models ──────────────────────────────────────────────


@dataclass
class TestGenConfig:
    """Configuration for test set generation."""

    question_count: int = 20
    question_types: list[str] = field(
        default_factory=lambda: ["factual", "reasoning", "definition"]
    )
    difficulty_distribution: dict[str, float] = field(
        default_factory=lambda: {"easy": 0.3, "medium": 0.5, "hard": 0.2}
    )
    chunk_sample_size: int = 50
    batch_size: int = 3  # chunks per LLM call
    random_seed: int = 42


@dataclass
class GeneratedQuestion:
    """A single auto-generated test question."""

    question: str
    ground_truth: str
    category: str  # question type: factual / reasoning / definition
    difficulty: str  # easy / medium / hard
    source_chunk_id: str = ""
    question_type: str = ""
    evidence_text: str = ""
    source_document: str = ""


# ── Test Generation Engine ───────────────────────────────────


class TestGenEngine:
    """Generate test questions from document chunks using LLM.

    Usage:
        engine = TestGenEngine(llm_client)
        questions = engine.generate_from_chunks(chunks, config)
    """

    _TYPE_PROMPTS = {
        "factual": """你是一个测试题生成器。基于提供的文档片段，生成事实型问题。
事实型问题要求从文档中提取具体的事实、数据、参数或配置信息来回答。

要求：
- 问题必须能从文档片段中找到明确答案
- 答案应该具体、准确
- 问题难度：{difficulty}

文档片段：
{chunks}

请生成 {count} 个事实型问题。每题必须返回其唯一主要证据片段 ID 和原文证据。返回 JSON 数组格式：
[{{"question": "问题", "ground_truth": "标准答案", "difficulty": "{difficulty}", "source_chunk_id": "片段ID", "evidence_text": "支持答案的原文"}}]

只返回 JSON，不要其他内容。""",

        "reasoning": """你是一个测试题生成器。基于提供的文档片段，生成推理型问题。
推理型问题要求读者对多个文档片段中的信息进行综合、比较或推断。

要求：
- 问题需要结合多个片段的上下文才能回答
- 答案应该体现推理过程的关键结论
- 问题难度：{difficulty}

文档片段：
{chunks}

请生成 {count} 个推理型问题。返回 JSON 数组格式，并标注主要证据：
[{{"question": "问题", "ground_truth": "标准答案", "difficulty": "{difficulty}", "source_chunk_id": "片段ID", "evidence_text": "支持答案的原文"}}]

只返回 JSON，不要其他内容。""",

        "definition": """你是一个测试题生成器。基于提供的文档片段，生成定义型问题。
定义型问题要求解释文档中提到的概念、术语、框架或机制。

要求：
- 问题应聚焦于关键概念或术语的定义和解释
- 答案应该清晰、准确
- 问题难度：{difficulty}

文档片段：
{chunks}

请生成 {count} 个定义型问题。返回 JSON 数组格式，并标注证据：
[{{"question": "问题", "ground_truth": "标准答案", "difficulty": "{difficulty}", "source_chunk_id": "片段ID", "evidence_text": "支持答案的原文"}}]

只返回 JSON，不要其他内容。"""
    }

    _DIFFICULTY_LABELS = {
        "easy": "简单",
        "medium": "中等",
        "hard": "困难",
    }

    def __init__(self, llm_client: DeepSeekClient | None = None):
        """Initialize the test generation engine.

        Args:
            llm_client: LLM client for question generation (uses DeepSeek)
        """
        self.llm_client = llm_client or DeepSeekClient()

    def generate_from_chunks(
        self,
        chunks: list[Chunk],
        config: TestGenConfig | None = None,
    ) -> list[GeneratedQuestion]:
        """Generate test questions from document chunks.

        Args:
            chunks: Document chunks to generate questions from
            config: Generation configuration

        Returns:
            List of GeneratedQuestion objects
        """
        if config is None:
            config = TestGenConfig()

        if not chunks:
            logger.warning("No chunks provided for test generation")
            return []

        t0 = time.time()
        logger.info(
            f"Generating {config.question_count} questions from "
            f"{min(config.chunk_sample_size, len(chunks))} chunks"
        )

        rng = random.Random(config.random_seed)

        # Sample chunks deterministically
        sample_size = min(config.chunk_sample_size, len(chunks))
        sampled = rng.sample(chunks, sample_size)

        # Compute question type distribution
        type_counts = {}
        for qtype in config.question_types:
            count = max(1, int(config.question_count * (1.0 / len(config.question_types))))
            type_counts[qtype] = count
        # Adjust to match target
        while sum(type_counts.values()) < config.question_count:
            type_counts[config.question_types[0]] += 1

        # Compute difficulty distribution
        diff_counts = {}
        for diff, ratio in config.difficulty_distribution.items():
            diff_counts[diff] = max(1, int(config.question_count * ratio))

        all_questions: list[GeneratedQuestion] = []

        # Generate questions per type
        for qtype, count in type_counts.items():
            if count <= 0:
                continue

            questions = self._generate_for_type(
                qtype, count, sampled, config, rng
            )
            all_questions.extend(questions)

        # Deduplicate
        all_questions = self._deduplicate(all_questions)
        all_questions = self._quality_filter(all_questions)

        # Trim to target count
        all_questions = all_questions[: config.question_count]

        elapsed = time.time() - t0
        logger.info(
            f"Generated {len(all_questions)} questions in {elapsed:.1f}s"
        )
        return all_questions

    # ── Internal ─────────────────────────────────────────────

    def _generate_for_type(
        self,
        qtype: str,
        count: int,
        chunks: list[Chunk],
        config: TestGenConfig,
        rng: random.Random,
    ) -> list[GeneratedQuestion]:
        """Generate questions of a specific type."""
        questions: list[GeneratedQuestion] = []

        # Batch chunks for efficiency
        batch_size = config.batch_size
        diff_choices = list(config.difficulty_distribution.keys())
        diff_weights = list(config.difficulty_distribution.values())

        for i in range(0, count, max(1, batch_size)):
            batch_count = min(batch_size, count - i)
            # Pick random difficulty for this batch
            difficulty = rng.choices(diff_choices, weights=diff_weights, k=1)[0]

            # Pick random chunks for this batch
            batch_chunks = rng.sample(
                chunks, min(config.batch_size + 2, len(chunks))
            )
            chunk_texts = "\n\n---\n\n".join(
                f"[chunk_id={c.id}] {c.text[:800]}" for c in batch_chunks
            )

            prompt = self._TYPE_PROMPTS.get(qtype, self._TYPE_PROMPTS["factual"]).format(
                chunks=chunk_texts,
                count=batch_count,
                difficulty=self._DIFFICULTY_LABELS.get(difficulty, "中等"),
            )

            try:
                llm_result = self.llm_client.generate(
                    [{"role": "user", "content": prompt}],
                    temperature=0.7,
                    max_tokens=2048,
                )
                raw = llm_result["choices"][0]["message"]["content"].strip()
                parsed = self._parse_llm_response(raw)

                for item in parsed:
                    source_id = item.get("source_chunk_id", "")
                    source_chunk = next((c for c in batch_chunks if c.id == source_id), None)
                    if source_chunk is None:
                        source_chunk = batch_chunks[0] if batch_chunks else None
                    questions.append(
                        GeneratedQuestion(
                            question=item.get("question", "").strip(),
                            ground_truth=item.get("ground_truth", "").strip(),
                            category=qtype,
                            difficulty=item.get("difficulty", difficulty),
                            source_chunk_id=source_chunk.id if source_chunk else "",
                            question_type=qtype,
                            evidence_text=item.get("evidence_text", "").strip() or (source_chunk.text[:800] if source_chunk else ""),
                            source_document=(source_chunk.metadata.get("source", "") if source_chunk else ""),
                        )
                    )

            except Exception as e:
                logger.error(f"Failed to generate {qtype} questions: {e}")
                continue

        return questions

    def _parse_llm_response(self, raw: str) -> list[dict]:
        """Parse LLM JSON response robustly.

        Handles:
        1. Pure JSON array
        2. JSON array inside markdown code fences
        3. Fallback: regex extraction of question/answer pairs
        """
        if not raw:
            return []

        # Try pure JSON
        try:
            data = json.loads(raw)
            if isinstance(data, list):
                return data
            if isinstance(data, dict):
                return [data]
        except json.JSONDecodeError:
            pass

        # Try markdown code fence
        fence_match = re.search(r'```(?:json)?\s*([\s\S]*?)```', raw)
        if fence_match:
            try:
                data = json.loads(fence_match.group(1).strip())
                if isinstance(data, list):
                    return data
            except json.JSONDecodeError:
                pass

        # Try to find JSON array/object embedded in text
        json_match = re.search(r'\[[\s\S]*?\]', raw)
        if json_match:
            try:
                data = json.loads(json_match.group())
                if isinstance(data, list):
                    return data
            except json.JSONDecodeError:
                pass

        # Fallback: regex extraction
        questions = []
        # Pattern: "question": "..." or "问题": "..."
        qa_pairs = re.findall(
            r'(?:question|问题)\s*[:：]\s*["\']?(.+?)["\']?\s*[,，]\s*(?:ground_truth|answer|答案|groundtruth)\s*[:：]\s*["\']?(.+?)["\']?(?:[,，}\]]|$)',
            raw, re.IGNORECASE | re.DOTALL
        )

        for q, a in qa_pairs:
            q_clean = q.strip().strip('\'"')
            a_clean = a.strip().strip('\'"')
            if len(q_clean) > 5 and len(a_clean) > 2:
                questions.append({
                    "question": q_clean,
                    "ground_truth": a_clean,
                    "difficulty": "medium",
                })

        return questions

    @staticmethod
    def _deduplicate(questions: list[GeneratedQuestion]) -> list[GeneratedQuestion]:
        """Remove duplicate questions based on Jaccard similarity."""
        if len(questions) <= 1:
            return questions

        seen: list[set[str]] = []
        unique: list[GeneratedQuestion] = []

        for q in questions:
            q_tokens = set(re.findall(r'[\w一-鿿]+', q.question.lower()))
            if not q_tokens:
                unique.append(q)
                continue

            is_dup = False
            for seen_tokens in seen:
                intersection = q_tokens & seen_tokens
                union = q_tokens | seen_tokens
                if union and len(intersection) / len(union) > 0.8:
                    is_dup = True
                    break

            if not is_dup:
                seen.append(q_tokens)
                unique.append(q)

        removed = len(questions) - len(unique)
        if removed > 0:
            logger.info(f"Deduplicated: removed {removed} similar questions")

        return unique

    @staticmethod
    def _quality_filter(questions: list[GeneratedQuestion]) -> list[GeneratedQuestion]:
        """Reject incomplete, unsupported, or trivially malformed generated items."""
        accepted = []
        for item in questions:
            if len(item.question.strip()) < 6 or len(item.ground_truth.strip()) < 2:
                continue
            if not item.source_chunk_id or not item.evidence_text.strip():
                continue
            answer_tokens = set(re.findall(r'[一-鿿]|[a-zA-Z0-9_]+', item.ground_truth.lower()))
            evidence_tokens = set(re.findall(r'[一-鿿]|[a-zA-Z0-9_]+', item.evidence_text.lower()))
            if answer_tokens and len(answer_tokens & evidence_tokens) / len(answer_tokens) < 0.25:
                continue
            accepted.append(item)
        if len(accepted) != len(questions):
            logger.info("Quality filter kept {}/{} generated questions", len(accepted), len(questions))
        return accepted


# ── Convenience Functions ────────────────────────────────────


def _generate_question_id(question: str, index: int) -> str:
    """Generate a stable question ID."""
    hash_hex = hashlib.sha256(
        f"{question}_{index}".encode("utf-8")
    ).hexdigest()[:12]
    return f"gen_{hash_hex}"
