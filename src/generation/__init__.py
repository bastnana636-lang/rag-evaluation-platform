"""
Generation Module — DeepSeek LLM Integration
==============================================
Context-aware answer generation with DeepSeek API.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import httpx
from loguru import logger

from src.config import get_llm_config
from src.retrieval import SearchResult, SearchHit


# ── Data Models ──────────────────────────────────────────────


@dataclass
class GenerationResult:
    """Result of a generation call."""

    query: str
    answer: str
    context_chunks: list[str]
    source_hits: list[SearchHit]
    model: str
    token_usage: dict
    elapsed_seconds: float = 0.0


# ── Prompt Templates ─────────────────────────────────────────


SYSTEM_PROMPT = """你是一个专业的技术文档助手。你的回答基于提供的文档内容，确保准确性和可追溯性。

重要规则：
1. 只根据提供的文档内容回答问题，不要编造信息
2. 如果文档中没有相关信息，请明确说明"根据提供的文档，没有找到相关信息"
3. 回答时引用具体的文档来源
4. 保持专业、精准、简洁的风格
5. 使用中文回答"""


QA_PROMPT_TEMPLATE = """根据以下文档内容回答问题：

{context}

问题：{question}

请提供准确、有依据的回答，并在适当的地方标注信息来源。"""


def build_context(hits: list[SearchHit], max_chunks: int = 5) -> str:
    """Build context string from search hits."""
    context_parts: list[str] = []
    for i, hit in enumerate(hits[:max_chunks], 1):
        source = hit.metadata.get("source", "unknown")
        context_parts.append(
            f"[文档 {i}: {source}]\n{hit.text}\n"
        )
    return "\n".join(context_parts)


# ── DeepSeek Client ──────────────────────────────────────────


class DeepSeekClient:
    """Async HTTP client for DeepSeek API (OpenAI-compatible)."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ):
        llm_config = get_llm_config()
        self.api_key = api_key or llm_config["api_key"]
        self.base_url = (base_url or llm_config["base_url"]).rstrip("/")
        self.model = model or llm_config["model"]
        self.temperature = llm_config["temperature"]
        self.max_tokens = llm_config["max_tokens"]

        if not self.api_key:
            logger.warning("DeepSeek API key not configured")

    def generate(
        self,
        messages: list[dict],
        temperature: float | None = None,
        max_tokens: int | None = None,
        stream: bool = False,
    ) -> dict:
        """Send a chat completion request.

        Args:
            messages: OpenAI-format message list
            temperature: Override default temperature
            max_tokens: Override default max_tokens
            stream: Whether to stream the response

        Returns:
            API response dict with 'choices', 'usage', etc.
        """
        url = f"{self.base_url}/v1/chat/completions"

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature if temperature is not None else self.temperature,
            "max_tokens": max_tokens or self.max_tokens,
            "stream": stream,
        }

        response = httpx.post(url, headers=headers, json=payload, timeout=120.0)
        data = response.json()
        if response.status_code != 200:
            error_msg = data.get("error", {}).get("message", str(data))
            raise RuntimeError(
                f"DeepSeek API error (HTTP {response.status_code}): {error_msg}"
            )
        return data

    def generate_answer(
        self,
        query: str,
        context_hits: list[SearchHit],
        system_prompt: str | None = None,
        max_context_chunks: int = 5,
    ) -> GenerationResult:
        """Generate an answer using RAG context.

        Args:
            query: User question
            context_hits: Retrieved context chunks
            system_prompt: Custom system prompt (uses default if None)
            max_context_chunks: Max chunks to include in context

        Returns:
            GenerationResult with answer and metadata
        """
        t0 = time.time()

        context = build_context(context_hits, max_context_chunks)
        prompt = QA_PROMPT_TEMPLATE.format(context=context, question=query)

        messages = [
            {"role": "system", "content": system_prompt or SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]

        response = self.generate(messages)

        answer = response["choices"][0]["message"]["content"]
        usage = response.get("usage", {})
        elapsed = time.time() - t0

        logger.info(
            f"DeepSeek [{self.model}]: "
            f"generated {len(answer)} chars in {elapsed:.1f}s "
            f"(tokens: {usage.get('total_tokens', '?')})"
        )

        return GenerationResult(
            query=query,
            answer=answer,
            context_chunks=[h.text for h in context_hits[:max_context_chunks]],
            source_hits=context_hits[:max_context_chunks],
            model=self.model,
            token_usage=usage,
            elapsed_seconds=elapsed,
        )


# ── RAG Pipeline ─────────────────────────────────────────────


class RAGPipeline:
    """Complete RAG pipeline: retrieve → generate."""

    def __init__(
        self,
        retrieval_pipeline,
        llm_client: DeepSeekClient,
    ):
        self.retrieval = retrieval_pipeline
        self.llm = llm_client

    def ask(
        self,
        query: str,
        top_k: int = 5,
        use_reranker: bool = True,
    ) -> GenerationResult:
        """Full RAG query: search + generate answer."""
        search_result = self.retrieval.search(
            query, top_k=top_k, use_reranker=use_reranker
        )
        return self.llm.generate_answer(query, search_result.hits)

    def ask_batch(
        self,
        queries: list[str],
        top_k: int = 5,
        use_reranker: bool = True,
    ) -> list[GenerationResult]:
        """Run RAG pipeline on multiple queries."""
        results: list[GenerationResult] = []
        for query in queries:
            results.append(self.ask(query, top_k, use_reranker))
        return results
