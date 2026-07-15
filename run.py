#!/usr/bin/env python3
"""
RAG Evaluation Platform — CLI Entry Point
============================================

Usage:
    # Start the API server
    python run.py serve

    # Run full ingestion pipeline
    python run.py ingest [--chunk-size 512] [--overlap 50]

    # Build vector index
    python run.py index [--embedding bge-m3]

    # Ask a question via CLI
    python run.py ask "What is LangGraph?"

    # Run evaluation on the test set
    python run.py evaluate [--top-k 5] [--reranker]

    # Run full benchmark
    python run.py benchmark

    # Run a specific benchmark
    python run.py benchmark --type embedding
    python run.py benchmark --type chunk
    python run.py benchmark --type reranker
"""

import sys
import argparse
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from loguru import logger


def cmd_serve(args):
    """Start the FastAPI server."""
    import uvicorn
    from src.config import get_settings

    settings = get_settings()
    host = args.host or settings.api_host
    port = args.port or settings.api_port
    workers = args.workers or settings.api_workers

    if args.dev and workers != 1:
        raise SystemExit("--dev cannot be combined with multiple workers")
    if workers != 1:
        raise SystemExit(
            "API_WORKERS must remain 1: model state is process-local. "
            "Scale background evaluation workers instead of API workers."
        )
    if settings.app_env == "production" and not settings.deepseek_api_key:
        raise SystemExit("DEEPSEEK_API_KEY is required when APP_ENV=production")

    logger.info(
        "Starting {} server on {}:{} (workers={}, reload={})",
        settings.app_env,
        host,
        port,
        workers,
        args.dev,
    )
    uvicorn.run(
        "src.api.main:app",
        host=host,
        port=port,
        reload=args.dev,
        workers=workers,
        log_level=args.log_level or settings.log_level,
        proxy_headers=settings.proxy_headers,
        forwarded_allow_ips=settings.forwarded_allow_ips,
    )


def cmd_ingest(args):
    """Run document ingestion."""
    from src.ingestion import run_ingestion
    from src.config import resolve_path

    source_dir = args.source or str(resolve_path("agent_docs"))
    logger.info(f"Ingesting documents from: {source_dir}")

    results = run_ingestion(
        source_dir=source_dir,
        chunk_size=args.chunk_size,
        chunk_overlap=args.overlap,
    )

    for r in results:
        print(f"  {r.document.filename}: {r.chunk_count} chunks ({r.document.char_count} chars)")

    total_chunks = sum(r.chunk_count for r in results)
    print(f"\nTotal: {len(results)} documents, {total_chunks} chunks")


def cmd_index(args):
    """Build FAISS vector index."""
    from src.ingestion import run_ingestion
    from src.embedding import create_embedding
    from src.retrieval import build_index_from_results
    from src.config import resolve_path

    logger.info(f"Building index with embedding: {args.embedding}")

    # Ingest
    results = run_ingestion(
        chunk_size=args.chunk_size,
        chunk_overlap=args.overlap,
    )

    if not results:
        logger.error("No documents found")
        return

    # Embed and build
    embedding = create_embedding(args.embedding)
    index = build_index_from_results(embedding, results)

    # Save
    index_path = resolve_path("data/vector_store/index")
    index.save(str(index_path))

    print(f"\nIndex built: {index.count} vectors")
    print(f"Embedding model: {args.embedding}")
    print(f"Saved to: data/vector_store/")


def cmd_ask(args):
    """Ask a question via CLI."""
    from src.embedding import create_embedding
    from src.retrieval import FAISSVectorStore, Reranker, RetrievalPipeline
    from src.generation import DeepSeekClient, RAGPipeline
    from src.config import resolve_path, get_settings

    settings = get_settings()

    # Load index
    embedding = create_embedding(args.embedding)
    index_path = resolve_path("data/vector_store/index")
    index = FAISSVectorStore(dimension=embedding.dimension)
    index.load(str(index_path))

    if index.count == 0:
        logger.error("Index is empty. Run 'python run.py index' first.")
        return

    # Reranker
    reranker = Reranker() if args.reranker else None

    # Pipelines
    retrieval = RetrievalPipeline(index, embedding, reranker)
    llm = DeepSeekClient()
    rag = RAGPipeline(retrieval, llm)

    result = rag.ask(args.question, top_k=args.top_k, use_reranker=args.reranker)

    print(f"\n{'='*60}")
    print(f"Q: {result.query}")
    print(f"{'='*60}")
    print(f"A: {result.answer}")
    print(f"\n{'─'*60}")
    print(f"Sources ({len(result.source_hits)}):")
    for hit in result.source_hits[:args.top_k]:
        source = hit.metadata.get("source", "unknown")
        print(f"  [{hit.rank}] {source} (score: {hit.score:.3f})")
    print(f"\nModel: {result.model} | Time: {result.elapsed_seconds:.1f}s")
    print(f"Tokens: {result.token_usage.get('total_tokens', '?')}")


def cmd_evaluate(args):
    """Run evaluation on the test set."""
    from src.embedding import create_embedding
    from src.retrieval import FAISSVectorStore, Reranker, RetrievalPipeline
    from src.generation import DeepSeekClient, RAGPipeline
    from src.evaluation import EvaluationPipeline, TestSetManager
    from src.config import resolve_path

    # Load test set
    testset_path = resolve_path("data/testset/questions.json")
    questions = TestSetManager.load(testset_path)

    if not questions:
        logger.error("No test questions found")
        return

    logger.info(f"Loaded {len(questions)} test questions")

    # Load index
    embedding = create_embedding(args.embedding)
    index_path = resolve_path("data/vector_store/index")
    index = FAISSVectorStore(dimension=embedding.dimension)
    index.load(str(index_path))

    if index.count == 0:
        logger.error("Index is empty. Run 'python run.py index' first.")
        return

    # Setup
    reranker = Reranker() if args.reranker else None
    retrieval = RetrievalPipeline(index, embedding, reranker)
    llm = DeepSeekClient()
    rag = RAGPipeline(retrieval, llm)

    # Evaluate
    eval_pipeline = EvaluationPipeline(rag, questions, llm)
    report = eval_pipeline.run(
        top_k=args.top_k,
        use_reranker=args.reranker,
        compute_ragas=args.ragas,
    )

    # Print summary
    print(f"\n{'='*60}")
    print(f"EVALUATION REPORT")
    print(f"{'='*60}")
    print(f"Questions: {report.answered_questions}/{report.total_questions} answered")
    print(f"\nMetrics Summary:")
    for metric, stats in report.metrics_summary.items():
        print(f"  {metric:25s}: mean={stats['mean']:.3f}  std={stats['std']:.3f}  median={stats['median']:.3f}")
    print(f"\nTime: {report.elapsed_seconds:.1f}s")

    # Save
    import time
    report_path = resolve_path(f"data/results/eval_{time.strftime('%Y%m%d_%H%M%S')}.json")
    eval_pipeline.save_report(report, report_path)


def cmd_benchmark(args):
    """Run benchmark experiments."""
    from src.evaluation import TestSetManager
    from src.benchmark import BenchmarkRunner, save_benchmark_report
    from src.config import resolve_path

    # Load test set
    testset_path = resolve_path("data/testset/questions.json")
    questions = TestSetManager.load(testset_path)

    if not questions:
        logger.error("No test questions found")
        return

    runner = BenchmarkRunner(questions)

    import time
    timestamp = time.strftime("%Y%m%d_%H%M%S")

    if args.type == "embedding" or args.type == "all":
        logger.info("=" * 60)
        logger.info("EMBEDDING BENCHMARK")
        logger.info("=" * 60)
        models = args.models.split(",") if args.models else None
        report = runner.run_embedding_benchmark(models)
        path = resolve_path(f"data/results/benchmark_embedding_{timestamp}.json")
        save_benchmark_report(report, path)
        print(f"\nBest embedding model: {report.best_config}")

    if args.type == "chunk" or args.type == "all":
        logger.info("=" * 60)
        logger.info("CHUNK SIZE BENCHMARK")
        logger.info("=" * 60)
        sizes = [int(s) for s in args.sizes.split(",")] if args.sizes else None
        report = runner.run_chunk_benchmark(sizes)
        path = resolve_path(f"data/results/benchmark_chunk_{timestamp}.json")
        save_benchmark_report(report, path)
        print(f"\nBest chunk size: {report.best_config}")

    if args.type == "reranker" or args.type == "all":
        logger.info("=" * 60)
        logger.info("RERANKER BENCHMARK")
        logger.info("=" * 60)
        report = runner.run_reranker_benchmark()
        path = resolve_path(f"data/results/benchmark_reranker_{timestamp}.json")
        save_benchmark_report(report, path)
        print(f"\nBest reranker config: {report.best_config}")


# ── CLI Parser ───────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="RAG Evaluation Platform CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # serve
    p_serve = subparsers.add_parser("serve", help="Start API server")
    p_serve.add_argument("--host", help="Bind host (defaults to API_HOST)")
    p_serve.add_argument("--port", type=int, help="Server port")
    p_serve.add_argument("--dev", action="store_true", help="Enable auto-reload")
    p_serve.add_argument("--workers", type=int, help="Worker process count")
    p_serve.add_argument(
        "--log-level",
        choices=["critical", "error", "warning", "info", "debug", "trace"],
        help="Uvicorn log level",
    )

    # ingest
    p_ingest = subparsers.add_parser("ingest", help="Run document ingestion")
    p_ingest.add_argument("--source", help="Documents directory")
    p_ingest.add_argument("--chunk-size", type=int, default=512)
    p_ingest.add_argument("--overlap", type=int, default=50)

    # index
    p_index = subparsers.add_parser("index", help="Build vector index")
    p_index.add_argument("--embedding", default="bge-m3")
    p_index.add_argument("--chunk-size", type=int, default=512)
    p_index.add_argument("--overlap", type=int, default=50)

    # ask
    p_ask = subparsers.add_parser("ask", help="Ask a question")
    p_ask.add_argument("question", help="The question to ask")
    p_ask.add_argument("--embedding", default="bge-m3")
    p_ask.add_argument("--top-k", type=int, default=5)
    p_ask.add_argument("--reranker", action="store_true")

    # evaluate
    p_eval = subparsers.add_parser("evaluate", help="Run evaluation")
    p_eval.add_argument("--embedding", default="bge-m3")
    p_eval.add_argument("--top-k", type=int, default=5)
    p_eval.add_argument("--reranker", action="store_true")
    p_eval.add_argument("--ragas", action="store_true")

    # benchmark
    p_bench = subparsers.add_parser("benchmark", help="Run benchmarks")
    p_bench.add_argument("--type", choices=["embedding", "chunk", "reranker", "all"], default="all")
    p_bench.add_argument("--models", help="Comma-separated embedding models")
    p_bench.add_argument("--sizes", help="Comma-separated chunk sizes")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    # Dispatch
    commands = {
        "serve": cmd_serve,
        "ingest": cmd_ingest,
        "index": cmd_index,
        "ask": cmd_ask,
        "evaluate": cmd_evaluate,
        "benchmark": cmd_benchmark,
    }

    cmd = commands.get(args.command)
    if cmd:
        cmd(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
