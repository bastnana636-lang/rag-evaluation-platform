"""
RAG Evaluation Platform — FastAPI Backend
===========================================
REST API for document management, QA, experiments, and results.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from loguru import logger

from src.config import get_settings, resolve_path, get_chunking_config
from src.ingestion import IngestionPipeline, IngestionResult, Document
from src.embedding import (
    create_embedding,
    list_embedding_models,
    get_all_models,
    get_model_info,
    register_model,
    remove_model,
    _load_custom_models,
)
from src.retrieval import (
    FAISSVectorStore,
    Reranker,
    RetrievalPipeline,
    build_index_from_results,
)
from src.generation import DeepSeekClient, RAGPipeline
from src.evaluation import (
    EvaluationPipeline,
    EvaluationReport,
    TestQuestion,
    TestSetManager,
)
from src.benchmark import BenchmarkRunner, BenchmarkReport, save_benchmark_report
from src.comparison import (
    ComparisonRunner,
    ComparisonConfig,
    ComparisonReport as ComparisonReportType,
    save_comparison_report,
)

# ── App Setup ────────────────────────────────────────────────

app = FastAPI(
    title="RAG Evaluation Platform",
    description="Systematic RAG configuration benchmarking and evaluation",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static frontend files
static_dir = Path(__file__).resolve().parent.parent.parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

settings = get_settings()

# ── Global state (in production, use a proper state manager) ─

_active_index: Optional[FAISSVectorStore] = None
_active_embedding: Optional[Any] = None
_active_reranker: Optional[Reranker] = None
_active_config: dict = {
    "embedding_model": settings.default_embedding_model,
    "chunk_size": settings.default_chunk_size,
    "chunk_overlap": settings.default_chunk_overlap,
    "top_k": settings.default_top_k,
    "use_reranker": False,
}


def _get_rag_pipeline() -> RAGPipeline:
    """Get or create the active RAG pipeline."""
    global _active_index, _active_embedding, _active_reranker, _active_config

    if _active_embedding is None:
        _active_embedding = create_embedding(_active_config["embedding_model"])

    if _active_index is None:
        dim = _active_embedding.dimension
        _active_index = FAISSVectorStore(dimension=dim)
        idx_file = resolve_path("data/vector_store/index")
        if Path(str(idx_file) + ".faiss").exists():
            _active_index.load(str(idx_file))

    if _active_config["use_reranker"] and _active_reranker is None:
        _active_reranker = Reranker()

    retrieval = RetrievalPipeline(
        vector_store=_active_index,
        embedding_model=_active_embedding,
        reranker=_active_reranker if _active_config["use_reranker"] else None,
    )

    llm = DeepSeekClient()
    return RAGPipeline(retrieval, llm)


# ── Pydantic Models ─────────────────────────────────────────


class QuestionRequest(BaseModel):
    question: str
    top_k: int = 5
    use_reranker: bool | None = None


class QARequest(BaseModel):
    questions: list[str]
    top_k: int = 5
    use_reranker: bool | None = None


class ExperimentRequest(BaseModel):
    embedding_models: list[str] | None = None
    chunk_sizes: list[int] | None = None
    top_k: int = 5
    with_reranker: bool = True


class ConfigUpdateRequest(BaseModel):
    embedding_model: str | None = None
    chunk_size: int | None = None
    chunk_overlap: int | None = None
    top_k: int | None = None
    use_reranker: bool | None = None


class IndexBuildRequest(BaseModel):
    embedding_model: str | None = None
    chunk_size: int | None = None
    chunk_overlap: int | None = None


class ModelRegisterRequest(BaseModel):
    name: str = Field(..., description="Short name for the model")
    hf_model_id: str = Field(..., description="HuggingFace model ID")
    dimension: int = Field(..., description="Embedding dimension")
    trust_remote_code: bool = False
    batch_size: int = 32


class ComparisonRequest(BaseModel):
    embedding_models: list[str] = Field(..., min_length=1)
    chunk_sizes: list[int] = Field(default=[512])
    top_k_values: list[int] = Field(default=[5])
    use_reranker_options: list[bool] = Field(default=[True])


# ── Health ──────────────────────────────────────────────────


@app.get("/")
async def root():
    """Redirect to dashboard."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/dashboard")


@app.get("/dashboard")
async def dashboard():
    """Serve the dashboard SPA."""
    index_path = static_dir / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return {"error": "Dashboard not built. Create static/index.html"}


@app.get("/api/health")
async def health():
    return {
        "status": "healthy",
        "active_config": _active_config,
        "index_count": _active_index.count if _active_index else 0,
    }


# ── Document Management ─────────────────────────────────────


@app.get("/api/documents")
async def list_documents():
    """List all available PDF documents."""
    docs_dir = resolve_path(settings.documents_path)
    if not docs_dir.exists():
        return {"documents": [], "count": 0}

    files = sorted(docs_dir.glob("*.pdf"))
    return {
        "documents": [
            {
                "filename": f.name,
                "size_bytes": f.stat().st_size,
                "path": str(f),
            }
            for f in files
        ],
        "count": len(files),
    }


@app.post("/api/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload a PDF document."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are accepted")

    docs_dir = resolve_path(settings.documents_path)
    docs_dir.mkdir(parents=True, exist_ok=True)

    file_path = docs_dir / file.filename
    content = await file.read()

    with open(file_path, "wb") as f:
        f.write(content)

    # Quick validation
    try:
        import fitz
        doc = fitz.open(str(file_path))
        pages = doc.page_count if hasattr(doc, "page_count") else len(doc)
        doc.close()
    except Exception:
        file_path.unlink(missing_ok=True)
        raise HTTPException(400, "Invalid or corrupted PDF file")

    return {
        "filename": file.filename,
        "size_bytes": len(content),
        "pages": pages,
        "status": "uploaded",
    }


@app.delete("/api/documents/{filename}")
async def delete_document(filename: str):
    """Delete a document from the knowledge base."""
    docs_dir = resolve_path(settings.documents_path)
    file_path = docs_dir / filename

    if not file_path.exists():
        raise HTTPException(404, f"Document not found: {filename}")

    file_path.unlink()
    return {"filename": filename, "status": "deleted"}


# ── Index Management ────────────────────────────────────────


@app.get("/api/index")
async def get_index_status():
    """Get current FAISS index status."""
    return {
        "has_index": _active_index is not None,
        "vector_count": _active_index.count if _active_index else 0,
        "dimension": _active_index.dimension if _active_index else 0,
        "config": _active_config,
    }


@app.post("/api/index/build")
async def build_index(request: IndexBuildRequest):
    """Build/replace the FAISS index from all documents."""
    global _active_index, _active_embedding, _active_config

    # Update config
    if request.embedding_model:
        _active_config["embedding_model"] = request.embedding_model
    if request.chunk_size:
        _active_config["chunk_size"] = request.chunk_size
    if request.chunk_overlap is not None:
        _active_config["chunk_overlap"] = request.chunk_overlap

    # Ingest documents
    pipeline = IngestionPipeline(
        chunk_size=_active_config["chunk_size"],
        chunk_overlap=_active_config["chunk_overlap"],
    )
    ingestion_results = pipeline.ingest_directory()

    if not ingestion_results:
        raise HTTPException(400, "No documents found to index")

    # Embed and build index
    _active_embedding = create_embedding(_active_config["embedding_model"])
    _active_index = build_index_from_results(_active_embedding, ingestion_results)

    # Persist
    index_path = resolve_path("data/vector_store/index")
    _active_index.save(str(index_path))

    return {
        "status": "built",
        "vector_count": _active_index.count,
        "document_count": len(ingestion_results),
        "total_chunks": sum(r.chunk_count for r in ingestion_results),
        "config": _active_config,
    }


# ── Model Management ──────────────────────────────────────────


@app.get("/api/models")
async def list_models():
    """List all registered embedding models with details."""
    models = get_all_models()
    return {"models": models, "count": len(models)}


@app.post("/api/models")
async def register_new_model(request: ModelRegisterRequest):
    """Register a new custom embedding model and persist to config."""
    try:
        info = register_model(
            model_name=request.name,
            hf_model_id=request.hf_model_id,
            dimension=request.dimension,
            trust_remote_code=request.trust_remote_code,
            batch_size=request.batch_size,
            persist=True,
        )
        return {"status": "registered", "model": info}
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.delete("/api/models/{model_name}")
async def delete_model(model_name: str):
    """Remove a custom model (built-in models cannot be removed)."""
    try:
        remove_model(model_name, persist=True)
        return {"status": "deleted", "name": model_name}
    except ValueError as e:
        raise HTTPException(400, str(e))


# ── Configuration ───────────────────────────────────────────


@app.get("/api/config")
async def get_config():
    """Get current RAG configuration."""
    return {
        "active_config": _active_config,
        "available_embedding_models": list_embedding_models(),
        "defaults": {
            "chunk_size": settings.default_chunk_size,
            "chunk_overlap": settings.default_chunk_overlap,
            "top_k": settings.default_top_k,
        },
    }


@app.put("/api/config")
async def update_config(request: ConfigUpdateRequest):
    """Update RAG configuration."""
    global _active_config, _active_embedding, _active_reranker

    if request.embedding_model is not None:
        if request.embedding_model not in list_embedding_models():
            raise HTTPException(
                400,
                f"Unknown embedding model: {request.embedding_model}. "
                f"Available: {list_embedding_models()}",
            )
        _active_config["embedding_model"] = request.embedding_model
        _active_embedding = None  # Force rebuild

    if request.chunk_size is not None:
        _active_config["chunk_size"] = request.chunk_size

    if request.chunk_overlap is not None:
        _active_config["chunk_overlap"] = request.chunk_overlap

    if request.top_k is not None:
        _active_config["top_k"] = request.top_k

    if request.use_reranker is not None:
        _active_config["use_reranker"] = request.use_reranker
        _active_reranker = None  # Force rebuild

    return {"status": "updated", "config": _active_config}


# ── Question Answering ──────────────────────────────────────


@app.post("/api/qa")
async def ask_question(request: QuestionRequest):
    """Ask a single question to the RAG system."""
    if _active_index is None or _active_index.count == 0:
        raise HTTPException(400, "No index built. Build the index first.")

    rag = _get_rag_pipeline()
    use_reranker = (
        request.use_reranker
        if request.use_reranker is not None
        else _active_config["use_reranker"]
    )

    result = rag.ask(
        request.question,
        top_k=request.top_k,
        use_reranker=use_reranker,
    )

    return {
        "query": result.query,
        "answer": result.answer,
        "model": result.model,
        "sources": [
            {
                "text": hit.text,
                "document": hit.metadata.get("source", ""),
                "score": hit.score,
                "rank": hit.rank,
            }
            for hit in result.source_hits[:5]
        ],
        "token_usage": result.token_usage,
        "elapsed_seconds": result.elapsed_seconds,
    }


@app.post("/api/qa/batch")
async def ask_questions_batch(request: QARequest):
    """Ask multiple questions in batch."""
    if _active_index is None or _active_index.count == 0:
        raise HTTPException(400, "No index built. Build the index first.")

    rag = _get_rag_pipeline()
    use_reranker = (
        request.use_reranker
        if request.use_reranker is not None
        else _active_config["use_reranker"]
    )

    results = rag.ask_batch(
        request.questions,
        top_k=request.top_k,
        use_reranker=use_reranker,
    )

    return {
        "count": len(results),
        "results": [
            {
                "query": r.query,
                "answer": r.answer,
                "elapsed_seconds": r.elapsed_seconds,
            }
            for r in results
        ],
    }


# ── Test Set Management ─────────────────────────────────────


@app.get("/api/testset")
async def get_test_set():
    """Get all test questions."""
    testset_path = resolve_path("data/testset/questions.json")
    questions = TestSetManager.load(testset_path)
    return {
        "count": len(questions),
        "questions": [
            {
                "id": q.id,
                "question": q.question,
                "category": q.category,
                "difficulty": q.difficulty,
            }
            for q in questions
        ],
    }


@app.get("/api/testset/{question_id}")
async def get_test_question(question_id: str):
    """Get a specific test question with ground truth."""
    testset_path = resolve_path("data/testset/questions.json")
    questions = TestSetManager.load(testset_path)

    for q in questions:
        if q.id == question_id:
            return {
                "id": q.id,
                "question": q.question,
                "ground_truth": q.ground_truth,
                "source_documents": q.source_documents,
                "category": q.category,
                "difficulty": q.difficulty,
            }

    raise HTTPException(404, f"Question not found: {question_id}")


@app.post("/api/testset/upload")
async def upload_test_set(file: UploadFile = File(...)):
    """Upload a test set JSON file."""
    if not file.filename or not file.filename.endswith(".json"):
        raise HTTPException(400, "Only JSON files are accepted")

    content = await file.read()
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        raise HTTPException(400, "Invalid JSON file")

    # Validate structure
    raw = data if isinstance(data, list) else data.get("questions", [])
    if not raw:
        raise HTTPException(400, "Empty test set")

    testset_path = resolve_path("data/testset/questions.json")
    testset_path.parent.mkdir(parents=True, exist_ok=True)

    with open(testset_path, "wb") as f:
        f.write(content)

    questions = TestSetManager.load(testset_path)
    return {"status": "uploaded", "count": len(questions)}


# ── Evaluation ──────────────────────────────────────────────


@app.post("/api/evaluate")
async def run_evaluation(
    top_k: int = Query(5),
    use_reranker: bool = Query(True),
    compute_ragas: bool = Query(False),
):
    """Run automated evaluation on the test set."""
    if _active_index is None or _active_index.count == 0:
        raise HTTPException(400, "No index built. Build the index first.")

    testset_path = resolve_path("data/testset/questions.json")
    questions = TestSetManager.load(testset_path)

    if not questions:
        raise HTTPException(400, "No test questions found. Upload a test set first.")

    rag = _get_rag_pipeline()
    llm = DeepSeekClient()

    eval_pipeline = EvaluationPipeline(rag, questions, llm)
    report = eval_pipeline.run(
        top_k=top_k,
        use_reranker=use_reranker,
        compute_ragas=compute_ragas,
    )

    # Save report
    report_path = resolve_path(
        f"data/results/eval_{time.strftime('%Y%m%d_%H%M%S')}.json"
    )
    eval_pipeline.save_report(report, report_path)

    return {
        "total_questions": report.total_questions,
        "answered_questions": report.answered_questions,
        "metrics_summary": report.metrics_summary,
        "ragas_scores": report.ragas_scores if compute_ragas else {},
        "elapsed_seconds": report.elapsed_seconds,
        "report_path": str(report_path),
    }


# ── Benchmark ────────────────────────────────────────────────


@app.post("/api/benchmark")
async def run_benchmark(
    request: ExperimentRequest,
    background_tasks: BackgroundTasks,
):
    """Run benchmark experiments (embedding, chunk, reranker comparisons)."""
    testset_path = resolve_path("data/testset/questions.json")
    questions = TestSetManager.load(testset_path)

    if not questions:
        raise HTTPException(400, "No test questions found. Upload a test set first.")

    runner = BenchmarkRunner(questions)

    # Run benchmarks synchronously (could be moved to background task for long runs)
    reports = runner.run_full_benchmark(
        embedding_models=request.embedding_models,
        chunk_sizes=request.chunk_sizes,
        with_reranker=request.with_reranker,
    )

    # Save reports
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    saved_paths: dict[str, str] = {}

    for key, report in reports.items():
        path = resolve_path(f"data/results/benchmark_{key}_{timestamp}.json")
        save_benchmark_report(report, path)
        saved_paths[key] = str(path)

    return {
        "status": "completed",
        "benchmarks": list(reports.keys()),
        "best_configs": {
            key: report.best_config for key, report in reports.items()
        },
        "comparisons": {
            key: report.comparison.get("ranking", [])[:3]
            for key, report in reports.items()
        },
        "report_paths": saved_paths,
    }


# ── Comparison ────────────────────────────────────────────────


@app.post("/api/comparison")
async def run_comparison(request: ComparisonRequest):
    """Run a user-defined comparison across models × strategies.

    Accepts arbitrary combinations of embedding models, chunk sizes,
    top-k values, and reranker toggles. Runs all experiments and
    returns a ComparisonReport with aggregated results.
    """
    testset_path = resolve_path("data/testset/questions.json")
    questions = TestSetManager.load(testset_path)

    if not questions:
        raise HTTPException(400, "No test questions found. Upload a test set first.")

    total = (
        len(request.embedding_models)
        * len(request.chunk_sizes)
        * len(request.top_k_values)
        * len(request.use_reranker_options)
    )

    if total > 72:
        raise HTTPException(
            400,
            f"Too many experiments ({total}). Max 72 allowed to prevent timeouts. "
            "Reduce the number of options.",
        )

    config = ComparisonConfig(
        embedding_models=request.embedding_models,
        chunk_sizes=request.chunk_sizes,
        top_k_values=request.top_k_values,
        use_reranker_options=request.use_reranker_options,
        test_questions=questions,
    )

    logger.info(f"Starting comparison: {config.total_experiments} experiments")

    runner = ComparisonRunner()
    report = runner.run(config)

    # Save report
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    report_path = resolve_path(f"data/results/comparison_{timestamp}.json")
    save_comparison_report(report, report_path)

    return {
        "overall_best": report.overall_best,
        "best_by_metric": report.best_by_metric,
        "total_experiments": report.total_experiments,
        "total_time_s": report.total_time_s,
        "generated_at": report.generated_at,
        "cells": [
            {
                "label": c.label,
                "embedding_model": c.embedding_model,
                "chunk_size": c.chunk_size,
                "top_k": c.top_k,
                "use_reranker": c.use_reranker,
                "metrics": c.metrics,
                "index_count": c.index_count,
                "indexing_time_s": c.indexing_time_s,
                "total_time_s": c.total_time_s,
                "error": c.error,
                "answered_questions": c.answered_questions,
                "total_questions": c.total_questions,
            }
            for c in report.cells
        ],
        "report_path": str(report_path),
    }


# ── Results ─────────────────────────────────────────────────


@app.get("/api/results")
async def list_results():
    """List all saved evaluation and benchmark results."""
    results_dir = resolve_path("data/results")
    if not results_dir.exists():
        return {"results": []}

    files = sorted(results_dir.glob("*.json"), reverse=True)
    return {
        "results": [
            {
                "filename": f.name,
                "size_bytes": f.stat().st_size,
                "created_at": time.strftime(
                    "%Y-%m-%d %H:%M:%S",
                    time.localtime(f.stat().st_mtime),
                ),
            }
            for f in files
        ]
    }


@app.get("/api/results/{filename}")
async def get_result(filename: str):
    """Get a specific result file."""
    file_path = resolve_path(f"data/results/{filename}")
    if not file_path.exists():
        raise HTTPException(404, f"Result not found: {filename}")

    with open(file_path, encoding="utf-8") as f:
        data = json.load(f)

    return data


# ── Startup ─────────────────────────────────────────────────


@app.on_event("startup")
async def startup_event():
    """Initialize the application on startup."""
    logger.info("RAG Evaluation Platform starting...")

    # Load custom models from persistent config
    _load_custom_models()

    # Try to load existing index
    index_path = resolve_path("data/vector_store/index")
    faiss_file = Path(str(index_path) + ".faiss")
    json_file = Path(str(index_path) + ".json")

    if faiss_file.exists() and json_file.exists():
        try:
            global _active_index, _active_embedding
            dim = get_chunking_config()
            # We need embedding to know dimension — load from config file
            _active_embedding = create_embedding(_active_config["embedding_model"])
            _active_index = FAISSVectorStore(
                dimension=_active_embedding.dimension
            )
            _active_index.load(str(index_path))
            logger.info(f"Loaded existing index: {_active_index.count} vectors")
        except Exception as e:
            logger.warning(f"Failed to load existing index: {e}")

    logger.info("RAG Evaluation Platform ready")


# ── Run (for direct execution) ──────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
    )
