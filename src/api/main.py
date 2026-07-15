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
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, Form, Request, UploadFile, HTTPException, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from loguru import logger

from src.config import get_settings, resolve_path, get_chunking_config
from src.ingestion import IngestionPipeline, IngestionResult, Document, SUPPORTED_EXTENSIONS, Chunk
from src.testgen import TestGenEngine, TestGenConfig, GeneratedQuestion
from src.embedding import (
    create_embedding,
    list_embedding_models,
    get_all_models,
    get_model_info,
    register_model,
    remove_model,
    load_custom_models,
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
from src.export import ReportExporter, ExportConfig
from src.pipeline import AutoPipeline, PipelineConfig, PipelineRun as PipelineRunType
from src.runtime import JOBS

# ── App Setup ────────────────────────────────────────────────

settings = get_settings()

# ── Global state ─────────────────────────────────────────────

_active_index: Optional[FAISSVectorStore] = None
_active_embedding: Optional[Any] = None
_active_reranker: Optional[Reranker] = None
_active_llm: Optional[DeepSeekClient] = None
_active_config: dict = {
    "embedding_model": settings.default_embedding_model,
    "chunk_size": settings.default_chunk_size,
    "chunk_overlap": settings.default_chunk_overlap,
    "top_k": settings.default_top_k,
    "use_reranker": False,
}


def _get_llm() -> DeepSeekClient:
    """Get or create a cached DeepSeekClient."""
    global _active_llm
    if _active_llm is None:
        _active_llm = DeepSeekClient()
    return _active_llm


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

    return RAGPipeline(retrieval, _get_llm())


# ── Lifespan ─────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events (replaces deprecated @app.on_event)."""
    # Startup
    logger.info("RAG Evaluation Platform starting...")

    # Load custom models from persistent config
    load_custom_models()

    # Try to load existing index
    index_path = resolve_path("data/vector_store/index")
    faiss_file = Path(str(index_path) + ".faiss")
    json_file = Path(str(index_path) + ".json")

    if faiss_file.exists() and json_file.exists():
        try:
            global _active_index, _active_embedding
            _active_embedding = create_embedding(_active_config["embedding_model"])
            _active_index = FAISSVectorStore(
                dimension=_active_embedding.dimension
            )
            _active_index.load(str(index_path))
            logger.info(f"Loaded existing index: {_active_index.count} vectors")
        except Exception as e:
            logger.warning(f"Failed to load existing index: {e}")

    logger.info("RAG Evaluation Platform ready")
    yield

    # Shutdown
    logger.info("RAG Evaluation Platform shutting down...")


# ── Create App ───────────────────────────────────────────────

app = FastAPI(
    title="RAG Evaluation Platform",
    description="Systematic RAG configuration benchmarking and evaluation",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials="*" not in settings.cors_origin_list,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static frontend files
static_dir = Path(__file__).resolve().parent.parent.parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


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
    compute_ragas: bool = False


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
    index_type: str = Field(default="flat", pattern="^(flat|hnsw|ivf)$")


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
    compute_ragas: bool = False
    strategy: str = Field(default="grid", pattern="^(grid|bayesian)$")
    fetch_k_multipliers: list[int] = Field(default=[3])
    reranker_top_n_values: list[int] = Field(default=[])
    reranker_models: list[str] = Field(default=["bge-reranker-v2-m3"])
    random_seed: int = 42
    objective_weights: dict[str, float] = Field(default={
        "retrieval": 0.35, "answer_quality": 0.35, "faithfulness": 0.20,
        "latency": 0.05, "cost": 0.05,
    })

    @field_validator("chunk_sizes")
    @classmethod
    def validate_chunk_sizes(cls, values):
        if not values or any(value < 64 or value > 8192 for value in values):
            raise ValueError("chunk_sizes must contain values between 64 and 8192")
        return sorted(set(values))

    @field_validator("top_k_values", "reranker_top_n_values")
    @classmethod
    def validate_top_k_values(cls, values):
        if any(value < 1 or value > 100 for value in values):
            raise ValueError("retrieval counts must be between 1 and 100")
        return sorted(set(values))

    @field_validator("fetch_k_multipliers")
    @classmethod
    def validate_fetch_multipliers(cls, values):
        if not values or any(value < 1 or value > 10 for value in values):
            raise ValueError("fetch_k_multipliers must be between 1 and 10")
        return sorted(set(values))

    @field_validator("objective_weights")
    @classmethod
    def validate_objective_weights(cls, values):
        allowed = {"retrieval", "answer_quality", "faithfulness", "latency", "cost"}
        if set(values) - allowed or any(value < 0 for value in values.values()):
            raise ValueError("objective_weights contains unsupported or negative values")
        if sum(values.values()) <= 0:
            raise ValueError("objective_weights must contain a positive weight")
        return values


class TestGenRequest(BaseModel):
    count: int = Field(default=20, ge=1, le=200)
    question_types: list[str] = Field(
        default=["factual", "reasoning", "definition"]
    )
    difficulty_distribution: dict[str, float] = Field(
        default={"easy": 0.3, "medium": 0.5, "hard": 0.2}
    )


# ── Global state: test generation tasks ─────────────────────

_testgen_tasks: dict[str, dict] = {}


class PipelineRunRequest(BaseModel):
    upload_session_id: str = Field(
        ...,
        description="Session ID returned by POST /api/pipeline/upload",
    )
    testgen_count: int = Field(default=20, ge=5, le=200)
    compute_ragas: bool = False
    strategy: str = Field(default="bayesian", pattern="^(grid|bayesian)$")


# ── Global pipeline ─────────────────────────────────────────

_pipeline_instance = AutoPipeline()
_job_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rag-worker")


def _run_persistent_job(job_id: str, operation) -> None:
    """Run one resource-heavy operation with durable status and cancellation."""
    if JOBS.cancelled(job_id):
        JOBS.update(job_id, status="cancelled", message="cancelled before start")
        return
    JOBS.update(job_id, status="running", progress=0.05, message="running")
    try:
        result = operation(job_id)
        if JOBS.cancelled(job_id):
            JOBS.update(job_id, status="cancelled", message="cancelled")
        else:
            JOBS.update(job_id, status="completed", progress=1.0, message="completed", result=result)
    except Exception as exc:
        if JOBS.cancelled(job_id):
            JOBS.update(job_id, status="cancelled", message="cancelled", error="")
            return
        logger.exception("Job {} failed", job_id)
        JOBS.update(job_id, status="failed", message="failed", error=str(exc))


def _submit_persistent_job(kind: str, request: dict, operation) -> str:
    job_id = JOBS.create(kind, request)
    _job_executor.submit(_run_persistent_job, job_id, operation)
    return job_id

# All chunk sizes and top-k values used when running full optimization
ALL_CHUNK_SIZES = [256, 512, 1024, 2048]
ALL_TOP_K_VALUES = [3, 5, 10, 20]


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


# ── System Info ──────────────────────────────────────────────


@app.get("/api/system/info")
async def system_info():
    """Return system information (GPU, Python version, disk)."""
    import sys
    import shutil

    gpu_info = {"available": False}
    try:
        import torch
        gpu_info["available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            gpu_info["device_name"] = torch.cuda.get_device_name(0)
            gpu_info["vram_total_gb"] = round(
                torch.cuda.get_device_properties(0).total_mem / 1e9, 1
            )
            gpu_info["vram_used_gb"] = round(
                torch.cuda.memory_allocated(0) / 1e9, 2
            )
    except ImportError:
        pass

    disk = shutil.disk_usage(str(resolve_path(".")))

    return {
        "python_version": sys.version.split()[0],
        "gpu": gpu_info,
        "disk_total_gb": round(disk.total / 1e9, 1),
        "disk_used_gb": round(disk.used / 1e9, 1),
        "disk_free_gb": round(disk.free / 1e9, 1),
        "models_loaded": len([k for k in __import__("src.embedding", fromlist=["_embedding_cache"])._embedding_cache]),
    }


# ── Document Management ─────────────────────────────────────


@app.get("/api/documents")
async def list_documents():
    """List all available documents (PDF, TXT, MD)."""
    docs_dir = resolve_path(settings.documents_path)
    if not docs_dir.exists():
        return {"documents": [], "count": 0}

    files = sorted(
        f for f in docs_dir.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
    )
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
    """Upload a document (PDF, TXT, or MD)."""
    if not file.filename:
        raise HTTPException(400, "No filename provided")

    ext = Path(file.filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            400,
            f"Unsupported file format: {ext}. "
            f"Accepted: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    docs_dir = resolve_path(settings.documents_path)
    docs_dir.mkdir(parents=True, exist_ok=True)

    file_path = docs_dir / file.filename
    content = await file.read()

    with open(file_path, "wb") as f:
        f.write(content)

    # Validate by file type
    pages = 0
    if ext == ".pdf":
        try:
            import fitz
            doc = fitz.open(str(file_path))
            pages = doc.page_count if hasattr(doc, "page_count") else len(doc)
            doc.close()
        except Exception:
            file_path.unlink(missing_ok=True)
            raise HTTPException(400, "Invalid or corrupted PDF file")
    elif ext in (".txt", ".md"):
        try:
            content.decode("utf-8")
        except UnicodeDecodeError:
            file_path.unlink(missing_ok=True)
            raise HTTPException(400, "File must be UTF-8 encoded text")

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
        "index_type": _active_index.index_type if _active_index else "flat",
        "config": _active_config,
    }


@app.post("/api/index/build")
async def build_index(request: IndexBuildRequest):
    """Build/replace the FAISS index from all documents."""
    global _active_index, _active_embedding, _active_config

    if request.embedding_model:
        _active_config["embedding_model"] = request.embedding_model
    if request.chunk_size:
        _active_config["chunk_size"] = request.chunk_size
    if request.chunk_overlap is not None:
        _active_config["chunk_overlap"] = request.chunk_overlap

    pipeline = IngestionPipeline(
        chunk_size=_active_config["chunk_size"],
        chunk_overlap=_active_config["chunk_overlap"],
    )
    ingestion_results = pipeline.ingest_directory()

    if not ingestion_results:
        raise HTTPException(400, "No documents found to index")

    _active_embedding = create_embedding(_active_config["embedding_model"])
    _active_index = build_index_from_results(
        _active_embedding,
        ingestion_results,
        index_type=request.index_type,
    )

    index_path = resolve_path("data/vector_store/index")
    _active_index.save(str(index_path))

    return {
        "status": "built",
        "vector_count": _active_index.count,
        "document_count": len(ingestion_results),
        "total_chunks": sum(r.chunk_count for r in ingestion_results),
        "index_type": _active_index.index_type,
        "config": _active_config,
    }


@app.post("/api/index/incremental")
async def incremental_index(request: IndexBuildRequest):
    """Add new/changed documents to existing index without full rebuild."""
    global _active_index, _active_embedding

    if _active_index is None or _active_embedding is None:
        raise HTTPException(400, "No existing index. Build a full index first.")

    if request.embedding_model:
        _active_config["embedding_model"] = request.embedding_model
    if request.chunk_size:
        _active_config["chunk_size"] = request.chunk_size
    if request.chunk_overlap is not None:
        _active_config["chunk_overlap"] = request.chunk_overlap

    # Only ingest new/changed documents (currently re-ingests all)
    pipeline = IngestionPipeline(
        chunk_size=_active_config["chunk_size"],
        chunk_overlap=_active_config["chunk_overlap"],
    )
    ingestion_results = pipeline.ingest_directory()

    if not ingestion_results:
        return {"status": "unchanged", "message": "No documents found for indexing"}

    # Collect new chunks
    all_new_chunks: list = []
    for result in ingestion_results:
        all_new_chunks.extend(result.chunks)

    # Only embed chunks not already indexed
    existing_ids = set(_active_index._chunk_id_to_idx.keys())
    new_chunks = [c for c in all_new_chunks if c.id not in existing_ids]

    if not new_chunks:
        return {"status": "unchanged", "message": "All chunks already indexed"}

    logger.info(f"Incremental index: embedding {len(new_chunks)} new chunks")

    texts = [c.text for c in new_chunks]
    embed_result = _active_embedding.embed(texts)
    chunk_ids = [c.id for c in new_chunks]

    _active_index.add_incremental(embed_result.vectors, chunk_ids, new_chunks)

    # Save updated index
    index_path = resolve_path("data/vector_store/index")
    _active_index.save(str(index_path))

    return {
        "status": "updated",
        "new_vectors": len(new_chunks),
        "total_vectors": _active_index.count,
        "index_type": _active_index.index_type,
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
        old_val = _active_config["use_reranker"]
        _active_config["use_reranker"] = request.use_reranker
        # Release reranker GPU memory when toggling off
        if old_val and not request.use_reranker and _active_reranker is not None:
            del _active_reranker
            _active_reranker = None
            import gc
            gc.collect()
        elif not old_val and request.use_reranker:
            _active_reranker = None  # Will be created on next use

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

    raw = data if isinstance(data, list) else data.get("questions", [])
    if not raw:
        raise HTTPException(400, "Empty test set")

    testset_path = resolve_path("data/testset/questions.json")
    testset_path.parent.mkdir(parents=True, exist_ok=True)

    with open(testset_path, "wb") as f:
        f.write(content)

    questions = TestSetManager.load(testset_path)
    return {"status": "uploaded", "count": len(questions)}


# ── Test Generation ──────────────────────────────────────────


def _run_testgen_task(task_id: str, request: TestGenRequest):
    """Run test generation in a background thread."""
    global _testgen_tasks
    try:
        _testgen_tasks[task_id]["status"] = "running"

        # Get chunks from existing index or ingestion
        pipeline = IngestionPipeline()
        ingestion_results = pipeline.ingest_directory()
        all_chunks: list[Chunk] = []
        for r in ingestion_results:
            all_chunks.extend(r.chunks)

        if not all_chunks:
            _testgen_tasks[task_id] = {
                "status": "failed",
                "error": "No documents found for test generation",
                "questions": [],
            }
            return

        config = TestGenConfig(
            question_count=request.count,
            question_types=request.question_types,
            difficulty_distribution=request.difficulty_distribution,
        )

        _testgen_tasks.setdefault(task_id, {"status": "running", "completed": 0, "questions": []})
        _testgen_tasks[task_id]["total"] = request.count

        llm = _get_llm()
        engine = TestGenEngine(llm)
        questions = engine.generate_from_chunks(all_chunks, config)

        _testgen_tasks[task_id] = {
            "status": "completed",
            "completed": len(questions),
            "total": request.count,
            "questions": [
                {
                    "question": q.question,
                    "ground_truth": q.ground_truth,
                    "category": q.category,
                    "difficulty": q.difficulty,
                    "question_type": q.question_type,
                    "source_chunk_ids": [q.source_chunk_id] if q.source_chunk_id else [],
                    "source_documents": [q.source_document] if q.source_document else [],
                    "evidence_texts": [q.evidence_text] if q.evidence_text else [],
                }
                for q in questions
            ],
        }
        logger.info(f"Test generation task {task_id} completed: {len(questions)} questions")

    except Exception as e:
        logger.error(f"Test generation task {task_id} failed: {e}")
        _testgen_tasks[task_id] = {
            "status": "failed",
            "error": str(e),
            "questions": [],
        }


@app.post("/api/testset/generate")
async def generate_test_set(request: TestGenRequest):
    """Start auto-generating test questions from document chunks."""
    def operation(job_id: str):
        _run_testgen_task(job_id, request)
        result = _testgen_tasks.get(job_id, {})
        if result.get("status") == "failed":
            raise RuntimeError(result.get("error", "test generation failed"))
        return result

    job_id = _submit_persistent_job("test_generation", request.model_dump(), operation)
    return {"task_id": job_id, "job_id": job_id, "status": "started"}


@app.get("/api/testset/generate/{task_id}")
async def get_testgen_status(task_id: str):
    """Get test generation task status and results."""
    job = JOBS.get(task_id)
    if job is None:
        raise HTTPException(404, f"Task not found: {task_id}")
    if job["status"] == "completed":
        return job["result"]
    return {"status": job["status"], "completed": 0,
            "total": job["request"].get("count", 0), "questions": [],
            "error": job["error"]}


@app.post("/api/testset/generate/{task_id}/apply")
async def apply_generated_testset(task_id: str):
    """Merge generated questions into the existing test set."""
    from src.evaluation import TestSetManager, TestQuestion

    job = JOBS.get(task_id)
    if job is None:
        raise HTTPException(404, f"Task not found: {task_id}")
    task = job["result"]
    if task["status"] != "completed":
        raise HTTPException(400, f"Task not completed (status: {task['status']})")

    # Load existing questions
    testset_path = resolve_path("data/testset/questions.json")
    existing = TestSetManager.load(testset_path)

    # Generate IDs for new questions
    new_questions = []
    next_id = len(existing) + 1
    for i, qdata in enumerate(task["questions"]):
        new_questions.append(
            TestQuestion(
                id=f"auto_{task_id}_{i:04d}",
                question=qdata["question"],
                ground_truth=qdata["ground_truth"],
                category=qdata.get("category", qdata.get("question_type", "")),
                difficulty=qdata.get("difficulty", "medium"),
                source_chunk_ids=qdata.get("source_chunk_ids", []),
                source_documents=qdata.get("source_documents", []),
                evidence_texts=qdata.get("evidence_texts", []),
            )
        )

    # Merge with existing, avoiding exact duplicates
    existing_questions = {q.question.strip() for q in existing}
    truly_new = [q for q in new_questions if q.question.strip() not in existing_questions]

    if not truly_new:
        return {"status": "unchanged", "added": 0, "total": len(existing)}

    # Append to existing
    all_questions = existing + truly_new
    TestSetManager.save(all_questions, testset_path)

    logger.info(f"Applied {len(truly_new)} new generated questions (skipped {len(new_questions) - len(truly_new)} duplicates)")

    return {
        "status": "applied",
        "added": len(truly_new),
        "total": len(all_questions),
    }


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

    def operation(job_id: str):
        rag = _get_rag_pipeline()
        llm = _get_llm()
        eval_pipeline = EvaluationPipeline(rag, questions, llm)
        report = eval_pipeline.run(
            top_k, use_reranker, compute_ragas,
            cancel_check=lambda: JOBS.cancelled(job_id),
        )
        report_path = resolve_path(
            f"data/results/eval_{time.strftime('%Y%m%d_%H%M%S')}_{job_id[:8]}.json"
        )
        eval_pipeline.save_report(report, report_path)
        return {
            "total_questions": report.total_questions,
            "answered_questions": report.answered_questions,
            "metrics_summary": report.metrics_summary,
            "system_metrics": report.system_metrics,
            "ragas_scores": report.ragas_scores if compute_ragas else {},
            "elapsed_seconds": report.elapsed_seconds,
            "report_path": str(report_path),
        }

    job_id = _submit_persistent_job(
        "evaluation",
        {"top_k": top_k, "use_reranker": use_reranker, "compute_ragas": compute_ragas},
        operation,
    )
    return JSONResponse({"status": "queued", "job_id": job_id}, status_code=202)


# ── Benchmark ────────────────────────────────────────────────


@app.post("/api/benchmark")
async def run_benchmark(
    request: ExperimentRequest,
    background_tasks: BackgroundTasks,
):
    """Run benchmark experiments."""
    testset_path = resolve_path("data/testset/questions.json")
    questions = TestSetManager.load(testset_path)

    if not questions:
        raise HTTPException(400, "No test questions found. Upload a test set first.")

    payload = request.model_dump()

    def operation(job_id: str):
        runner = BenchmarkRunner(questions)
        reports = runner.run_full_benchmark(
            embedding_models=request.embedding_models,
            chunk_sizes=request.chunk_sizes,
            with_reranker=request.with_reranker,
            compute_ragas=request.compute_ragas,
        )
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        saved_paths = {}
        for key, report in reports.items():
            path = resolve_path(f"data/results/benchmark_{key}_{timestamp}.json")
            save_benchmark_report(report, path)
            saved_paths[key] = str(path)
        return {"benchmarks": list(reports), "best_configs": {k: v.best_config for k, v in reports.items()}, "report_paths": saved_paths}

    job_id = _submit_persistent_job("benchmark", payload, operation)
    return JSONResponse({"status": "queued", "job_id": job_id}, status_code=202)


# ── Comparison ────────────────────────────────────────────────


@app.post("/api/comparison")
async def run_comparison(request: ComparisonRequest):
    """Run a user-defined comparison across models × strategies."""
    testset_path = resolve_path("data/testset/questions.json")
    questions = TestSetManager.load(testset_path)

    if not questions:
        raise HTTPException(400, "No test questions found. Upload a test set first.")

    config = ComparisonConfig(
        embedding_models=request.embedding_models,
        chunk_sizes=request.chunk_sizes,
        top_k_values=request.top_k_values,
        use_reranker_options=request.use_reranker_options,
        test_questions=questions,
        compute_ragas=request.compute_ragas,
        strategy=request.strategy,
        fetch_k_multipliers=request.fetch_k_multipliers,
        reranker_top_n_values=request.reranker_top_n_values,
        reranker_models=request.reranker_models,
        random_seed=request.random_seed,
        objective_weights=request.objective_weights,
    )

    if config.total_experiments > 72 and config.strategy == "grid":
        raise HTTPException(
            400,
            f"Too many experiments ({config.total_experiments}). Max 72 for grid search. "
            "Reduce the options or use the staged search strategy.",
        )

    logger.info(f"Queueing comparison: {config.total_experiments} experiments")

    def operation(job_id: str):
        runner = ComparisonRunner(
            progress_callback=lambda done, total, message: JOBS.update(
                job_id, progress=done / max(1, total), message=message
            ),
            cancel_check=lambda: JOBS.cancelled(job_id),
        )
        report = runner.run(config)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        report_path = resolve_path(f"data/results/comparison_{timestamp}_{job_id[:8]}.json")
        save_comparison_report(report, report_path)
        return {
            "overall_best": report.overall_best,
            "best_by_metric": report.best_by_metric,
            "pareto_frontier": report.pareto_frontier,
            "total_experiments": report.total_experiments,
            "total_time_s": report.total_time_s,
            "generated_at": report.generated_at,
            "cells": [{
                "label": c.label, "embedding_model": c.embedding_model,
                "chunk_size": c.chunk_size, "top_k": c.top_k,
                "use_reranker": c.use_reranker, "metrics": c.metrics,
                "system_metrics": c.system_metrics,
                "recommendation_score": c.recommendation_score,
                "error": c.error,
            } for c in report.cells],
            "report_path": str(report_path),
        }

    job_id = _submit_persistent_job("comparison", request.model_dump(), operation)
    return JSONResponse({"status": "queued", "job_id": job_id}, status_code=202)


@app.get("/api/jobs")
async def list_jobs(limit: int = Query(50, ge=1, le=200)):
    return {"jobs": JOBS.list(limit)}


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return job


@app.post("/api/jobs/{job_id}/cancel")
async def cancel_job(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    if job["status"] not in JOBS.TERMINAL:
        JOBS.update(job_id, cancel_requested=1, message="cancellation requested")
    return JOBS.get(job_id)


# ── SSE Progress ────────────────────────────────────────────

# Simple in-memory progress store for running experiments
_experiment_progress: dict[str, dict] = {}


def _update_progress(run_id: str, completed: int, total: int, current: str, status: str = "running"):
    """Update progress for a running experiment (called from runners)."""
    _experiment_progress[run_id] = {
        "run_id": run_id,
        "completed": completed,
        "total": total,
        "current": current,
        "status": status,
        "updated_at": time.time(),
    }


@app.get("/api/progress/{run_id}")
async def stream_progress(run_id: str):
    """SSE endpoint for real-time experiment progress.

    The frontend connects here when a comparison/benchmark is running
    and receives updates as they happen.
    """
    import asyncio

    async def event_generator():
        last_completed = -1
        idle_count = 0
        while True:
            progress = _experiment_progress.get(run_id)
            if progress:
                if progress["completed"] != last_completed or progress["status"] != "running":
                    last_completed = progress["completed"]
                    yield f"data: {json.dumps(progress, ensure_ascii=False)}\n\n"
                if progress["status"] in ("completed", "failed"):
                    # Clean up and stop
                    _experiment_progress.pop(run_id, None)
                    break
                idle_count = 0
            else:
                idle_count += 1
                # If no progress for 120 polls (~2 min), assume done
                if idle_count > 120:
                    yield f"data: {json.dumps({'run_id': run_id, 'status': 'unknown', 'completed': 0, 'total': 0})}\n\n"
                    break
            await asyncio.sleep(1)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/progress/start")
async def start_progress():
    """Create a new progress run ID (call before starting a long experiment)."""
    run_id = uuid.uuid4().hex[:8]
    _experiment_progress[run_id] = {
        "run_id": run_id,
        "completed": 0,
        "total": 0,
        "current": "",
        "status": "pending",
        "updated_at": time.time(),
    }
    return {"run_id": run_id}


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


@app.delete("/api/results/{filename}")
async def delete_result(filename: str):
    """Delete a result file."""
    # Prevent path traversal
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(400, "Invalid filename")

    file_path = resolve_path(f"data/results/{filename}")
    if not file_path.exists():
        raise HTTPException(404, f"Result not found: {filename}")

    file_path.unlink()
    return {"filename": filename, "status": "deleted"}


# ── Pipeline ────────────────────────────────────────────────


@app.post("/api/pipeline/upload")
async def upload_pipeline_files(request: Request):
    """Upload documents for pipeline evaluation.

    Accepts multiple PDF/TXT/MD files, saves them to an isolated
    session directory, and returns a session_id for use with
    POST /api/pipeline/run.

    Uses Request.form() directly for robust multipart parsing — avoids
    edge cases with FastAPI's list[UploadFile] resolution across
    different Python/Starlette versions.
    """
    try:
        form = await request.form()
    except Exception as e:
        logger.error(f"Failed to parse multipart form data: {e}")
        raise HTTPException(
            400,
            f"Could not parse upload data. Make sure you are sending "
            f"files as multipart/form-data. Error: {e}",
        )

    # Collect all uploaded file parts (field name "files")
    raw_files: list[UploadFile] = form.getlist("files")
    if not raw_files:
        raise HTTPException(400, "No files provided. Use field name 'files' for uploads.")

    session_id = uuid.uuid4().hex[:8]
    upload_dir = resolve_path(f"data/uploads/{session_id}")
    upload_dir.mkdir(parents=True, exist_ok=True)

    saved: list[str] = []
    for f in raw_files:
        if not f.filename:
            continue
        ext = Path(f.filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            continue

        dest = upload_dir / f.filename
        content = await f.read()

        # Validate by type
        if ext == ".pdf":
            try:
                import fitz
                doc = fitz.open(stream=content, filetype="pdf")
                doc.close()
            except Exception:
                continue  # skip invalid PDFs

        with open(dest, "wb") as fh:
            fh.write(content)
        saved.append(f.filename)

    if not saved:
        # Clean up empty dir
        import shutil
        shutil.rmtree(upload_dir, ignore_errors=True)
        raise HTTPException(400, "No valid documents uploaded (PDF/TXT/MD only)")

    logger.info(f"Pipeline upload session {session_id}: {len(saved)} files ({', '.join(saved)})")

    return {
        "session_id": session_id,
        "file_count": len(saved),
        "files": saved,
        "status": "uploaded",
    }


@app.post("/api/pipeline/run")
async def start_pipeline(request: PipelineRunRequest):
    """Start the one-click auto-optimization pipeline.

    Uses ALL registered embedding models, ALL chunk sizes, and
    ALL top-k values automatically. Only evaluates the documents
    from the specified upload session.
    """
    # Resolve upload directory
    upload_dir = resolve_path(f"data/uploads/{request.upload_session_id}")
    if not upload_dir.exists() or not list(upload_dir.iterdir()):
        raise HTTPException(
            400,
            f"Upload session not found: {request.upload_session_id}. "
            "Upload files first via POST /api/pipeline/upload",
        )

    # Auto-populate ALL models
    all_models = list_embedding_models()
    if not all_models:
        raise HTTPException(400, "No embedding models registered")

    config = PipelineConfig(
        embedding_models=all_models,
        chunk_sizes=ALL_CHUNK_SIZES,
        top_k_values=ALL_TOP_K_VALUES,
        testgen_count=request.testgen_count,
        compute_ragas=request.compute_ragas,
        strategy=request.strategy,
    )

    total_combos = (
        len(config.embedding_models)
        * len(config.chunk_sizes)
        * len(config.top_k_values)
        * 2  # reranker on/off
    )
    logger.info(
        f"Starting pipeline: session={request.upload_session_id}, "
        f"{len(config.embedding_models)} models × "
        f"{len(config.chunk_sizes)} chunks × "
        f"{len(config.top_k_values)} top-k × 2 reranker = "
        f"{total_combos} combos, "
        f"testgen={request.testgen_count}, strategy={config.strategy}"
    )

    def operation(job_id: str):
        run = _pipeline_instance.run(
            config,
            documents_dir_override=str(upload_dir),
            cancel_check=lambda: JOBS.cancelled(job_id),
            progress_callback=lambda progress, message: JOBS.update(
                job_id, progress=progress, message=message
            ),
        )
        steps = [{
            "name": step.name, "status": step.status, "message": step.message,
            "elapsed_seconds": step.elapsed_seconds, "result": step.result,
        } for step in run.steps]
        if run.status == "failed":
            raise RuntimeError(next((s.message for s in run.steps if s.status == "failed"), "pipeline failed"))
        return {
            "run_id": run.run_id, "status": run.status,
            "current_step": run.current_step, "total_time_s": run.total_time_s,
            "best_config": run.best_config, "steps": steps,
        }

    job_id = _submit_persistent_job(
        "pipeline",
        {"upload_session_id": request.upload_session_id, "config": config.__dict__},
        operation,
    )

    return {
        "status": "started",
        "job_id": job_id,
        "session_id": request.upload_session_id,
        "total_combinations": total_combos,
        "models": config.embedding_models,
    }


@app.get("/api/pipeline/status")
async def get_pipeline_status():
    """Get the current pipeline run status (most recent)."""
    jobs = [job for job in JOBS.list(50) if job["kind"] == "pipeline"]
    if jobs:
        job = jobs[0]
        if job["status"] == "completed":
            return job["result"]
        if job["status"] in {"queued", "running"}:
            return {"run_id": job["id"], "status": job["status"], "current_step": 0,
                    "total_time_s": 0, "best_config": {}, "steps": []}
        return {"run_id": job["id"], "status": job["status"], "message": job["error"],
                "current_step": 0, "total_time_s": 0, "best_config": {}, "steps": []}

    latest = _pipeline_instance.latest_run

    if latest is None:
        return {"status": "idle", "message": "No pipeline has been started"}

    return {
        "run_id": latest.run_id,
        "status": latest.status,
        "current_step": latest.current_step,
        "total_time_s": latest.total_time_s,
        "best_config": latest.best_config if latest.status == "completed" else {},
        "steps": [
            {
                "name": s.name,
                "status": s.status,
                "message": s.message,
                "elapsed_seconds": s.elapsed_seconds,
                "result": s.result,
            }
            for s in latest.steps
        ],
    }


# ── Report Export ────────────────────────────────────────────


@app.get("/api/results/{filename}/export")
async def export_result(
    filename: str,
    format: str = Query("pdf", pattern="^(pdf|word)$"),
    background_tasks: BackgroundTasks = None,
):
    """Export a result file as PDF or Word document."""
    # Load result data
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(400, "Invalid filename")

    file_path = resolve_path(f"data/results/{filename}")
    if not file_path.exists():
        raise HTTPException(404, f"Result not found: {filename}")

    with open(file_path, encoding="utf-8") as f:
        data = json.load(f)

    # Generate export
    config = ExportConfig(format=format)
    exporter = ReportExporter(config)

    # Create output in temp location
    ext = ".pdf" if format == "pdf" else ".docx"
    base = Path(filename).stem
    output_path = resolve_path(f"data/results/export_{base}_{uuid.uuid4().hex[:6]}{ext}")

    generated = exporter.export(data, output_path)

    media_type = (
        "application/pdf" if format == "pdf"
        else "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )

    # Clean up temp file after sending
    def cleanup():
        if generated.exists():
            generated.unlink(missing_ok=True)

    if background_tasks:
        background_tasks.add_task(cleanup)
    else:
        import atexit
        atexit.register(cleanup)

    return FileResponse(
        str(generated),
        media_type=media_type,
        filename=f"{base}.{ext}",
        background=background_tasks,
    )


# ── Run (for direct execution) ──────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
    )
