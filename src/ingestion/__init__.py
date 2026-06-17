"""
Ingestion Module — Document Parsing, Chunking & Metadata
==========================================================
Handles: PDF/TXT/MD → text, text cleaning, chunk splitting, metadata extraction.
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter
from loguru import logger

from src.config import get_chunking_config, resolve_path

# Supported file extensions
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


# ── Data Models ──────────────────────────────────────────────


@dataclass
class Document:
    """Represents a parsed document before chunking."""

    id: str
    filename: str
    source_path: str
    text: str
    char_count: int
    page_count: int = 0
    metadata: dict = field(default_factory=dict)


@dataclass
class Chunk:
    """A single text chunk with metadata for embedding."""

    id: str
    document_id: str
    text: str
    chunk_index: int
    char_count: int
    metadata: dict = field(default_factory=dict)


@dataclass
class IngestionResult:
    """Result of a document ingestion run."""

    document: Document
    chunks: list[Chunk]
    chunk_count: int
    chunk_size: int
    chunk_overlap: int


# ── PDF Parser ────────────────────────────────────────────────


class PDFParser:
    """Parse PDF files into clean text using PyMuPDF."""

    @staticmethod
    def parse(file_path: str | Path) -> Document:
        """Parse a single PDF file into a Document."""
        file_path = Path(file_path)
        doc = fitz.open(str(file_path))
        pages_text: list[str] = []
        total_chars = 0

        page_count = len(doc)

        for page in doc:
            text = page.get_text("text")
            if text.strip():
                pages_text.append(text.strip())
                total_chars += len(text)

        doc.close()

        full_text = "\n\n".join(pages_text)
        doc_id = _generate_doc_id(full_text)

        return Document(
            id=doc_id,
            filename=file_path.name,
            source_path=str(file_path.resolve()),
            text=full_text,
            char_count=total_chars,
            page_count=page_count,
            metadata={
                "source": file_path.name,
                "file_path": str(file_path),
                "extension": file_path.suffix,
            },
        )

    @staticmethod
    def parse_directory(directory: str | Path) -> list[Document]:
        """Parse all PDF files in a directory."""
        directory = Path(directory)
        pdf_files = sorted(directory.glob("*.pdf"))
        logger.info(f"Found {len(pdf_files)} PDF files in {directory}")

        documents: list[Document] = []
        for pdf_path in pdf_files:
            try:
                doc = PDFParser.parse(pdf_path)
                documents.append(doc)
                logger.debug(
                    f"Parsed {pdf_path.name}: "
                    f"{doc.char_count} chars, {doc.page_count} pages"
                )
            except Exception as e:
                logger.error(f"Failed to parse {pdf_path.name}: {e}")

        total_chars = sum(d.char_count for d in documents)
        logger.info(
            f"Parsed {len(documents)} documents, "
            f"{total_chars:,} total characters"
        )
        return documents


# ── TXT Parser ─────────────────────────────────────────────────


class TxtParser:
    """Parse plain text files into a Document."""

    @staticmethod
    def parse(file_path: str | Path) -> Document:
        """Parse a single TXT file into a Document."""
        file_path = Path(file_path)
        with open(file_path, encoding="utf-8") as f:
            text = f.read().strip()

        doc_id = _generate_doc_id(text)

        return Document(
            id=doc_id,
            filename=file_path.name,
            source_path=str(file_path.resolve()),
            text=text,
            char_count=len(text),
            page_count=0,
            metadata={
                "source": file_path.name,
                "file_path": str(file_path),
                "extension": file_path.suffix,
            },
        )

    @staticmethod
    def parse_directory(directory: str | Path) -> list[Document]:
        """Parse all TXT files in a directory."""
        directory = Path(directory)
        txt_files = sorted(directory.glob("*.txt"))
        logger.info(f"Found {len(txt_files)} TXT files in {directory}")

        documents: list[Document] = []
        for txt_path in txt_files:
            try:
                doc = TxtParser.parse(txt_path)
                documents.append(doc)
                logger.debug(
                    f"Parsed {txt_path.name}: {doc.char_count} chars"
                )
            except Exception as e:
                logger.error(f"Failed to parse {txt_path.name}: {e}")

        return documents


# ── Markdown Parser ─────────────────────────────────────────────


class MarkdownParser:
    """Parse Markdown files into a Document."""

    @staticmethod
    def parse(file_path: str | Path) -> Document:
        """Parse a single Markdown file into a Document."""
        file_path = Path(file_path)
        with open(file_path, encoding="utf-8") as f:
            text = f.read().strip()

        doc_id = _generate_doc_id(text)

        return Document(
            id=doc_id,
            filename=file_path.name,
            source_path=str(file_path.resolve()),
            text=text,
            char_count=len(text),
            page_count=0,
            metadata={
                "source": file_path.name,
                "file_path": str(file_path),
                "extension": file_path.suffix,
                "format": "markdown",
            },
        )

    @staticmethod
    def parse_directory(directory: str | Path) -> list[Document]:
        """Parse all Markdown files in a directory."""
        directory = Path(directory)
        md_files = sorted(directory.glob("*.md"))
        logger.info(f"Found {len(md_files)} Markdown files in {directory}")

        documents: list[Document] = []
        for md_path in md_files:
            try:
                doc = MarkdownParser.parse(md_path)
                documents.append(doc)
                logger.debug(
                    f"Parsed {md_path.name}: {doc.char_count} chars"
                )
            except Exception as e:
                logger.error(f"Failed to parse {md_path.name}: {e}")

        return documents


# ── Unified Document Parser ─────────────────────────────────────


class DocumentParser:
    """Unified parser that handles PDF, TXT, and Markdown files."""

    _PARSERS = {
        ".pdf": PDFParser,
        ".txt": TxtParser,
        ".md": MarkdownParser,
    }

    @staticmethod
    def parse(file_path: str | Path) -> Document:
        """Parse a single file based on its extension."""
        file_path = Path(file_path)
        ext = file_path.suffix.lower()
        parser = DocumentParser._PARSERS.get(ext)
        if parser is None:
            raise ValueError(
                f"Unsupported file format: {ext}. "
                f"Supported: {', '.join(DocumentParser._PARSERS.keys())}"
            )
        return parser.parse(file_path)

    @staticmethod
    def parse_directory(directory: str | Path) -> list[Document]:
        """Parse all supported files in a directory."""
        directory = Path(directory)
        extensions = set(DocumentParser._PARSERS.keys())
        files = sorted(
            f for f in directory.iterdir()
            if f.is_file() and f.suffix.lower() in extensions
        )

        logger.info(
            f"Found {len(files)} documents in {directory} "
            f"(formats: {', '.join(extensions)})"
        )

        documents: list[Document] = []
        for file_path in files:
            ext = file_path.suffix.lower()
            parser = DocumentParser._PARSERS[ext]
            try:
                doc = parser.parse(file_path)
                documents.append(doc)
                logger.debug(
                    f"Parsed {file_path.name}: "
                    f"{doc.char_count} chars, {doc.page_count} pages"
                )
            except Exception as e:
                logger.error(f"Failed to parse {file_path.name}: {e}")

        total_chars = sum(d.char_count for d in documents)
        logger.info(
            f"Parsed {len(documents)} documents, "
            f"{total_chars:,} total characters"
        )
        return documents


# ── Chunk Splitter ────────────────────────────────────────────


class ChunkSplitter:
    """Split document text into overlapping chunks."""

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ):
        config = get_chunking_config()
        self.chunk_size = chunk_size or config["chunk_size"]
        self.chunk_overlap = chunk_overlap or config["chunk_overlap"]

        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", "。", ".", " ", ""],
            length_function=len,
        )

    def split_document(
        self,
        document: Document,
    ) -> IngestionResult:
        """Split a single document into chunks."""
        raw_texts = self._splitter.split_text(document.text)
        chunks: list[Chunk] = []

        for i, text in enumerate(raw_texts):
            chunk = Chunk(
                id=_generate_chunk_id(document.id, i, text),
                document_id=document.id,
                text=text.strip(),
                chunk_index=i,
                char_count=len(text),
                metadata={
                    "document_id": document.id,
                    "source": document.filename,
                    "chunk_index": i,
                    "chunk_size": self.chunk_size,
                    "chunk_overlap": self.chunk_overlap,
                },
            )
            chunks.append(chunk)

        # Filter out empty or too-short chunks
        chunks = [c for c in chunks if c.char_count >= 50]

        logger.info(
            f"Split '{document.filename}' into {len(chunks)} chunks "
            f"(size={self.chunk_size}, overlap={self.chunk_overlap})"
        )

        return IngestionResult(
            document=document,
            chunks=chunks,
            chunk_count=len(chunks),
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

    def split_documents(
        self,
        documents: list[Document],
    ) -> list[IngestionResult]:
        """Split multiple documents."""
        results: list[IngestionResult] = []
        for doc in documents:
            results.append(self.split_document(doc))

        total_chunks = sum(r.chunk_count for r in results)
        logger.info(f"Total: {total_chunks} chunks from {len(documents)} documents")
        return results


# ── Ingestion Pipeline ────────────────────────────────────────


class IngestionPipeline:
    """Full document ingestion pipeline: parse → split."""

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ):
        self.parser = DocumentParser()
        self.splitter = ChunkSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def ingest_file(
        self,
        file_path: str | Path,
    ) -> IngestionResult:
        """Parse and split a single file (PDF, TXT, or Markdown)."""
        document = self.parser.parse(file_path)
        return self.splitter.split_document(document)

    def ingest_directory(
        self,
        directory: str | Path | None = None,
    ) -> list[IngestionResult]:
        """Parse and split all supported documents in a directory."""
        if directory is None:
            config = get_chunking_config()
            directory = resolve_path("agent_docs")

        documents = self.parser.parse_directory(directory)
        return self.splitter.split_documents(documents)

    def get_all_chunks(
        self,
        results: list[IngestionResult],
    ) -> list[Chunk]:
        """Flatten all chunks from ingestion results."""
        all_chunks: list[Chunk] = []
        for result in results:
            all_chunks.extend(result.chunks)
        return all_chunks


# ── Helpers ───────────────────────────────────────────────────


def _generate_doc_id(text: str) -> str:
    """Generate a stable document ID from content hash."""
    hash_hex = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    return f"doc_{hash_hex}"


def _generate_chunk_id(doc_id: str, index: int, text: str) -> str:
    """Generate a stable chunk ID."""
    hash_hex = hashlib.sha256(f"{doc_id}_{index}_{text[:100]}".encode()).hexdigest()[:12]
    return f"chunk_{hash_hex}"


# ── Quick Entry Point ─────────────────────────────────────────


def run_ingestion(
    source_dir: str | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[IngestionResult]:
    """
    Convenience function: parse documents (PDF/TXT/MD) and return chunked results.

    Usage:
        results = run_ingestion()
        for r in results:
            print(f"{r.document.filename}: {r.chunk_count} chunks")
    """
    pipeline = IngestionPipeline(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return pipeline.ingest_directory(source_dir)
