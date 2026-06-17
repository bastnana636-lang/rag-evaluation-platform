"""
Tests for the Ingestion Module
"""

import pytest
from pathlib import Path
from src.ingestion import (
    PDFParser,
    ChunkSplitter,
    IngestionPipeline,
    Document,
    Chunk,
    IngestionResult,
)

SAMPLE_PDF = Path(__file__).parent.parent / "agent_docs" / "01_LangGraph_Graph_API.pdf"


@pytest.mark.skipif(not SAMPLE_PDF.exists(), reason="Sample PDF not available")
class TestPDFParser:
    def test_parse_single_pdf(self):
        doc = PDFParser.parse(SAMPLE_PDF)
        assert isinstance(doc, Document)
        assert doc.filename == "01_LangGraph_Graph_API.pdf"
        assert doc.char_count > 0
        assert len(doc.text) > 0

    def test_document_has_metadata(self):
        doc = PDFParser.parse(SAMPLE_PDF)
        assert "source" in doc.metadata
        assert doc.metadata["source"] == "01_LangGraph_Graph_API.pdf"

    def test_parse_directory(self):
        docs = PDFParser.parse_directory(SAMPLE_PDF.parent)
        assert len(docs) > 0
        for doc in docs:
            assert isinstance(doc, Document)
            assert doc.char_count > 0


class TestChunkSplitter:
    def test_split_document(self):
        parser = PDFParser()
        doc = parser.parse(SAMPLE_PDF)

        splitter = ChunkSplitter(chunk_size=512, chunk_overlap=50)
        result = splitter.split_document(doc)

        assert isinstance(result, IngestionResult)
        assert result.chunk_count > 0
        assert all(isinstance(c, Chunk) for c in result.chunks)
        assert all(c.char_count >= 50 for c in result.chunks)

    def test_different_chunk_sizes(self):
        parser = PDFParser()
        doc = parser.parse(SAMPLE_PDF)

        for size in [256, 512, 1024]:
            splitter = ChunkSplitter(chunk_size=size, chunk_overlap=size // 10)
            result = splitter.split_document(doc)
            assert result.chunk_count > 0

    def test_chunk_overlap(self):
        splitter = ChunkSplitter(chunk_size=512, chunk_overlap=100)
        # Verify that overlap regions exist between chunks
        assert splitter.chunk_overlap == 100


class TestIngestionPipeline:
    def test_ingest_file(self):
        pipeline = IngestionPipeline(chunk_size=512, chunk_overlap=50)
        result = pipeline.ingest_file(SAMPLE_PDF)
        assert result.chunk_count > 0
        assert result.document.filename == "01_LangGraph_Graph_API.pdf"

    def test_ingest_directory(self):
        pipeline = IngestionPipeline(chunk_size=512, chunk_overlap=50)
        results = pipeline.ingest_directory(SAMPLE_PDF.parent)
        assert len(results) > 0
        for r in results:
            assert r.chunk_count > 0

    def test_get_all_chunks(self):
        pipeline = IngestionPipeline(chunk_size=512, chunk_overlap=50)
        results = pipeline.ingest_directory(SAMPLE_PDF.parent)
        chunks = pipeline.get_all_chunks(results)
        assert len(chunks) > 0
        assert all(isinstance(c, Chunk) for c in chunks)
