# backend/ingestion_pipeline.py
"""End-to-end PDF ingestion with staged replacement and bounded embedding batches."""

import hashlib
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List

from .pdf_processor import PDFProcessor, PDFProcessingError
from .text_cleaner import TextCleaner
from .text_chunker import TextChunker
from .embeddings import EmbeddingGenerator
from .vector_db import VectorDatabase, VectorDBError

try:
    from config import (
        DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_STRATEGY,
        SUMMARY_CHUNKS, DEFAULT_WORKSPACE_NAME, EMBEDDING_BATCH_SIZE,
        EMBEDDING_MODEL, EMBEDDING_DIMENSION,
    )
except ImportError:
    DEFAULT_CHUNK_SIZE = 500
    DEFAULT_CHUNK_OVERLAP = 100
    DEFAULT_CHUNK_STRATEGY = "tokens"
    SUMMARY_CHUNKS = 5
    DEFAULT_WORKSPACE_NAME = "Default"
    EMBEDDING_BATCH_SIZE = 32
    EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b"
    EMBEDDING_DIMENSION = 2048

logger = logging.getLogger("smartdocs.ingestion")


def _safe_source_filename(value: Any) -> str:
    """Keep a display-safe basename; never allow a client filename to be a path."""
    raw = str(value or "uploaded.pdf").replace("\\", "/")
    name = Path(raw).name
    name = re.sub(r"[\x00-\x1f\x7f]", "", name).strip().strip(".")
    return name or "uploaded.pdf"


def _batches(items: List[Dict[str, Any]], batch_size: int):
    size = max(1, int(batch_size))
    for start in range(0, len(items), size):
        yield items[start:start + size]


class DocumentIngestion:
    STAGES = [
        "INITIALIZED", "PDF_EXTRACTION", "TEXT_CLEANING", "CHUNKING",
        "EMBEDDING", "VECTOR_STORAGE", "SUMMARISING", "COMPLETED", "FAILED",
    ]

    def __init__(self, workspace: str = DEFAULT_WORKSPACE_NAME):
        self.pdf_processor = PDFProcessor()
        self.text_cleaner = TextCleaner()
        self.text_chunker = TextChunker()
        self.embedding_generator = EmbeddingGenerator()
        self.vector_db = VectorDatabase(workspace=workspace)
        self.workspace = workspace
        self.current_stage = "INITIALIZED"
        self.files_processed = 0
        self.total_files = 0
        self.start_time = None

    def switch_workspace(self, workspace: str) -> None:
        self.vector_db.set_workspace(workspace)
        self.workspace = workspace
        logger.info("Pipeline workspace switched to '%s'", workspace)

    def get_processing_status(self) -> Dict[str, Any]:
        elapsed = time.time() - self.start_time if self.start_time else 0
        return {
            "stage": self.current_stage,
            "workspace": self.workspace,
            "files_processed": self.files_processed,
            "total_files": self.total_files,
            "progress_percent": int((self.files_processed / self.total_files) * 100)
            if self.total_files else 0,
            "elapsed_seconds": round(elapsed, 2),
        }

    def rollback_on_error(self, document_ids: List[str]) -> None:
        try:
            if document_ids:
                logger.warning("Rolling back %s newly staged chunks", len(document_ids))
                self.vector_db.delete_documents(document_ids)
        except Exception as exc:
            logger.error("Rollback failed: %s", exc)

    def process_single_document(
        self,
        uploaded_file,
        clean_text: bool = True,
        chunk_strategy: str = DEFAULT_CHUNK_STRATEGY,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        replace_existing: bool = False,
        generate_summary: bool = True,
    ) -> Dict[str, Any]:
        start_time = time.time()
        filename = _safe_source_filename(getattr(uploaded_file, "name", "unknown.pdf"))
        old_ids: List[str] = []
        new_ids: List[str] = []
        rollback_ids: List[str] = []
        logger.info("[%s] Starting ingestion for '%s'", self.workspace, filename)

        try:
            old_ids = self.vector_db.get_source_file_ids(filename)
            if old_ids and not replace_existing:
                logger.info("Skipping '%s' — already indexed in '%s'", filename, self.workspace)
                return {
                    "file_name": filename,
                    "success": True,
                    "already_indexed": True,
                    "existing_chunks": len(old_ids),
                    "pages": 0,
                    "chunks": len(old_ids),
                    "processing_time": 0.0,
                    "chunks_per_sec": 0.0,
                    "summary": "",
                    "workspace": self.workspace,
                }

            # 1. Extract. PDFProcessor enforces size and PDF signature checks.
            self.current_stage = "PDF_EXTRACTION"
            raw_pages = self.pdf_processor.extract_text(uploaded_file)
            if not raw_pages:
                raise PDFProcessingError("No text extracted from PDF.")
            pages = []
            for index, page in enumerate(raw_pages):
                if isinstance(page, dict):
                    pages.append({
                        "page_number": int(page.get("page_number", index + 1)),
                        "text": str(page.get("text", "")),
                    })
                elif isinstance(page, str):
                    pages.append({"page_number": index + 1, "text": page})
            if not pages:
                raise PDFProcessingError("PDF extraction returned no pages.")

            # This fingerprint distinguishes different content versions of a
            # same-named PDF and lets replacement be staged before old data is deleted.
            source_text = "\n".join(
                f"[page:{page['page_number']}]\n{page['text']}" for page in pages
            )
            fingerprint_payload = "\0".join((
                filename, source_text, str(bool(clean_text)), str(chunk_strategy),
                str(chunk_size), str(chunk_overlap),
            ))
            document_id = hashlib.sha256(
                fingerprint_payload.encode("utf-8")
            ).hexdigest()[:16]

            # 2. Clean while keeping paragraph and line boundaries.
            self.current_stage = "TEXT_CLEANING"
            cleaned_pages = []
            for page in pages:
                text = self.text_cleaner.clean_text(page["text"]) if clean_text else page["text"]
                if text and text.strip():
                    cleaned_pages.append({"page_number": page["page_number"], "text": text})
            if not cleaned_pages:
                raise PDFProcessingError("All pages were empty after text cleaning.")

            # 3. Chunk with the user-selected size; chunk IDs include document
            # fingerprint + page number + page-local chunk index.
            self.current_stage = "CHUNKING"
            self.text_chunker.default_chunk_size = int(chunk_size)
            self.text_chunker.default_overlap = int(chunk_overlap)
            all_chunks: List[Dict[str, Any]] = []
            for page in cleaned_pages:
                page_chunks = self.text_chunker.create_chunks(
                    text=page["text"],
                    source_file=filename,
                    page_number=page["page_number"],
                    strategy=chunk_strategy,
                    document_id=document_id,
                )
                for chunk in page_chunks:
                    chunk["document_id"] = document_id
                    all_chunks.append(chunk)
            if not all_chunks:
                raise ValueError("Chunking produced no output.")

            new_ids = [chunk["chunk_id"] for chunk in all_chunks]
            if len(new_ids) != len(set(new_ids)):
                raise ValueError("Chunker generated duplicate IDs for this document.")
            old_id_set = set(old_ids)
            rollback_ids = [chunk_id for chunk_id in new_ids if chunk_id not in old_id_set]

            # 4. Embed and upsert in bounded batches. Old records are preserved
            # until every new batch is stored successfully.
            self.current_stage = "EMBEDDING"
            embed_start = time.time()
            for batch_index, chunk_batch in enumerate(_batches(all_chunks, EMBEDDING_BATCH_SIZE), 1):
                embedded_batch = self.embedding_generator.prepare_embedding_data(chunk_batch)
                self.current_stage = "VECTOR_STORAGE"
                self.vector_db.add_documents(embedded_batch)
                logger.debug(
                    "Stored batch %s for '%s' (%s chunks)",
                    batch_index, filename, len(embedded_batch),
                )
            embed_time = max(time.time() - embed_start, 0.001)
            chunks_per_second = round(len(all_chunks) / embed_time, 1)

            # Commit replacement only after every new chunk is safely present.
            stale_old_ids = [chunk_id for chunk_id in old_ids if chunk_id not in set(new_ids)]
            if stale_old_ids:
                try:
                    self.vector_db.delete_documents(stale_old_ids)
                except Exception:
                    # Keep the previous version intact if stale-record cleanup fails.
                    self.rollback_on_error(rollback_ids)
                    raise

            # 5. Optional summary. Failures here do not roll back a successful index.
            summary = ""
            if generate_summary:
                self.current_stage = "SUMMARISING"
                try:
                    from .qa_engine import QAEngine
                    summary_qa = QAEngine()
                    summary_chunks = [
                        {"page_number": chunk["page_number"], "text": chunk["text"]}
                        for chunk in all_chunks[:SUMMARY_CHUNKS]
                    ]
                    summary = summary_qa.summarize_document(summary_chunks, filename)
                except Exception as exc:
                    logger.warning("Summary skipped for '%s': %s", filename, exc)

            processing_time = round(time.time() - start_time, 2)
            self.current_stage = "COMPLETED"
            logger.info(
                "[%s] Ingestion complete: '%s' — %s pages, %s chunks",
                self.workspace, filename, len(pages), len(all_chunks),
            )
            return {
                "file_name": filename,
                "pages": len(pages),
                "chunks": len(all_chunks),
                "processing_time": processing_time,
                "chunks_per_sec": chunks_per_second,
                "success": True,
                "already_indexed": False,
                "summary": summary,
                "workspace": self.workspace,
                "document_id": document_id,
                "embedding_model": EMBEDDING_MODEL,
                "embedding_dimension": EMBEDDING_DIMENSION,
            }

        except Exception as exc:
            self.current_stage = "FAILED"
            logger.error("[%s] Ingestion failed for '%s': %s", self.workspace, filename, exc)
            # Never delete IDs belonging to the previously committed version.
            self.rollback_on_error(rollback_ids)
            return {
                "file_name": filename,
                "success": False,
                "error": str(exc),
                "workspace": self.workspace,
            }

    def process_multiple_documents(
        self,
        pdf_paths: List = None,
        pdf_files: List = None,
        uploaded_files: List = None,
    ) -> Dict[str, Any]:
        files = pdf_paths or pdf_files or uploaded_files
        if not files:
            raise ValueError("No PDF files provided.")
        self.start_time = time.time()
        self.total_files = len(files)
        self.files_processed = 0
        results, errors = [], []
        for item in files:
            try:
                if isinstance(item, (str, bytes, os.PathLike)):
                    with open(item, "rb") as file_obj:
                        result = self.process_single_document(file_obj)
                    filename = os.path.basename(item)
                else:
                    if hasattr(item, "seek"):
                        item.seek(0)
                    result = self.process_single_document(item)
                    filename = getattr(item, "name", "unknown.pdf")
                results.append(result)
                if not result.get("success"):
                    errors.append({"file": filename, "error": result.get("error", "Unknown error")})
            except Exception as exc:
                filename = getattr(item, "name", str(item))
                errors.append({"file": filename, "error": str(exc)})
                results.append({"file_name": filename, "success": False, "error": str(exc)})
            self.files_processed += 1
        self.current_stage = "COMPLETED"
        return {
            "results": results,
            "successful": sum(1 for result in results if result.get("success")),
            "failed": sum(1 for result in results if not result.get("success")),
            "errors": errors,
        }
