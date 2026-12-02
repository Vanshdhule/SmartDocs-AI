# backend/batch_processor.py
"""Memory-bounded PDF ingestion coordinator.

Files are processed sequentially because each document already sends embedding
requests in bounded batches. Keeping only one upload/pipeline active prevents a
set of large PDFs from being copied into memory simultaneously.
"""

import logging
import time
from typing import Any, Callable, Dict, List, Optional

from .ingestion_pipeline import DocumentIngestion

logger = logging.getLogger("smartdocs.batch")
MAX_WORKERS = 1  # retained for compatibility; ingestion is intentionally serial.

try:
    from config import DEFAULT_WORKSPACE_NAME
except ImportError:
    DEFAULT_WORKSPACE_NAME = "Default"


class BatchProcessor:
    def __init__(self):
        self._pipeline_factory = DocumentIngestion

    def process_files(
        self,
        files: List,
        workspace: str = DEFAULT_WORKSPACE_NAME,
        clean_text: bool = True,
        chunk_strategy: str = "tokens",
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        replace_existing: bool = False,
        generate_summary: bool = True,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> Dict[str, Any]:
        total = len(files)
        results: List[Dict[str, Any]] = []
        total_chunks = 0
        total_pages = 0
        started = time.time()
        logger.info("BatchProcessor: %s file(s), workspace='%s'", total, workspace)

        for index, uploaded in enumerate(files, 1):
            filename = getattr(uploaded, "name", str(uploaded))
            try:
                if hasattr(uploaded, "seek"):
                    uploaded.seek(0)
                result = self._process_one(
                    uploaded, workspace, clean_text, chunk_strategy,
                    chunk_size, chunk_overlap, replace_existing, generate_summary,
                )
            except Exception as exc:
                logger.exception("[%s/%s] %s failed", index, total, filename)
                result = {"file_name": filename, "success": False, "error": str(exc)}
            results.append(result)

            if result.get("success") and not result.get("already_indexed"):
                total_chunks += int(result.get("chunks", 0))
                total_pages += int(result.get("pages", 0))
            logger.info("[%s/%s] %s %s", index, total, filename,
                        "completed" if result.get("success") else "failed")

            if progress_callback:
                try:
                    progress_callback(index, total, filename)
                except Exception:
                    logger.debug("Progress callback failed", exc_info=True)

        elapsed = round(time.time() - started, 2)
        chunks_per_second = round(total_chunks / max(elapsed, 0.001), 1)
        return {
            "results": results,
            "successful": sum(1 for result in results if result.get("success")),
            "failed": sum(1 for result in results if not result.get("success")),
            "total_chunks": total_chunks,
            "total_pages": total_pages,
            "elapsed_seconds": elapsed,
            "chunks_per_sec": chunks_per_second,
            "workspace": workspace,
        }

    def _process_one(
        self,
        uploaded_file,
        workspace: str,
        clean_text: bool,
        chunk_strategy: str,
        chunk_size: int,
        chunk_overlap: int,
        replace_existing: bool,
        generate_summary: bool,
    ) -> Dict[str, Any]:
        pipeline = self._pipeline_factory(workspace=workspace)
        filename = getattr(uploaded_file, "name", "unknown.pdf")
        try:
            if hasattr(uploaded_file, "seek"):
                uploaded_file.seek(0)
            return pipeline.process_single_document(
                uploaded_file,
                clean_text=clean_text,
                chunk_strategy=chunk_strategy,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                replace_existing=replace_existing,
                generate_summary=generate_summary,
            )
        except Exception as exc:
            logger.error("_process_one failed for %s: %s", filename, exc)
            return {"file_name": filename, "success": False, "error": str(exc)}

    @staticmethod
    def stage_progress(stage: str) -> float:
        return {
            "extract": 0.20,
            "clean": 0.35,
            "chunk": 0.40,
            "embed": 0.65,
            "store": 0.80,
            "summarise": 1.00,
        }.get(stage, 0.0)
