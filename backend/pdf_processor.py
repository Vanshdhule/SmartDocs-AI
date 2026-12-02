# backend/pdf_processor.py
"""PDF extraction with bounded reads and a PyMuPDF/pdfplumber fallback."""

import io
import logging
from typing import Any, BinaryIO, Dict, List

try:
    from config import MAX_FILE_SIZE_MB
except ImportError:
    MAX_FILE_SIZE_MB = 10

try:
    import fitz
    PYMUPDF_AVAILABLE = True
except (ImportError, OSError):
    fitz = None
    PYMUPDF_AVAILABLE = False

import pdfplumber

logger = logging.getLogger("smartdocs.pdf_processor")


class PDFProcessingError(Exception):
    """Raised when a PDF cannot safely be read or text cannot be extracted."""


class PDFProcessor:
    """Extract text from uploaded files without repeatedly reading the stream."""

    @staticmethod
    def _read_pdf_bytes(file: BinaryIO) -> bytes:
        if file is None or not hasattr(file, "read"):
            raise PDFProcessingError("A readable PDF file is required.")
        try:
            if hasattr(file, "seek"):
                file.seek(0)
            max_bytes = int(MAX_FILE_SIZE_MB * 1024 * 1024)
            # Read one byte beyond the limit so oversized files can be rejected
            # without duplicating an unbounded upload in memory.
            data = file.read(max_bytes + 1)
            if hasattr(file, "seek"):
                file.seek(0)
        except Exception as exc:
            raise PDFProcessingError(f"Could not read uploaded PDF: {exc}") from exc

        if not isinstance(data, (bytes, bytearray)) or not data:
            raise PDFProcessingError("The uploaded file is empty.")
        max_bytes = int(MAX_FILE_SIZE_MB * 1024 * 1024)
        if len(data) > max_bytes:
            raise PDFProcessingError(
                f"PDF is {len(data) / (1024 * 1024):.1f} MB; "
                f"the configured limit is {MAX_FILE_SIZE_MB} MB."
            )
        # The PDF header is allowed to occur within the first 1 KB per the spec.
        if b"%PDF-" not in bytes(data[:1024]):
            raise PDFProcessingError("The uploaded file does not appear to be a valid PDF.")
        return bytes(data)

    @staticmethod
    def _no_text_error() -> PDFProcessingError:
        return PDFProcessingError(
            "No selectable text was found in this PDF. It may be scanned or image-only; "
            "OCR is not configured in this version of SmartDocs AI."
        )

    def extract_text_pymupdf(self, file: BinaryIO) -> List[Dict[str, Any]]:
        if not PYMUPDF_AVAILABLE:
            raise PDFProcessingError("PyMuPDF is not available on this system.")
        pdf_bytes = self._read_pdf_bytes(file)
        doc = None
        try:
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            if doc.is_encrypted:
                raise PDFProcessingError("This PDF is password-protected.")
            if doc.page_count == 0:
                raise PDFProcessingError("This PDF has no pages.")
            pages = [
                {"page_number": idx + 1, "text": (doc.load_page(idx).get_text() or "").strip()}
                for idx in range(doc.page_count)
            ]
            if all(not page["text"] for page in pages):
                raise self._no_text_error()
            return pages
        except PDFProcessingError:
            raise
        except Exception as exc:
            raise PDFProcessingError(f"PyMuPDF extraction failed: {exc}") from exc
        finally:
            if doc is not None:
                doc.close()

    def extract_text_pdfplumber(self, file: BinaryIO) -> List[Dict[str, Any]]:
        pdf_bytes = self._read_pdf_bytes(file)
        try:
            with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
                if not pdf.pages:
                    raise PDFProcessingError("This PDF has no pages.")
                pages = [
                    {"page_number": idx + 1, "text": (page.extract_text() or "").strip()}
                    for idx, page in enumerate(pdf.pages)
                ]
            if all(not page["text"] for page in pages):
                raise self._no_text_error()
            return pages
        except PDFProcessingError:
            raise
        except Exception as exc:
            raise PDFProcessingError(f"pdfplumber extraction failed: {exc}") from exc

    def get_pdf_metadata(self, file: BinaryIO) -> Dict[str, Any]:
        if not PYMUPDF_AVAILABLE:
            raise PDFProcessingError("PyMuPDF is not available on this system.")
        pdf_bytes = self._read_pdf_bytes(file)
        doc = None
        try:
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            if doc.is_encrypted:
                raise PDFProcessingError("This PDF is password-protected.")
            meta = doc.metadata or {}
            return {
                "page_count": doc.page_count,
                "title": meta.get("title") or "Unknown",
                "author": meta.get("author") or "Unknown",
            }
        except PDFProcessingError:
            raise
        except Exception as exc:
            raise PDFProcessingError(f"Metadata extraction failed: {exc}") from exc
        finally:
            if doc is not None:
                doc.close()

    def extract_text(self, uploaded_file) -> List[Dict[str, Any]]:
        """Try PyMuPDF first, then pdfplumber using the same bounded byte buffer."""
        pdf_bytes = self._read_pdf_bytes(uploaded_file)
        primary_error = None

        if PYMUPDF_AVAILABLE:
            doc = None
            try:
                doc = fitz.open(stream=pdf_bytes, filetype="pdf")
                if doc.is_encrypted:
                    raise PDFProcessingError("This PDF is password-protected.")
                if doc.page_count == 0:
                    raise PDFProcessingError("This PDF has no pages.")
                pages = [
                    {"page_number": idx + 1, "text": (doc.load_page(idx).get_text() or "").strip()}
                    for idx in range(doc.page_count)
                ]
                if any(page["text"] for page in pages):
                    logger.debug("PyMuPDF extracted %s pages", len(pages))
                    return pages
                primary_error = self._no_text_error()
            except PDFProcessingError as exc:
                primary_error = exc
            except Exception as exc:
                primary_error = PDFProcessingError(f"PyMuPDF extraction failed: {exc}")
            finally:
                if doc is not None:
                    doc.close()

        try:
            with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
                if not pdf.pages:
                    raise PDFProcessingError("This PDF has no pages.")
                pages = [
                    {"page_number": idx + 1, "text": (page.extract_text() or "").strip()}
                    for idx, page in enumerate(pdf.pages)
                ]
            if all(not page["text"] for page in pages):
                raise self._no_text_error()
            logger.debug("pdfplumber extracted %s pages", len(pages))
            return pages
        except PDFProcessingError as fallback_error:
            if primary_error and str(primary_error) != str(fallback_error):
                raise PDFProcessingError(
                    f"PDF extraction failed. PyMuPDF: {primary_error}. "
                    f"pdfplumber: {fallback_error}"
                ) from fallback_error
            raise
        except Exception as fallback_error:
            raise PDFProcessingError(
                f"PDF extraction failed: {fallback_error}"
            ) from fallback_error
