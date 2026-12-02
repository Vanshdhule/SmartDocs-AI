"""PDF input guard tests; no fixture PDF or external API required."""
import io

import pytest
import backend.pdf_processor as pdf_module
from backend.pdf_processor import PDFProcessingError, PDFProcessor


def test_rejects_non_pdf_input():
    with pytest.raises(PDFProcessingError, match="valid PDF"):
        PDFProcessor._read_pdf_bytes(io.BytesIO(b"not a PDF file"))


def test_rejects_empty_input():
    with pytest.raises(PDFProcessingError, match="empty"):
        PDFProcessor._read_pdf_bytes(io.BytesIO(b""))


def test_rejects_file_over_configured_size(monkeypatch):
    monkeypatch.setattr(pdf_module, "MAX_FILE_SIZE_MB", 1)
    oversized = io.BytesIO(b"%PDF-1.4\n" + (b"x" * (1024 * 1024)))
    with pytest.raises(PDFProcessingError, match="configured limit"):
        PDFProcessor._read_pdf_bytes(oversized)


def test_valid_pdf_header_is_accepted_by_input_guard():
    source = io.BytesIO(b"%PDF-1.4\nsmall fake document")
    assert PDFProcessor._read_pdf_bytes(source).startswith(b"%PDF-")
    assert source.tell() == 0
