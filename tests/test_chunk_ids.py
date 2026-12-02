"""Regression tests for deterministic, page-aware SmartDocs chunk IDs."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.text_chunker import TextChunker


def test_chunk_ids_are_unique_across_pages_of_the_same_pdf():
    chunker = TextChunker(default_chunk_size=100, default_overlap=20)
    page_one = chunker.chunk_by_tokens(
        "This is page one of the same PDF.", "same_document.pdf", 1,
        chunk_size=100, overlap=20,
    )
    page_two = chunker.chunk_by_tokens(
        "This is page two of the same PDF.", "same_document.pdf", 2,
        chunk_size=100, overlap=20,
    )
    ids = [chunk["chunk_id"] for chunk in page_one + page_two]
    assert len(ids) == len(set(ids))
    assert page_one[0]["chunk_id"] != page_two[0]["chunk_id"]


def test_chunk_ids_are_unique_across_many_chunks_and_pages():
    chunker = TextChunker(default_chunk_size=5, default_overlap=1)
    text = "one two three four five six seven eight nine ten eleven twelve"
    chunks = [
        chunk
        for page in (1, 2, 3)
        for chunk in chunker.chunk_by_tokens(
            text, "multi_page.pdf", page, chunk_size=5, overlap=1,
        )
    ]
    ids = [chunk["chunk_id"] for chunk in chunks]
    assert len(chunks) > 3
    assert len(ids) == len(set(ids))


def test_document_fingerprint_separates_replacements_with_same_filename():
    chunker = TextChunker(default_chunk_size=100, default_overlap=20)
    old = chunker.create_chunks(
        "old content", "same.pdf", 1, document_id="fingerprint_old",
    )
    new = chunker.create_chunks(
        "new content", "same.pdf", 1, document_id="fingerprint_new",
    )
    assert old[0]["chunk_id"] != new[0]["chunk_id"]


def test_chunk_id_contains_page_and_chunk_components():
    chunker = TextChunker(default_chunk_size=100, default_overlap=20)
    chunks = chunker.chunk_by_tokens(
        "Check the ID components.", "components.pdf", 7,
        chunk_size=100, overlap=20,
    )
    assert chunks[0]["chunk_id"].endswith("_p7_c0")
