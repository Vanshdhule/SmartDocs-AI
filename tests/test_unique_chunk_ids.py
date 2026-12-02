"""Additional regression coverage for the current page-aware chunk ID logic."""
from backend.text_chunker import TextChunker


def test_chunk_ids_do_not_collide_when_page_local_indexes_restart():
    chunker = TextChunker(default_chunk_size=5, default_overlap=1)
    text = "one two three four five six seven eight nine ten"
    first_page = chunker.chunk_by_tokens(text, "book.pdf", 1, 5, 1)
    second_page = chunker.chunk_by_tokens(text, "book.pdf", 2, 5, 1)
    first_ids = {item["chunk_id"] for item in first_page}
    second_ids = {item["chunk_id"] for item in second_page}
    assert first_ids.isdisjoint(second_ids)
