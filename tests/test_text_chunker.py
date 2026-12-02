# tests/test_text_chunker.py
"""Unit tests for TextChunker — no OpenAI calls needed (uses tiktoken locally)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from backend.text_chunker import TextChunker


@pytest.fixture
def chunker():
    return TextChunker(default_chunk_size=200, default_overlap=20)


SAMPLE_TEXT = (
    "Artificial intelligence is transforming every industry. "
    "Machine learning models are being deployed at scale. "
    "Natural language processing enables computers to understand human speech. "
    "Deep learning has revolutionised image recognition tasks. "
    "Reinforcement learning allows agents to learn from their environment. "
) * 10   # ~500 tokens


class TestCountTokens:
    def test_non_zero_for_text(self, chunker):
        assert chunker.count_tokens("hello world") > 0

    def test_empty_string(self, chunker):
        assert chunker.count_tokens("") == 0


class TestChunkByTokens:
    def test_returns_list(self, chunker):
        chunks = chunker.chunk_by_tokens(SAMPLE_TEXT, "doc.pdf", 1)
        assert isinstance(chunks, list)
        assert len(chunks) > 0

    def test_all_chunks_have_required_keys(self, chunker):
        required = {"chunk_id", "chunk_index", "text", "source_file",
                    "page_number", "token_count"}
        for chunk in chunker.chunk_by_tokens(SAMPLE_TEXT, "doc.pdf", 1):
            assert required.issubset(chunk.keys())

    def test_chunk_ids_are_unique(self, chunker):
        chunks = chunker.chunk_by_tokens(SAMPLE_TEXT, "doc.pdf", 1)
        ids = [c["chunk_id"] for c in chunks]
        assert len(ids) == len(set(ids))

    def test_empty_text_returns_empty(self, chunker):
        assert chunker.chunk_by_tokens("", "doc.pdf", 1) == []

    def test_source_file_propagated(self, chunker):
        chunks = chunker.chunk_by_tokens(SAMPLE_TEXT, "myfile.pdf", 3)
        assert all(c["source_file"] == "myfile.pdf" for c in chunks)

    def test_page_number_propagated(self, chunker):
        chunks = chunker.chunk_by_tokens(SAMPLE_TEXT, "doc.pdf", 7)
        assert all(c["page_number"] == 7 for c in chunks)


class TestChunkBySentences:
    def test_returns_chunks(self, chunker):
        chunks = chunker.chunk_by_sentences(SAMPLE_TEXT, "doc.pdf", 1)
        assert len(chunks) > 0

    def test_empty_text(self, chunker):
        assert chunker.chunk_by_sentences("", "doc.pdf", 1) == []


class TestMergeSmallChunks:
    def test_merges_tiny_chunks(self, chunker):
        tiny = [
            {"text": "hi", "token_count": 1, "char_count": 2, "word_count": 1,
             "chunk_id": f"x_{i}", "chunk_index": i,
             "source_file": "f.pdf", "page_number": 1}
            for i in range(5)
        ]
        merged = chunker.merge_small_chunks(tiny, min_tokens=10)
        assert len(merged) < len(tiny)

    def test_empty_input(self, chunker):
        assert chunker.merge_small_chunks([]) == []


class TestCreateChunks:
    def test_tokens_strategy(self, chunker):
        chunks = chunker.create_chunks(SAMPLE_TEXT, "doc.pdf", 1, strategy="tokens")
        assert len(chunks) > 0

    def test_sentences_strategy(self, chunker):
        chunks = chunker.create_chunks(SAMPLE_TEXT, "doc.pdf", 1, strategy="sentences")
        assert len(chunks) > 0

    def test_optimal_size_short_doc(self, chunker):
        short_text = "Short document. " * 10
        assert chunker.calculate_optimal_chunk_size(short_text) == 500

    def test_optimal_size_long_doc(self, chunker):
        long_text = "word " * 21000   # 21 000 tokens with cl100k_base → returns 1500
        assert chunker.calculate_optimal_chunk_size(long_text) == 1500

class TestChunkerSettings:
    def test_overlap_at_or_above_chunk_size_is_clamped(self, chunker):
        chunks = chunker.chunk_by_tokens(
            SAMPLE_TEXT, "overlap.pdf", 1, chunk_size=10, overlap=10,
        )
        assert len(chunks) > 1

    def test_create_chunks_respects_configured_chunk_size(self, chunker):
        chunker.default_chunk_size = 20
        chunker.default_overlap = 2
        chunker.merge_small_chunks = lambda items: items
        chunks = chunker.create_chunks(
            SAMPLE_TEXT, "size.pdf", 1, strategy="tokens",
        )
        assert chunks
        assert all(chunk["token_count"] <= 20 for chunk in chunks)


    def test_zero_sentence_overlap_does_not_retain_previous_sentences(self, chunker, monkeypatch):
        monkeypatch.setattr("backend.text_chunker.sent_tokenize", lambda _text: ["one", "two", "three"])
        monkeypatch.setattr(chunker, "count_tokens", lambda text: len(text.split()))
        chunks = chunker.chunk_by_sentences(
            "one two three", "sentences.pdf", 1,
            max_tokens=1, overlap_sentences=0,
        )
        assert [chunk["text"] for chunk in chunks] == ["one", "two", "three"]
