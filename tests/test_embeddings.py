# tests/test_embeddings.py
"""
Unit tests for EmbeddingGenerator.
All NVIDIA API calls are mocked — no API key or credits required.

Covers passage/query modes and the configured Nemotron 3.5 Embed dimensions.
"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from unittest.mock import patch, MagicMock, call


FAKE_EMBEDDING = [0.1] * 2048


def _make_mock_response():
    resp = MagicMock()
    resp.data = [MagicMock(embedding=FAKE_EMBEDDING)]
    return resp


@pytest.fixture
def generator(tmp_path, monkeypatch):
    """Return an EmbeddingGenerator with mocked OpenAI client and temp cache."""
    monkeypatch.setenv("NVIDIA_EMBEDDING_API_KEY", "nvapi-test-key")

    cache_file = tmp_path / "embedding_cache.json"
    monkeypatch.setattr("backend.embeddings.EMBEDDING_CACHE_FILE", cache_file)

    with patch("backend.embeddings.OpenAI") as MockOpenAI:
        mock_client = MagicMock()
        mock_client.embeddings.create.return_value = _make_mock_response()
        MockOpenAI.return_value = mock_client

        from backend.embeddings import EmbeddingGenerator
        gen = EmbeddingGenerator()
        gen.client = mock_client
        yield gen


# ── Core embedding tests ───────────────────────────────────────────────────────

class TestGenerateEmbedding:
    def test_returns_correct_dimension(self, generator):
        result = generator.generate_embedding("test text")
        assert len(result) == 2048

    def test_returns_list_of_floats(self, generator):
        result = generator.generate_embedding("test text")
        assert isinstance(result, list)
        assert all(isinstance(v, float) for v in result)

    def test_default_input_type_is_passage(self, generator):
        """Default input_type must be 'passage' for document indexing."""
        generator.generate_embedding("test text")
        call_kwargs = generator.client.embeddings.create.call_args
        extra_body  = call_kwargs.kwargs.get("extra_body", {})
        assert extra_body.get("input_type") == "passage"
        assert extra_body.get("dimensions") == 2048
        assert extra_body.get("embedding_type") == "float"

    def test_query_input_type_is_passed(self, generator):
        """When input_type='query' is passed, API must receive it."""
        generator.generate_embedding("what is RAG?", input_type="query")
        call_kwargs = generator.client.embeddings.create.call_args
        extra_body  = call_kwargs.kwargs.get("extra_body", {})
        assert extra_body.get("input_type") == "query"
        assert extra_body.get("dimensions") == 2048

    def test_passage_and_query_have_separate_caches(self, generator):
        """
        Same text with different input_type must produce separate cache entries.
        If they shared a cache key, a query embedding could be served as a passage
        embedding (or vice versa), causing near-zero cosine similarity.
        """
        generator.generate_embedding("hello world", input_type="passage")
        generator.generate_embedding("hello world", input_type="query")
        # Both must have called the API — different cache keys
        assert generator.client.embeddings.create.call_count == 2

    def test_cache_hit_same_input_type(self, generator):
        """Same text AND same input_type should hit cache on second call."""
        generator.generate_embedding("cached text", input_type="passage")
        first_count = generator.client.embeddings.create.call_count
        generator.generate_embedding("cached text", input_type="passage")
        assert generator.client.embeddings.create.call_count == first_count

    def test_different_texts_call_api_separately(self, generator):
        generator.generate_embedding("text one")
        generator.generate_embedding("text two")
        assert generator.client.embeddings.create.call_count == 2


# ── Batch embeddings ───────────────────────────────────────────────────────────

class TestBatchEmbeddings:
    def test_batch_uses_passage_input_type(self, generator):
        """Batch embedding (for document indexing) must always use 'passage'."""
        chunks = [
            {"text": "doc chunk", "source_file": "a.pdf",
             "page_number": 1, "chunk_index": 0, "token_count": 5,
             "char_count": 9, "word_count": 2, "chunk_id": "id1"},
        ]
        generator.generate_batch_embeddings(chunks)
        call_kwargs = generator.client.embeddings.create.call_args
        extra_body  = call_kwargs.kwargs.get("extra_body", {})
        assert extra_body.get("input_type") == "passage"

    def test_enriches_chunks_with_embedding(self, generator):
        chunks = [
            {"text": "chunk one", "source_file": "a.pdf",
             "page_number": 1, "chunk_index": 0, "token_count": 5,
             "char_count": 9, "word_count": 2, "chunk_id": "id1"},
        ]
        results = generator.generate_batch_embeddings(chunks)
        assert len(results) == 1
        assert "embedding" in results[0]
        assert "timestamp" in results[0]
        assert results[0]["source_file"] == "a.pdf"
        assert results[0]["page_number"] == 1

    def test_all_chunks_get_embeddings(self, generator):
        chunks = [
            {"text": f"chunk {i}", "source_file": "a.pdf",
             "page_number": i, "chunk_index": i, "token_count": 2,
             "char_count": 7, "word_count": 2, "chunk_id": f"id{i}"}
            for i in range(5)
        ]
        results = generator.generate_batch_embeddings(chunks)
        assert len(results) == 5
        assert all("embedding" in r for r in results)


# ── Cache ──── ──────────────────────────────────────────────────────────────────

class TestDiskCache:
    def test_cache_size_property(self, generator):
        generator.generate_embedding("new text abc")
        assert generator.cache_size >= 1

    def test_clear_cache(self, generator):
        generator.generate_embedding("something")
        generator.clear_cache()
        assert generator.cache_size == 0

    def test_cache_persists_to_disk(self, generator, tmp_path, monkeypatch):
        cache_file = tmp_path / "embedding_cache.json"
        monkeypatch.setattr("backend.embeddings.EMBEDDING_CACHE_FILE", cache_file)
        generator.generate_embedding("persist this")
        generator._save_disk_cache()
        assert cache_file.exists()
        with open(cache_file) as f:
            data = json.load(f)
        assert len(data) >= 1

class TestEmbeddingCacheAndRetryPolicy:
    def test_cache_key_changes_with_embedding_model(self, generator, monkeypatch):
        import backend.embeddings as embedding_module
        original = generator._hash_text("identical passage", "passage")
        monkeypatch.setattr(embedding_module, "EMBEDDING_MODEL", "different-model-id")
        changed = generator._hash_text("identical passage", "passage")
        assert original != changed

    def test_authentication_errors_are_not_retryable(self):
        error = RuntimeError("unauthorized")
        error.status_code = 401
        from backend.embeddings import EmbeddingGenerator
        assert EmbeddingGenerator._is_retryable(error) is False

    def test_rate_limit_error_is_retryable(self):
        error = RuntimeError("rate limited")
        error.status_code = 429
        from backend.embeddings import EmbeddingGenerator
        assert EmbeddingGenerator._is_retryable(error) is True
