"""Search scoring/filter unit tests; no API calls or database required."""
import pytest
from unittest.mock import MagicMock

# SearchEngine imports its concrete adapters at module import time. Skip these
# tests cleanly when project runtime dependencies are not installed.
for dependency in ("chromadb", "tiktoken", "langchain_openai", "langchain_core"):
    pytest.importorskip(dependency)

from backend.search_engine import SearchEngine


def make_engine(distance_space):
    engine = SearchEngine.__new__(SearchEngine)
    engine.vector_db = type("VectorStoreStub", (), {"distance_space": distance_space})()
    # Mock embedding_generator for methods that need it
    engine.embedding_generator = MagicMock()
    engine.embedding_generator.generate_embedding.return_value = [0.1] * 2048
    return engine


def test_cosine_distance_maps_to_similarity():
    engine = make_engine("cosine")
    results = engine.calculate_relevance_score([
        {"distance": 0.1}, {"distance": 0.6}, {"distance": 1.5},
    ])
    assert [row["relevance_score"] for row in results] == [0.9, 0.4, -0.5]


def test_legacy_l2_distance_uses_monotonic_score():
    engine = make_engine("l2")
    results = engine.calculate_relevance_score([
        {"distance": 0.0}, {"distance": 1.0}, {"distance": 3.0},
    ])
    scores = [row["relevance_score"] for row in results]
    assert scores == [1.0, 0.5, 0.25]
    assert scores[0] > scores[1] > scores[2]


def test_threshold_filter_uses_precomputed_metric_score():
    results = [
        {"relevance_score": 0.9},
        {"relevance_score": 0.3},
        {"relevance_score": 0.1},
    ]
    assert SearchEngine.filter_by_threshold(results, 0.25) == results[:2]


def test_reranking_is_descending_by_similarity():
    results = [{"relevance_score": 0.2}, {"relevance_score": 0.8}]
    assert SearchEngine.rerank_results(results) == list(reversed(results))


class _FakeQA:
    def __init__(self, stream_by_model=None, generate_error="model unavailable"):
        self.model = "secondary"
        self.switches = []
        self.stream_by_model = stream_by_model or {}
        self.generate_error = generate_error
        self.generate_calls = 0
        self.finalize_calls = 0

    def switch_model(self, model):
        self.switches.append(model)
        self.model = model

    def generate_answer(self, question, chunks, required_sources=None, missing_sources=None):
        self.generate_calls += 1
        raise RuntimeError(f"{self.model}: {self.generate_error}")

    def stream_answer(self, question, chunks, required_sources=None, missing_sources=None):
        yield from self.stream_by_model[self.model]()

    def finalize_answer(self, question, answer, retrieved_chunks, required_sources=None, missing_sources=None, context_chunks=None):
        self.finalize_calls += 1
        return {
            "answer": answer,
            "citations": [],
            "quality_check_passed": False,
            "citation_validation_passed": False,
            "model_used": self.model,
        }

    def get_last_context_chunks(self):
        return []


def make_fallback_engine(qa):
    engine = SearchEngine.__new__(SearchEngine)
    engine.preferred_model = "primary"
    engine.active_model = "secondary"
    engine.active_workspace = "Default"
    engine.qa_engine = qa
    # Mock _search_with_source_coverage to return chunks directly
    # This avoids needing to mock embedding_generator and vector_db internals
    engine._search_with_source_coverage = lambda **_kwargs: (
        [{"source": "source.pdf", "page": 1, "text": "retrieved source text", "chunk_id": "c1"}],
        [],  # required_sources
        []   # missing_sources
    )
    engine._secondary_model = lambda: "secondary"
    return engine


def test_ask_both_model_failures_return_raw_fallback_without_exception_scope_error():
    qa = _FakeQA(generate_error="request failed")
    engine = make_fallback_engine(qa)

    result = engine.ask("question")

    assert result["fallback_tier"] == 3
    assert "primary: request failed" in result["answer"]
    assert "secondary: request failed" in result["answer"]
    assert engine.active_model == "primary"


def test_stream_retries_preferred_model_and_uses_only_one_finalization():
    def successful_stream():
        yield "grounded "
        yield "answer"

    qa = _FakeQA(stream_by_model={"primary": successful_stream, "secondary": successful_stream})
    engine = make_fallback_engine(qa)
    engine._attach_retrieval_metadata = SearchEngine._attach_retrieval_metadata.__get__(engine)

    events = list(engine.stream_ask("question"))

    assert events[-1]["done"] is True
    assert events[-1]["fallback_tier"] == 1
    assert events[-1]["answer"] == "grounded answer"
    assert qa.switches[0] == "primary"
    assert qa.finalize_calls == 1


def test_stream_resets_partial_primary_output_before_secondary_fallback():
    def broken_primary_stream():
        yield "partial text"
        raise RuntimeError("primary stream broke")

    def successful_secondary_stream():
        yield "secondary answer"

    qa = _FakeQA(stream_by_model={
        "primary": broken_primary_stream,
        "secondary": successful_secondary_stream,
    })
    engine = make_fallback_engine(qa)
    engine._attach_retrieval_metadata = SearchEngine._attach_retrieval_metadata.__get__(engine)

    events = list(engine.stream_ask("question"))

    assert any(event.get("reset") for event in events)
    assert events[-1]["done"] is True
    assert events[-1]["fallback_tier"] == 2
    assert events[-1]["answer"] == "secondary answer"
    assert qa.finalize_calls == 1
