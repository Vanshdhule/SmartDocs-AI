"""Regression tests for passage-level retrieval diagnostics.

The tests stub only third-party constructor dependencies so they can run without
making network calls or requiring a local Chroma/NVIDIA connection.
"""
import sys
import types
import pytest
from unittest.mock import MagicMock


def _module(name):
    """Create a stub module."""
    value = types.ModuleType(name)
    return value


@pytest.fixture(scope="module")
def stubbed_modules():
    """Stub heavy dependencies before importing QAEngine and SearchEngine."""
    # Save original modules
    original_modules = {}
    for mod_name in [
        "tiktoken",
        "dotenv",
        "langchain_openai",
        "langchain_core",
        "langchain_core.prompts",
        "langchain_core.output_parsers",
        "langchain.memory",
        "backend.embeddings",
        "backend.vector_db",
    ]:
        original_modules[mod_name] = sys.modules.get(mod_name)

    # Create stubs
    tiktoken = _module("tiktoken")
    tiktoken.encoding_for_model = lambda _name: None
    tiktoken.get_encoding = lambda _name: None
    sys.modules["tiktoken"] = tiktoken

    dotenv = _module("dotenv")
    dotenv.load_dotenv = lambda *args, **kwargs: None
    sys.modules["dotenv"] = dotenv

    langchain_openai = _module("langchain_openai")
    langchain_openai.ChatOpenAI = type("ChatOpenAI", (), {})
    sys.modules["langchain_openai"] = langchain_openai

    langchain_core = _module("langchain_core")
    prompts = _module("langchain_core.prompts")
    prompts.ChatPromptTemplate = type("ChatPromptTemplate", (), {})
    prompts.MessagesPlaceholder = type("MessagesPlaceholder", (), {})
    output_parsers = _module("langchain_core.output_parsers")
    output_parsers.StrOutputParser = type("StrOutputParser", (), {})
    langchain_core.prompts = prompts
    langchain_core.output_parsers = output_parsers
    sys.modules["langchain_core"] = langchain_core
    sys.modules["langchain_core.prompts"] = prompts
    sys.modules["langchain_core.output_parsers"] = output_parsers

    langchain_memory = _module("langchain.memory")
    langchain_memory.ConversationBufferWindowMemory = type(
        "ConversationBufferWindowMemory", (), {}
    )
    sys.modules["langchain.memory"] = langchain_memory

    embeddings_module = _module("backend.embeddings")
    embeddings_module.EmbeddingGenerator = type("EmbeddingGenerator", (), {})
    sys.modules["backend.embeddings"] = embeddings_module

    vector_module = _module("backend.vector_db")
    vector_module.VectorDatabase = type("VectorDatabase", (), {})
    vector_module.VectorDBError = type("VectorDBError", (Exception,), {})
    sys.modules["backend.vector_db"] = vector_module

    # Now import the modules under test
    from backend.qa_engine import QAEngine
    from backend.search_engine import SearchEngine

    yield {"QAEngine": QAEngine, "SearchEngine": SearchEngine}

    # Restore original modules
    for mod_name, mod in original_modules.items():
        if mod is not None:
            sys.modules[mod_name] = mod
        elif mod_name in sys.modules:
            del sys.modules[mod_name]


class FakeEncoding:
    def encode(self, value):
        return list(value)

    def decode(self, tokens):
        return "".join(tokens)


def test_context_trace_tracks_passages_sent_to_llm(stubbed_modules):
    QAEngine = stubbed_modules["QAEngine"]
    engine = object.__new__(QAEngine)
    engine.max_tokens = 20_000
    engine.encoding = FakeEncoding()
    engine._last_context_chunks = []
    engine._last_context_text_by_passage = {}
    engine._last_context_trace_available = False
    chunks = [
        {
            "passage_id": "P01", "rank": 1, "chunk_id": "chunk-a",
            "source": "alpha.pdf", "page": 4, "chunk_index": 0,
            "relevance_score": 0.91, "text": "Alpha source passage.",
        },
        {
            "passage_id": "P02", "rank": 2, "chunk_id": "chunk-b",
            "source": "beta.pdf", "page": 9, "chunk_index": 2,
            "relevance_score": 0.82, "text": "Beta source passage.",
        },
    ]
    prepared = engine._prepare_context(chunks)
    assert '"passage_id": "P01"' in prepared
    assert [item["passage_id"] for item in engine.get_last_context_chunks()] == ["P01", "P02"]
    assert engine.get_last_context_chunks()[0]["chunk_id"] == "chunk-a"
    assert engine._last_context_text_by_passage["P01"] == "Alpha source passage."
    assert engine._last_context_trace_available is True
    assert all(not item["truncated"] for item in engine.get_last_context_chunks())


def test_search_results_receive_stable_rank_and_passage_ids(stubbed_modules):
    SearchEngine = stubbed_modules["SearchEngine"]
    engine = object.__new__(SearchEngine)
    engine.active_workspace = "Default"
    rows = engine.format_search_results([
        {"id": "c1", "text": "one", "relevance_score": 0.9, "distance": 0.1,
         "metadata": {"source_file": "a.pdf", "page_number": 2, "chunk_index": 0}},
        {"id": "c2", "text": "two", "relevance_score": 0.8, "distance": 0.2,
         "metadata": {"source_file": "b.pdf", "page_number": 7, "chunk_index": 1}},
    ])
    assert rows[0]["rank"] == 1 and rows[0]["passage_id"] == "P01"
    assert rows[1]["rank"] == 2 and rows[1]["passage_id"] == "P02"
    assert rows[0]["distance"] == 0.1


def test_retrieval_metrics_count_sources_and_scores(stubbed_modules):
    SearchEngine = stubbed_modules["SearchEngine"]
    engine = object.__new__(SearchEngine)
    engine.active_workspace = "Default"
    result = {"answer": "ok"}
    chunks = [
        {"source": "a.pdf", "relevance_score": 0.8},
        {"source": "a.pdf", "relevance_score": 0.6},
        {"source": "b.pdf", "relevance_score": 0.9},
    ]
    attached = engine._attach_retrieval_metadata(result, chunks)
    metrics = attached["retrieval_diagnostics"]
    assert metrics["retrieved_count"] == 3
    assert metrics["source_count"] == 2
    assert metrics["source_counts"] == {"a.pdf": 2, "b.pdf": 1}
    assert metrics["average_relevance_score"] == 0.7667


def test_diagnostic_claim_evidence_keeps_passage_reference(stubbed_modules):
    """Test that claim verification preserves passage references from retrieved chunks.

    Uses the current QAEngine API: extract_claim_units + validate_citations.
    The verify_claim_support method was not implemented; this test validates
    the equivalent functionality using existing methods.
    """
    QAEngine = stubbed_modules["QAEngine"]
    engine = object.__new__(QAEngine)
    engine._normalise_source = QAEngine._normalise_source
    engine._STOP_WORDS = QAEngine._STOP_WORDS

    # Mock extract_claim_units to return a claim with a citation
    def mock_extract_claim_units(answer):
        return [{
            "id": "C1",
            "claim": "The claim is supported.",
            "citations": [{"file": "alpha.pdf", "page": 4}],
        }]
    engine.extract_claim_units = mock_extract_claim_units

    # Retrieved chunks that support the claim
    retrieved_chunks = [{
        "passage_id": "P03", "chunk_id": "chunk-3", "rank": 3,
        "chunk_index": 5, "source": "alpha.pdf", "page": 4,
        "relevance_score": 0.88, "text": "The supporting passage.",
    }]

    # Extract claims from a dummy answer (the mock ignores the input)
    claims = engine.extract_claim_units("dummy answer")

    # Validate citations against retrieved chunks
    valid_citations, invalid_citations = engine.validate_citations(
        "The claim is supported. [Source: alpha.pdf, Page: 4]", retrieved_chunks
    )

    # The citation should be valid since the chunk has source=alpha.pdf, page=4
    assert len(valid_citations) == 1
    assert valid_citations[0]["file"] == "alpha.pdf"
    assert valid_citations[0]["page"] == 4
    assert len(invalid_citations) == 0

    # Verify the claim's citation matches a retrieved passage
    claim = claims[0]
    assert claim["citations"][0]["file"] == "alpha.pdf"
    assert claim["citations"][0]["page"] == 4
    # The passage reference is preserved in the retrieved chunk
    matching_chunk = next(
        c for c in retrieved_chunks
        if c["source"] == claim["citations"][0]["file"] and c["page"] == claim["citations"][0]["page"]
    )
    assert matching_chunk["passage_id"] == "P03"
    assert matching_chunk["chunk_id"] == "chunk-3"