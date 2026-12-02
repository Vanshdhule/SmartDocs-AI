"""Offline regression tests for SmartDocs AI multi-document retrieval coverage."""

from backend.search_engine import SearchEngine
from backend.qa_engine import QAEngine


SOURCES = [
    "1-Harry-Potter-and-the-Sorcerers-Stone.pdf",
    "2-Harry-Potter-the-Chamber-of-Secrets.pdf",
]


def test_explicitly_named_pdf_sources_are_detected():
    question = (
        "How does Harry Potter's courage develop in Harry Potter and the "
        "Sorcerer's Stone and Harry Potter and the Chamber of Secrets?"
    )
    assert SearchEngine._match_explicit_sources(question, SOURCES) == SOURCES


def test_one_named_pdf_does_not_force_other_documents_into_retrieval():
    engine = SearchEngine.__new__(SearchEngine)

    class Workspace:
        def get_workspace_docs(self):
            return SOURCES

    engine.vector_db = Workspace()
    question = "What does Harry learn in Harry Potter and the Sorcerer's Stone?"
    assert engine._resolve_required_sources(question, None) == []


def test_compare_question_uses_both_docs_when_workspace_has_two():
    engine = SearchEngine.__new__(SearchEngine)

    class Workspace:
        def get_workspace_docs(self):
            return SOURCES

    engine.vector_db = Workspace()
    question = "Compare Harry's courage in both books."
    assert engine._resolve_required_sources(question, None) == SOURCES


def test_source_balanced_selection_keeps_evidence_from_each_requested_pdf():
    ranked = []
    for i in range(8):
        ranked.append({
            "id": f"a-{i}",
            "text": f"passage A {i}",
            "metadata": {
                "source_file": SOURCES[0],
                "page_number": i + 1,
                "chunk_index": i,
            },
            "relevance_score": 0.99 - i * 0.01,
        })
    for i in range(8):
        ranked.append({
            "id": f"b-{i}",
            "text": f"passage B {i}",
            "metadata": {
                "source_file": SOURCES[1],
                "page_number": i + 1,
                "chunk_index": i,
            },
            "relevance_score": 0.75 - i * 0.01,
        })

    selected = SearchEngine._select_source_balanced(ranked, 6, SOURCES)
    counts = {
        source: sum(
            item["metadata"]["source_file"] == source for item in selected
        )
        for source in SOURCES
    }
    assert len(selected) == 6
    assert counts == {SOURCES[0]: 3, SOURCES[1]: 3}


def test_source_coverage_fails_when_a_requested_document_is_not_cited():
    qa = QAEngine.__new__(QAEngine)
    chunks = [
        {"source": SOURCES[0], "page": 127, "text": "Harry distracts the troll."},
        {"source": SOURCES[1], "page": 199, "text": "Harry refuses to leave Hogwarts."},
    ]

    passed, missing = qa.validate_source_coverage(
        valid_citations=[{"file": SOURCES[0], "page": 127}],
        retrieved_chunks=chunks,
        required_sources=SOURCES,
    )
    assert passed is False
    assert missing == [SOURCES[1]]


def test_source_coverage_passes_when_both_requested_documents_are_cited():
    qa = QAEngine.__new__(QAEngine)
    chunks = [
        {"source": SOURCES[0], "page": 127, "text": "Harry distracts the troll."},
        {"source": SOURCES[1], "page": 199, "text": "Harry refuses to leave Hogwarts."},
    ]

    passed, missing = qa.validate_source_coverage(
        valid_citations=[
            {"file": SOURCES[0], "page": 127},
            {"file": SOURCES[1], "page": 199},
        ],
        retrieved_chunks=chunks,
        required_sources=SOURCES,
    )
    assert passed is True
    assert missing == []
