# 📚 SmartDocs AI — Intelligent Document Q&A Platform

> Upload PDFs, ask questions in plain English, and get instant cited answers powered by NVIDIA Nemotron and ChromaDB.

---

## Architecture

```mermaid
flowchart TD
    A[PDF Upload] --> B[pdf_processor.py<br/>PyMuPDF + pdfplumber fallback]
    B --> C[text_cleaner.py<br/>Whitespace, header/footer removal, Unicode normalization]
    C --> D[text_chunker.py<br/>Token/sentence chunking with overlap]
    D --> E[embeddings.py<br/>NVIDIA Nemotron 3.5 Embed 1B<br/>2048-dim + persistent cache]
    E --> F[vector_db.py<br/>ChromaDB workspace-isolated collections<br/>Cosine distance, 2048-dim validation]
    F --> G[search_engine.py<br/>Multi-doc source-aware retrieval<br/>Rerank + 3-tier LLM fallback]
    G --> H[qa_engine.py<br/>Nemotron 3.5 Lightning/Super VL<br/>Citation repair + claim verification]
    H --> I[app.py<br/>Streamlit UI: dark mode, chat, citations,<br/>diagnostics, session export]
```

---

## Features

| Feature | Details |
|---|---|
| **Multi-PDF upload** | Up to 10 MB per file, sequential batch processing |
| **Dual extraction** | PyMuPDF primary → pdfplumber fallback |
| **Smart chunking** | Token-based or sentence-based, configurable size/overlap |
| **Persistent cache** | Model-scoped, dimension-aware embedding cache on disk |
| **Deduplication** | Content-fingerprint replacement; re-uploading same file skips re-ingestion |
| **2048-dimensional embeddings** | NVIDIA Nemotron 3.5 Embed 1B with explicit dimension validation |
| **Multi-workspace isolation** | Each workspace = isolated ChromaDB collection |
| **Multi-document retrieval** | Source-aware search with explicit document coverage |
| **Streaming answers** | Token-by-token streaming via NVIDIA NIM |
| **Inline citations** | Every fact cited `[Source: file.pdf, Page: N]` |
| **Citation validation & repair** | Model-assisted repair + exact-page verification |
| **Claim-level evidence verification** | Atomic claim decomposition against retrieved passages |
| **Retrieval diagnostics** | Per-query relevance scores, source distribution, context trace |
| **Three-tier fallback** | Primary → Secondary → Raw chunk fallback |
| **Session management** | Workspace-aware sessions with auto-save and export |
| **Dark mode** | Full dark/light theme toggle |
| **Health check** | Verifies DB, API keys, and disk space |

---

## Technology Stack

| Layer | Technology |
|---|---|
| **Frontend** | Streamlit 1.35 |
| **LLM (Primary)** | NVIDIA Nemotron 3.5 Lightning 30B A3B |
| **LLM (Fallback)** | NVIDIA Nemotron 3.5 Super VL 120B A12B |
| **Embeddings** | NVIDIA Nemotron 3.5 Embed 1B (2048 dimensions) |
| **Vector DB** | ChromaDB 0.5.x (local persistent, cosine distance) |
| **Orchestration** | LangChain 0.2 (LCEL, ChatOpenAI-compatible) |
| **PDF Processing** | PyMuPDF 1.24 + pdfplumber 0.11 |
| **Tokenisation** | tiktoken (cl100k_base) + NLTK 3.8 |
| **Configuration** | python-dotenv 1.0 |
| **Testing** | pytest 8.2 + pytest-mock |

---

## Project Structure (GitHub)

```
SmartDocs-AI/
├── backend/
│   ├── __init__.py
│   ├── batch_processor.py
│   ├── embeddings.py
│   ├── ingestion_pipeline.py
│   ├── openai_helper.py
│   ├── pdf_processor.py
│   ├── qa_engine.py
│   ├── search_engine.py
│   ├── session_manager.py
│   ├── text_chunker.py
│   ├── text_cleaner.py
│   └── vector_db.py
├── config/
│   ├── __init__.py
│   └── config.py
├── frontend/
│   └── app.py
├── tests/
│   ├── conftest.py
│   ├── test_api_error_handling.py
│   ├── test_chunk_ids.py
│   ├── test_embeddings.py
│   ├── test_extraction.py
│   ├── test_ingestion_pipeline.py
│   ├── test_model_config.py
│   ├── test_multi_document_retrieval.py
│   ├── test_nvidia.py
│   ├── test_openai.py
│   ├── test_pdf_processor.py
│   ├── test_pdf_to_embeddings.py
│   ├── test_qa_engine.py
│   ├── test_retrieval_diagnostics.py
│   ├── test_search_engine.py
│   ├── test_session_manager.py
│   ├── test_text_chunker.py
│   ├── test_text_cleaner.py
│   ├── test_unique_chunk_ids.py
│   ├── test_vector_db.py
│   └── test_workspace_case_collision.py
├── utils/
│   ├── __init__.py
│   ├── error_handler.py
│   └── logging_config.py
├── data/
│   └── .gitkeep
├── logs/
│   └── .gitkeep
├── uploads/
│   └── .gitkeep
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

**Note:** Local-only files (`data/chroma_db/`, `uploads/*.pdf`, `logs/app.log`, `ingestion.log`, `AGENTS.md`, `opencode.json`, `SKILLS-INDEX.md`) are excluded via `.gitignore`.

---

## Quick Start

### 1. Clone and install

```powershell
git clone https://github.com/Vanshdhule/SmartDocs-AI.git
cd SmartDocs-AI

python -m venv venv
venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Configure NVIDIA API keys

```powershell
cp .env.example .env
# Edit .env and add your NVIDIA API keys from https://build.nvidia.com
```

Required keys in `.env`:

```env
NVIDIA_CHAT_API_KEY=nvapi-your-chat-key
NVIDIA_EMBEDDING_API_KEY=nvapi-your-embedding-key

# Optional model overrides (defaults shown)
SMARTDOCS_CHAT_MODEL=nvidia/nemotron-3.5-lightning-30b-a3b
SMARTDOCS_FALLBACK_MODEL=nvidia/nemotron-3.5-super-vl-120b-a12b
SMARTDOCS_EMBEDDING_MODEL=nvidia/nemotron-3.5-embed-1b
SMARTDOCS_EMBEDDING_DIMENSION=2048
```

### 3. Run

```powershell
streamlit run frontend/app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Configuration

All tunable constants are in `config/config.py` (re-exported via `config` package):

```python
# NVIDIA NIM
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"

# Models
PRIMARY_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
SECONDARY_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b"
EMBEDDING_DIMENSION = 2048

# Vector DB
CHROMA_PERSIST_DIR = "data/chroma_db"

# Embedding cache
EMBEDDING_CACHE_FILE = "data/embedding_cache.json"
MAX_CACHE_ENTRIES = 10_000

# Chunking
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 100
DEFAULT_CHUNK_STRATEGY = "tokens"

# Search
DEFAULT_TOP_K = 12
DEFAULT_SIMILARITY_THRESHOLD = 0.15

# Session
SESSIONS_DIR = "data/sessions"
SESSION_TIMEOUT_HOURS = 24

# QA Engine
QA_MAX_CONTEXT_TOKENS = 32_000
QA_TEMPERATURE = 0.2
```

---

## Running Tests

### Offline unit tests (mocked, no API calls)

```powershell
python -m pytest tests/ -q -k "not nvidia"
```

### Live NVIDIA API smoke test (requires valid credentials)

```powershell
python tests/test_nvidia.py
```

**Note:** The live test makes real API calls to NVIDIA NIM and consumes credits. Run only with valid credentials configured in `.env`.

---

## License

No license has been specified for this project yet. Until a license is added, the project is not offered under an open-source license.

---

## Acknowledgments

- NVIDIA Nemotron models via NVIDIA NIM
- ChromaDB for vector storage
- LangChain for orchestration
- Streamlit for the frontend
- PyMuPDF and pdfplumber for PDF processing