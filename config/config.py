
"""SmartDocs AI — Centralised Configuration.

All tunable constants live here.
Never hard-code configuration values in individual modules.
"""

import os
from pathlib import Path

# ---------------------------------------------------------
# PROJECT ROOT
# ---------------------------------------------------------

# This file is located at:
# D:\SmartDocs AI\config\config.py
#
# parent     = D:\SmartDocs AI\config
# parent.parent = D:\SmartDocs AI

ROOT_DIR = Path(__file__).resolve().parent.parent

# Load the .env file from the actual project root.
# Existing process-level environment variables retain precedence.
from dotenv import load_dotenv

load_dotenv(dotenv_path=ROOT_DIR / ".env")


# ---------------------------------------------------------
# NVIDIA NIM
# ---------------------------------------------------------

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"

NVIDIA_CHAT_API_KEY = os.getenv("NVIDIA_CHAT_API_KEY")
NVIDIA_EMBEDDING_API_KEY = os.getenv("NVIDIA_EMBEDDING_API_KEY")


# ---------------------------------------------------------
# NVIDIA HOSTED CHAT MODELS
# ---------------------------------------------------------

PRIMARY_MODEL = os.getenv(
    "SMARTDOCS_CHAT_MODEL",
    "nvidia/nemotron-3.5-lightning-30b-a3b",
).strip()

SECONDARY_MODEL = os.getenv(
    "SMARTDOCS_FALLBACK_MODEL",
    "nvidia/nemotron-3.5-super-vl-120b-a12b",
).strip()

if not PRIMARY_MODEL:
    PRIMARY_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"

if not SECONDARY_MODEL:
    SECONDARY_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"

AVAILABLE_MODELS = {
    "⚡ Nemotron 3.5 Lightning 30B A3B (Fast)": PRIMARY_MODEL,
    "🧠 Nemotron 3.5 Super VL 120B A12B (Higher Capacity)": SECONDARY_MODEL,
}

CHAT_MODEL = PRIMARY_MODEL


# ---------------------------------------------------------
# NVIDIA EMBEDDINGS
# ---------------------------------------------------------

EMBEDDING_MODEL = os.getenv(
    "SMARTDOCS_EMBEDDING_MODEL",
    "nvidia/nemotron-3.5-embed-1b",
).strip() or "nvidia/nemotron-3.5-embed-1b"

EMBEDDING_DIMENSION = int(
    os.getenv("SMARTDOCS_EMBEDDING_DIMENSION", "2048")
)

if not 128 <= EMBEDDING_DIMENSION <= 2048:
    raise ValueError(
        "SMARTDOCS_EMBEDDING_DIMENSION must be between 128 and 2048."
    )


# ---------------------------------------------------------
# RETRY / RATE LIMITING
# ---------------------------------------------------------

MAX_RETRIES = 3

MAX_REQUESTS_PER_MINUTE = int(
    os.getenv("MAX_REQUESTS_PER_MINUTE", "60")
)

EMBEDDING_BATCH_SIZE = max(
    1,
    int(os.getenv("EMBEDDING_BATCH_SIZE", "32")),
)


# ---------------------------------------------------------
# WORKSPACE / COLLECTION MANAGEMENT
# ---------------------------------------------------------

WORKSPACE_COLLECTION_PREFIX = "smartdocs_"

DEFAULT_WORKSPACE_NAME = "Default"


# ---------------------------------------------------------
# VECTOR DATABASE
# ---------------------------------------------------------

DATA_DIR = ROOT_DIR / "data"

CHROMA_PERSIST_DIR = str(
    DATA_DIR / "chroma_db"
)


# ---------------------------------------------------------
# EMBEDDING CACHE
# ---------------------------------------------------------

EMBEDDING_CACHE_FILE = DATA_DIR / "embedding_cache.json"

MAX_CACHE_ENTRIES = 10_000


# ---------------------------------------------------------
# CHUNKING DEFAULTS
# ---------------------------------------------------------

DEFAULT_CHUNK_SIZE = 500

DEFAULT_CHUNK_OVERLAP = 100

DEFAULT_CHUNK_STRATEGY = "tokens"


# ---------------------------------------------------------
# SEARCH / RETRIEVAL
# ---------------------------------------------------------

DEFAULT_TOP_K = 12

DEFAULT_SIMILARITY_THRESHOLD = 0.15


# ---------------------------------------------------------
# FILE VALIDATION
# ---------------------------------------------------------

MAX_FILE_SIZE_MB = max(
    1,
    int(os.getenv("SMARTDOCS_MAX_FILE_SIZE_MB", "10"))
)

ALLOWED_EXTENSIONS = {".pdf"}

MAX_QUERY_LENGTH = 500


# ---------------------------------------------------------
# SESSION MANAGEMENT
# ---------------------------------------------------------

SESSIONS_DIR = DATA_DIR / "sessions"

SESSION_TIMEOUT_HOURS = 24

AUTO_SAVE_EVERY = 5


# ---------------------------------------------------------
# LOGGING
# ---------------------------------------------------------

LOG_DIR = ROOT_DIR / "logs"

LOG_FILE = LOG_DIR / "app.log"


# ---------------------------------------------------------
# UPLOADS
# ---------------------------------------------------------

UPLOADS_DIR = ROOT_DIR / "uploads"


# ---------------------------------------------------------
# QA ENGINE
# ---------------------------------------------------------

QA_MAX_CONTEXT_TOKENS = 32_000

QA_TEMPERATURE = float(
    os.getenv("SMARTDOCS_QA_TEMPERATURE", "0.2")
)

QA_TOP_P = float(
    os.getenv("SMARTDOCS_QA_TOP_P", "0.95")
)

CONVERSATION_HISTORY_TURNS = 3


# ---------------------------------------------------------
# SUMMARISATION
# ---------------------------------------------------------

SUMMARY_CHUNKS = 5
