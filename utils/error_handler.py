# utils/error_handler.py
"""
Centralised error handling, input validation, and system health check.
All logging goes through utils/logging_config — no basicConfig calls here.
"""

import os
import logging
from pathlib import Path

try:
    from config import MAX_FILE_SIZE_MB, MAX_QUERY_LENGTH, ALLOWED_EXTENSIONS
except ImportError:
    MAX_FILE_SIZE_MB   = 10
    MAX_QUERY_LENGTH   = 500
    ALLOWED_EXTENSIONS = {".pdf"}

logger = logging.getLogger("smartdocs.error_handler")


# ── Custom exceptions ─────────────────────────────────────────────────────────

class SmartDocsBaseError(Exception):
    def __init__(self, message: str, user_message: str = None):
        super().__init__(message)
        self.user_message = user_message or message

class PDFProcessingError(SmartDocsBaseError): pass
class EmbeddingError(SmartDocsBaseError):     pass
class DatabaseError(SmartDocsBaseError):      pass
class APIError(SmartDocsBaseError):           pass
class ValidationError(SmartDocsBaseError):    pass


# ── Input validation ──────────────────────────────────────────────────────────

def validate_uploaded_file(file) -> None:
    if file is None:
        raise ValidationError("No file provided.", "Please upload a PDF file.")
    name = getattr(file, "name", "")
    ext  = Path(name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValidationError(
            f"Invalid file type: {ext}",
            f"Only PDF files are accepted. Got: {ext or 'unknown'}",
        )
    size_mb = getattr(file, "size", 0) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise ValidationError(
            f"File too large: {size_mb:.1f} MB",
            f"Max file size is {MAX_FILE_SIZE_MB} MB. "
            f"'{name}' is {size_mb:.1f} MB.",
        )


def validate_query(query: str) -> str:
    if not query or not query.strip():
        raise ValidationError(
            "Empty query.", "Please enter a question before searching."
        )
    query = query.strip()
    if len(query) > MAX_QUERY_LENGTH:
        raise ValidationError(
            f"Query too long: {len(query)} chars",
            f"Question must be {MAX_QUERY_LENGTH} characters or fewer.",
        )
    for dangerous in ["<script", "javascript:", "\x00"]:
        if dangerous.lower() in query.lower():
            raise ValidationError(
                "Unsafe query content.",
                "Your question contains unsupported characters. Please rephrase.",
            )
    return query


# ── OpenAI error classifier ───────────────────────────────────────────────────

def classify_api_error(
    error: Exception,
    model_setting: str = "SMARTDOCS_CHAT_MODEL",
    key_setting: str = "NVIDIA_CHAT_API_KEY",
) -> str:
    """Classify NVIDIA NIM / OpenAI-compatible API errors into user-friendly messages."""
    msg = str(error).lower()
    status_code = getattr(error, "status_code", None)
    if status_code == 410 or "error code: 410" in msg or ("410" in msg and "gone" in msg):
        return (
            "HTTP 410 Gone: NVIDIA is no longer serving this model ID for this API request. "
            f"Change {model_setting} in your .env file to a currently available "
            "NVIDIA NIM model ID, then restart SmartDocs AI."
        )
    if "api key" in msg or "authentication" in msg or "unauthorized" in msg:
        return f"❌ Invalid or missing API key. Check {key_setting} in your .env file."
    if "rate limit" in msg:
        return "⚠️ Rate limit reached. Please wait a moment and try again."
    if "quota" in msg or "billing" in msg or "insufficient" in msg:
        return "💳 API quota exceeded. Check your NVIDIA NIM usage at build.nvidia.com."
    if "timeout" in msg or "connection" in msg or "network" in msg:
        return "🌐 Network error. Check your internet connection."
    if "model" in msg and "not found" in msg:
        return "🤖 The requested model is unavailable. Check your NVIDIA NIM account."
    return f"⚠️ API error: {str(error)[:120]}"


# ── System health check ───────────────────────────────────────────────────────

def check_system_health() -> dict:
    """Check ChromaDB connectivity, API key, and available disk space."""
    results = {}

    # 1. Database
    try:
        from backend.vector_db import VectorDatabase
        db = VectorDatabase()
        ok = db.verify_connection()
        results["database"] = {
            "ok":      ok,
            "message": "ChromaDB healthy" if ok else "ChromaDB not reachable",
        }
    except Exception as e:
        results["database"] = {"ok": False, "message": f"DB error: {str(e)[:80]}"}

    # 2. NVIDIA API keys
    try:
        from dotenv import load_dotenv
        load_dotenv()
        chat_key  = os.getenv("NVIDIA_CHAT_API_KEY", "")
        emb_key   = os.getenv("NVIDIA_EMBEDDING_API_KEY", "")
        key_ok    = (
            bool(chat_key) and chat_key != "nvapi-your-chat-key-here"
            and bool(emb_key) and emb_key != "nvapi-your-embedding-key-here"
        )
        results["api_key"] = {
            "ok":      key_ok,
            "message": "NVIDIA API keys loaded" if key_ok
                       else "NVIDIA_CHAT_API_KEY or NVIDIA_EMBEDDING_API_KEY missing",
        }
    except Exception as e:
        results["api_key"] = {"ok": False, "message": str(e)[:80]}

    # 3. Disk space (warn below 500 MB)
    try:
        import shutil
        free_mb = shutil.disk_usage(".").free / (1024 * 1024)
        disk_ok = free_mb > 500
        results["disk"] = {
            "ok":      disk_ok,
            "message": f"{free_mb:.0f} MB free"
            if disk_ok else f"⚠️ Low disk space: {free_mb:.0f} MB",
        }
    except Exception:
        results["disk"] = {"ok": True, "message": "Disk check skipped"}

    results["overall"] = all(v["ok"] for v in results.values())
    logger.info(f"Health check: {results}")
    return results

# Backwards-compatibility alias
classify_openai_error = classify_api_error


def validate_env_config() -> tuple[bool, str]:
    """
    Validate critical environment variables at startup.
    Returns (is_valid, error_message).
    """
    from dotenv import load_dotenv
    load_dotenv()

    chat_key = os.getenv("NVIDIA_CHAT_API_KEY", "")
    emb_key = os.getenv("NVIDIA_EMBEDDING_API_KEY", "")

    issues = []
    if not chat_key or chat_key == "nvapi-your-chat-key-here":
        issues.append("NVIDIA_CHAT_API_KEY")
    if not emb_key or emb_key == "nvapi-your-embedding-key-here":
        issues.append("NVIDIA_EMBEDDING_API_KEY")

    if issues:
        return False, (
            f"Missing required API keys: {', '.join(issues)}.\n"
            f"Copy .env.example to .env and add your keys from https://build.nvidia.com"
        )

    return True, ""


def check_nvidia_api_health(chat_key: str = None, emb_key: str = None) -> tuple[bool, str]:
    """Test configured NVIDIA chat and embedding models with real tiny requests."""
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv()
    chat_key = chat_key or os.getenv("NVIDIA_CHAT_API_KEY", "")
    emb_key = emb_key or os.getenv("NVIDIA_EMBEDDING_API_KEY", "")
    if not chat_key:
        return False, "NVIDIA_CHAT_API_KEY is missing."
    if not emb_key:
        return False, "NVIDIA_EMBEDDING_API_KEY is missing."

    try:
        from config import (
            NVIDIA_BASE_URL, PRIMARY_MODEL, EMBEDDING_MODEL, EMBEDDING_DIMENSION,
        )
    except Exception as exc:
        return False, f"Could not load NVIDIA model configuration: {exc}"

    # Nemotron 3.5 defaults to reasoning. For a health probe, explicitly disable
    # thinking and reserve enough output tokens for a visible response.
    try:
        chat_client = OpenAI(api_key=chat_key, base_url=NVIDIA_BASE_URL)
        response = chat_client.chat.completions.create(
            model=PRIMARY_MODEL,
            messages=[{"role": "user", "content": "Reply with exactly: OK"}],
            max_tokens=128,
            temperature=0.0,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        choices = getattr(response, "choices", None) or []
        content = choices[0].message.content if choices else None
        if isinstance(content, list):
            content = "".join(
                item.get("text", "") if isinstance(item, dict) else str(item)
                for item in content
            )
        if not isinstance(content, str) or not content.strip():
            finish_reason = getattr(choices[0], "finish_reason", None) if choices else None
            return False, (
                f"Chat model '{PRIMARY_MODEL}' returned no visible text "
                f"(finish_reason={finish_reason!r}). Check the hosted model endpoint."
            )
    except Exception as exc:
        return False, (
            f"Chat model '{PRIMARY_MODEL}' unavailable: "
            f"{classify_api_error(exc, 'SMARTDOCS_CHAT_MODEL')}"
        )

    # Embeddings from different models are different vector spaces even if their
    # output lengths match. The configured dimension is explicitly requested.
    try:
        embedding_client = OpenAI(api_key=emb_key, base_url=NVIDIA_BASE_URL)
        embedding_response = embedding_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input="SmartDocs AI embedding health check",
            extra_body={
                "input_type": "passage",
                "truncate": "END",
                "dimensions": EMBEDDING_DIMENSION,
                "embedding_type": "float",
            },
        )
        vectors = getattr(embedding_response, "data", None) or []
        actual_dimension = len(vectors[0].embedding) if vectors else 0
        if actual_dimension != EMBEDDING_DIMENSION:
            return False, (
                f"Embedding model '{EMBEDDING_MODEL}' returned {actual_dimension} dimensions; "
                f"expected {EMBEDDING_DIMENSION}. Check SMARTDOCS_EMBEDDING_DIMENSION."
            )
    except Exception as exc:
        return False, (
            f"Embedding model '{EMBEDDING_MODEL}' unavailable: "
            f"{classify_api_error(exc, 'SMARTDOCS_EMBEDDING_MODEL', 'NVIDIA_EMBEDDING_API_KEY')}"
        )

    return True, (
        f"NVIDIA chat ({PRIMARY_MODEL}) and embedding ({EMBEDDING_MODEL}, "
        f"{EMBEDDING_DIMENSION} dimensions) APIs are responding."
    )
