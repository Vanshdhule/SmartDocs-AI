# backend/embeddings.py
"""NVIDIA Nemotron embedding client with model-scoped cache and controlled API usage."""

import hashlib
import json
import logging
import os
import tempfile
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List

from dotenv import load_dotenv
from openai import OpenAI

try:
    from config import (
        NVIDIA_BASE_URL, NVIDIA_EMBEDDING_API_KEY,
        EMBEDDING_MODEL, EMBEDDING_DIMENSION,
        MAX_RETRIES, MAX_REQUESTS_PER_MINUTE,
        EMBEDDING_CACHE_FILE, MAX_CACHE_ENTRIES,
        EMBEDDING_BATCH_SIZE,
    )
except ImportError:
    NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
    NVIDIA_EMBEDDING_API_KEY = None
    EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b"
    EMBEDDING_DIMENSION = 2048
    MAX_RETRIES = 3
    MAX_REQUESTS_PER_MINUTE = 60
    EMBEDDING_CACHE_FILE = Path("data/embedding_cache.json")
    MAX_CACHE_ENTRIES = 10_000
    EMBEDDING_BATCH_SIZE = 32

logger = logging.getLogger("smartdocs.embeddings")

# Shared by all EmbeddingGenerator instances in this Python process.
_CACHE_LOCK = threading.RLock()
_RATE_LOCK = threading.Lock()
_REQUEST_TIMESTAMPS: Deque[float] = deque()
_CACHE_EPOCH = 0


class _ModuleState:
    """Container for module-level state accessed by external code (e.g., migration scripts)."""
    CACHE_LOCK = _CACHE_LOCK
    RATE_LOCK = _RATE_LOCK
    REQUEST_TIMESTAMPS = _REQUEST_TIMESTAMPS
    CACHE_EPOCH = _CACHE_EPOCH


class EmbeddingGenerator:
    # Expose module-level locks as class attributes for external access (e.g., migration scripts).
    _CACHE_LOCK = _ModuleState.CACHE_LOCK
    _RATE_LOCK = _ModuleState.RATE_LOCK
    _REQUEST_TIMESTAMPS = _ModuleState.REQUEST_TIMESTAMPS
    _CACHE_EPOCH = _ModuleState.CACHE_EPOCH

    def __init__(self, client=None):
        load_dotenv()
        api_key = NVIDIA_EMBEDDING_API_KEY or os.getenv("NVIDIA_EMBEDDING_API_KEY")
        if client is None:
            if not api_key:
                raise ValueError("NVIDIA_EMBEDDING_API_KEY not found. Set it in .env.")
            client = OpenAI(api_key=api_key, base_url=NVIDIA_BASE_URL)
        self.client = client
        self._mem_cache: Dict[str, List[float]] = {}
        self._cache_epoch = _CACHE_EPOCH
        self._load_disk_cache()

    # ── Cache ────────────────────────────────────────────────────────────────

    def _ensure_cache_epoch(self) -> None:
        if self._cache_epoch != _CACHE_EPOCH:
            with _CACHE_LOCK:
                self._mem_cache = {}
                self._cache_epoch = _CACHE_EPOCH

    def _hash_text(self, text: str, input_type: str = "passage") -> str:
        """Model, endpoint, dimension and input type all form part of the key."""
        payload = "\0".join((
            str(NVIDIA_BASE_URL), str(EMBEDDING_MODEL),
            str(EMBEDDING_DIMENSION), input_type, text,
        ))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _load_disk_cache(self) -> None:
        path = Path(EMBEDDING_CACHE_FILE)
        if not path.exists():
            return
        try:
            with _CACHE_LOCK:
                with path.open("r", encoding="utf-8") as file:
                    data = json.load(file)
                # Check cache version and embedding configuration
                cache_version = data.get("version", 1)
                cache_model = data.get("embedding_model")
                cache_dimension = data.get("embedding_dimension")
                current_config = (EMBEDDING_MODEL, EMBEDDING_DIMENSION)
                cache_config = (cache_model, cache_dimension)

                # Invalidate cache if version, model, or dimension changed
                if cache_version != 2 or cache_config != current_config:
                    logger.info("Embedding cache invalidated due to version/config change")
                    self._mem_cache = {}
                    return

                entries = data.get("embeddings", {}) if isinstance(data, dict) else {}
                # Older cache files were a raw dict. Their legacy keys are not
                # model-scoped, so intentionally do not reuse them.
                if isinstance(entries, dict):
                    self._mem_cache = {
                        key: value for key, value in entries.items()
                        if isinstance(key, str)
                        and isinstance(value, list)
                        and len(value) == EMBEDDING_DIMENSION
                    }
                self._cache_epoch = _CACHE_EPOCH
            logger.info("Embedding cache loaded: %s entries", len(self._mem_cache))
        except Exception as exc:
            logger.warning("Could not load embedding cache (%s); starting fresh", exc)
            self._mem_cache = {}

    def _save_disk_cache(self) -> None:
        """Merge cached entries and atomically replace the JSON cache file."""
        path = Path(EMBEDDING_CACHE_FILE)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with _CACHE_LOCK:
                merged: Dict[str, List[float]] = {}
                if path.exists():
                    try:
                        existing = json.loads(path.read_text(encoding="utf-8"))
                        entries = existing.get("embeddings", {}) if isinstance(existing, dict) else {}
                        if isinstance(entries, dict):
                            merged.update({
                                k: v for k, v in entries.items()
                                if isinstance(v, list) and len(v) == EMBEDDING_DIMENSION
                            })
                    except Exception:
                        logger.warning("Existing embedding cache is unreadable; rebuilding it")
                merged.update(self._mem_cache)
                if len(merged) > MAX_CACHE_ENTRIES:
                    merged = dict(list(merged.items())[-MAX_CACHE_ENTRIES:])
                temp_name = None
                try:
                    with tempfile.NamedTemporaryFile(
                        mode="w", encoding="utf-8", dir=str(path.parent),
                        prefix=f"{path.name}.", suffix=".tmp", delete=False,
                    ) as temp_file:
                        temp_name = temp_file.name
                        json.dump(
                            {
                                "version": 2,
                                "embedding_model": EMBEDDING_MODEL,
                                "embedding_dimension": EMBEDDING_DIMENSION,
                                "embeddings": merged,
                            },
                            temp_file, separators=(",", ":"),
                        )
                        temp_file.flush()
                        os.fsync(temp_file.fileno())
                    os.replace(temp_name, path)
                    temp_name = None
                finally:
                    if temp_name and os.path.exists(temp_name):
                        os.unlink(temp_name)
                self._mem_cache = merged
                self._cache_epoch = _CACHE_EPOCH
        except Exception as exc:
            logger.warning("Could not save embedding cache: %s", exc)

    @property
    def cache_size(self) -> int:
        self._ensure_cache_epoch()
        return len(self._mem_cache)

    def clear_cache(self) -> None:
        global _CACHE_EPOCH
        with _CACHE_LOCK:
            _CACHE_EPOCH += 1
            self._mem_cache = {}
            self._cache_epoch = _CACHE_EPOCH
            try:
                path = Path(EMBEDDING_CACHE_FILE)
                if path.exists():
                    path.unlink()
            except Exception as exc:
                logger.warning("Could not delete embedding cache file: %s", exc)

    # ── Rate limiting / retries ──────────────────────────────────────────────

    @staticmethod
    def _wait_for_rate_limit() -> None:
        limit = max(1, int(MAX_REQUESTS_PER_MINUTE))
        while True:
            wait_seconds = 0.0
            now = time.monotonic()
            with _RATE_LOCK:
                while _REQUEST_TIMESTAMPS and now - _REQUEST_TIMESTAMPS[0] >= 60.0:
                    _REQUEST_TIMESTAMPS.popleft()
                if len(_REQUEST_TIMESTAMPS) < limit:
                    _REQUEST_TIMESTAMPS.append(now)
                    return
                wait_seconds = max(0.01, 60.0 - (now - _REQUEST_TIMESTAMPS[0]))
            time.sleep(wait_seconds)

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        status = getattr(exc, "status_code", None)
        if status is None and getattr(exc, "response", None) is not None:
            status = getattr(exc.response, "status_code", None)
        if status is not None:
            try:
                code = int(status)
                return code in (408, 409, 429) or code >= 500
            except (TypeError, ValueError):
                pass
        if isinstance(exc, (TimeoutError, ConnectionError)):
            return True
        message = str(exc).lower()
        return any(token in message for token in (
            "timed out", "timeout", "connection reset", "temporarily unavailable",
            "temporary failure", "rate limit", "try again",
        ))

    # ── Public API ────────────────────────────────────────────────────────────

    def generate_embedding(
        self, text: str, input_type: str = "passage", *, _persist: bool = True,
    ) -> List[float]:
        if input_type not in {"passage", "query"}:
            raise ValueError("input_type must be 'passage' or 'query'.")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Embedding input text must be a non-empty string.")

        self._ensure_cache_epoch()
        cache_key = self._hash_text(text, input_type)
        with _CACHE_LOCK:
            cached = self._mem_cache.get(cache_key)
        if cached is not None:
            return cached

        attempts = max(1, int(MAX_RETRIES))
        for attempt in range(1, attempts + 1):
            try:
                self._wait_for_rate_limit()
                response = self.client.embeddings.create(
                    model=EMBEDDING_MODEL,
                    input=text,
                    extra_body={
                        "input_type": input_type,
                        "truncate": "END",
                        "dimensions": EMBEDDING_DIMENSION,
                        "embedding_type": "float",
                    },
                )
                embedding = list(response.data[0].embedding)
                if len(embedding) != EMBEDDING_DIMENSION:
                    raise ValueError(
                        f"Unexpected embedding dimension {len(embedding)}; "
                        f"expected {EMBEDDING_DIMENSION}."
                    )
                with _CACHE_LOCK:
                    self._mem_cache[cache_key] = embedding
                if _persist:
                    self._save_disk_cache()
                return embedding
            except Exception as exc:
                if attempt >= attempts or not self._is_retryable(exc):
                    raise RuntimeError(f"Embedding request failed: {exc}") from exc
                delay = min(2 ** attempt, 30)
                logger.warning(
                    "Retryable embedding failure (%s/%s); waiting %ss: %s",
                    attempt, attempts, delay, exc,
                )
                time.sleep(delay)
        raise RuntimeError("Embedding request failed without a response.")

    def generate_batch_embeddings(
        self, chunks: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Embed a bounded chunk batch, then persist cache updates once."""
        results = []
        api_calls = 0
        cache_hits = 0
        self._ensure_cache_epoch()

        for chunk in chunks:
            if "text" not in chunk:
                raise ValueError("Each chunk must contain a 'text' field.")
            cache_key = self._hash_text(chunk["text"], "passage")
            with _CACHE_LOCK:
                was_cached = cache_key in self._mem_cache
            embedding = self.generate_embedding(
                chunk["text"], input_type="passage", _persist=False,
            )
            cache_hits += int(was_cached)
            api_calls += int(not was_cached)
            enriched = dict(chunk)
            enriched["embedding"] = embedding
            enriched["timestamp"] = datetime.now(timezone.utc).isoformat()
            results.append(enriched)

        if api_calls:
            self._save_disk_cache()
        logger.info(
            "Batch embeddings done — %s API calls, %s cache hits",
            api_calls, cache_hits,
        )
        return results

    def prepare_embedding_data(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return self.generate_batch_embeddings(chunks)
