"""Manual NVIDIA hosted API smoke test. Run: python tests/test_nvidia.py

Not executed during pytest collection. Tests both chat models and the embedding model,
and reports all results before exiting.
"""
import os
import sys
from pathlib import Path

# Add project root to sys.path for config imports
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


def _visible_text(message):
    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "".join(
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in content
        ).strip()
    return ""


def run_nvidia_connection_smoke_test():
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv()
    from config import (
        NVIDIA_BASE_URL,
        NVIDIA_CHAT_API_KEY,
        NVIDIA_EMBEDDING_API_KEY,
        PRIMARY_MODEL,
        SECONDARY_MODEL,
        EMBEDDING_MODEL,
        EMBEDDING_DIMENSION,
    )

    chat_key = NVIDIA_CHAT_API_KEY or os.getenv("NVIDIA_CHAT_API_KEY")
    embedding_key = NVIDIA_EMBEDDING_API_KEY or os.getenv("NVIDIA_EMBEDDING_API_KEY")
    if not chat_key or not embedding_key:
        raise RuntimeError(
            "Set both NVIDIA_CHAT_API_KEY and NVIDIA_EMBEDDING_API_KEY in .env"
        )

    failures = []

    # Test primary chat model
    print(f"Testing primary chat model: {PRIMARY_MODEL}")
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
        text = _visible_text(choices[0].message) if choices else ""
        if not text:
            finish_reason = getattr(choices[0], "finish_reason", None) if choices else None
            raise RuntimeError(
                f"Model returned no visible text (finish_reason={finish_reason!r})."
            )
        print(f"  PASS: {text}")
    except Exception as exc:
        failures.append(f"Primary chat: {exc}")
        print(f"  FAIL: {exc}")

    # Test secondary/fallback chat model
    print(f"Testing secondary chat model: {SECONDARY_MODEL}")
    try:
        chat_client = OpenAI(api_key=chat_key, base_url=NVIDIA_BASE_URL)
        response = chat_client.chat.completions.create(
            model=SECONDARY_MODEL,
            messages=[{"role": "user", "content": "Reply with exactly: OK"}],
            max_tokens=128,
            temperature=0.0,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        choices = getattr(response, "choices", None) or []
        text = _visible_text(choices[0].message) if choices else ""
        if not text:
            finish_reason = getattr(choices[0], "finish_reason", None) if choices else None
            raise RuntimeError(
                f"Model returned no visible text (finish_reason={finish_reason!r})."
            )
        print(f"  PASS: {text}")
    except Exception as exc:
        failures.append(f"Secondary chat: {exc}")
        print(f"  FAIL: {exc}")

    # Test embedding model with passage input_type
    print(f"Testing embedding model (passage): {EMBEDDING_MODEL} (expected {EMBEDDING_DIMENSION} dims)")
    try:
        embedding_client = OpenAI(api_key=embedding_key, base_url=NVIDIA_BASE_URL)
        embedding_response = embedding_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input="SmartDocs AI embedding smoke test",
            dimensions=EMBEDDING_DIMENSION,
            extra_body={
                "input_type": "passage",
                "truncate": "END",
                "embedding_type": "float",
            },
        )
        data = getattr(embedding_response, "data", None) or []
        dimension = len(data[0].embedding) if data else 0
        if dimension != EMBEDDING_DIMENSION:
            raise RuntimeError(
                f"Expected {EMBEDDING_DIMENSION} dimensions, received {dimension}."
            )
        print(f"  PASS: {dimension} dimensions")
    except Exception as exc:
        failures.append(f"Embeddings (passage): {exc}")
        print(f"  FAIL: {exc}")

    # Test embedding model with query input_type
    print(f"Testing embedding model (query): {EMBEDDING_MODEL} (expected {EMBEDDING_DIMENSION} dims)")
    try:
        embedding_client = OpenAI(api_key=embedding_key, base_url=NVIDIA_BASE_URL)
        embedding_response = embedding_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input="What is RAG?",
            dimensions=EMBEDDING_DIMENSION,
            extra_body={
                "input_type": "query",
                "truncate": "END",
                "embedding_type": "float",
            },
        )
        data = getattr(embedding_response, "data", None) or []
        dimension = len(data[0].embedding) if data else 0
        if dimension != EMBEDDING_DIMENSION:
            raise RuntimeError(
                f"Expected {EMBEDDING_DIMENSION} dimensions, received {dimension}."
            )
        print(f"  PASS: {dimension} dimensions")
    except Exception as exc:
        failures.append(f"Embeddings (query): {exc}")
        print(f"  FAIL: {exc}")

    if failures:
        raise RuntimeError("NVIDIA smoke test failed: " + " | ".join(failures))
    print("\nPASS: All NVIDIA APIs are responding with visible chat text and the configured embedding size.")


if __name__ == "__main__":
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    run_nvidia_connection_smoke_test()
