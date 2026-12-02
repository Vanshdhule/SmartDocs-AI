"""Regression tests for clearer NVIDIA API error messages."""

from utils.error_handler import classify_api_error


class GoneError(Exception):
    status_code = 410


def test_http_410_explains_retired_model_endpoint():
    message = classify_api_error(GoneError("Gone"))
    assert "410 Gone" in message
    assert "SMARTDOCS_CHAT_MODEL" in message


def test_other_errors_keep_authentication_guidance():
    message = classify_api_error(Exception("unauthorized API key"))
    assert "NVIDIA_CHAT_API_KEY" in message
