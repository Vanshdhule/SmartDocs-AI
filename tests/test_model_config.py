"""Regression tests for configurable NVIDIA hosted chat models."""

from config.config import PRIMARY_MODEL, SECONDARY_MODEL, AVAILABLE_MODELS


def test_default_primary_model_is_current_nemotron_lightning():
    assert PRIMARY_MODEL == "nvidia/nemotron-3.5-lightning-30b-a3b"


def test_default_fallback_model_is_current_nemotron_super_vl():
    assert SECONDARY_MODEL == "nvidia/nemotron-3.5-super-vl-120b-a12b"


def test_model_selector_contains_only_configured_models():
    assert list(AVAILABLE_MODELS.values()) == [PRIMARY_MODEL, SECONDARY_MODEL]
