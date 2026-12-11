"""Focused tests for the provider-independent LLM foundation."""

from __future__ import annotations

import pytest

from config.llm_settings import LLMSettings, load_llm_settings
from llm.contracts import LLMRequest, LLMResponse
from llm.exceptions import (
    LLMConfigurationError,
    UnsupportedProviderError,
)
from llm.factory import create_llm_provider
from llm.providers.mock import MockLLMProvider


def test_default_mock_provider_configuration() -> None:
    settings = load_llm_settings({})

    assert settings.provider == "mock"
    assert settings.timeout_seconds == 30
    assert settings.total_request_timeout == 30
    assert settings.max_retries == 2
    assert settings.active_api_key is None


def test_environment_based_provider_selection() -> None:
    settings = load_llm_settings({
        "LLM_PROVIDER": "openai",
        "OPENAI_API_KEY": "test-key",
        "OPENAI_MODEL": "test-model",
    })

    assert settings.provider == "openai"


def test_provider_specific_model_configuration() -> None:
    settings = load_llm_settings({
        "LLM_PROVIDER": "gemini",
        "GEMINI_API_KEY": "test-key",
        "GEMINI_MODEL": "test-model",
    })

    assert settings.active_model == "test-model"
    assert settings.active_api_key == "test-key"


def test_total_request_timeout_can_override_legacy_timeout() -> None:
    settings = load_llm_settings({
        "LLM_TIMEOUT_SECONDS": "10",
        "LLM_TOTAL_REQUEST_TIMEOUT_SECONDS": "25",
    })

    assert settings.timeout_seconds == 10
    assert settings.total_request_timeout == 25


def test_missing_cloud_api_key_validation() -> None:
    with pytest.raises(LLMConfigurationError, match="OPENAI_API_KEY"):
        load_llm_settings({"LLM_PROVIDER": "openai", "OPENAI_MODEL": "test-model"})


def test_mock_provider_works_without_credentials() -> None:
    provider = create_llm_provider(load_llm_settings({}))

    assert isinstance(provider, MockLLMProvider)


def test_mock_provider_returns_normalized_response_contract() -> None:
    provider = MockLLMProvider()
    response = provider.generate(LLMRequest(user_prompt="Summarize the data"))

    assert isinstance(response, LLMResponse)
    assert response.provider_identifier == "mock"
    assert response.model_identifier == "mock-model-v1"
    assert response.metadata["mock"] is True
    assert response.metadata["network_access"] is False


def test_mock_interpretation_is_deterministic_and_context_derived() -> None:
    response = MockLLMProvider().generate(LLMRequest(
        user_prompt="Interpret the profiling context.",
        context={
            "dataset": {"table_count": 1, "total_rows": 12, "total_columns": 2},
            "quality": {
                "finding_count": 1,
                "findings": [{
                    "description": "A required identifier has missing values.",
                    "severity": "warning",
                    "table_id": "orders",
                    "column_ids": ["customer_id"],
                }],
            },
            "relationships": [{
                "parent_table": "customers",
                "parent_columns": ["customer_id"],
                "child_table": "orders",
                "child_columns": ["customer_id"],
                "relationship_type": "one_to_many",
            }],
            "preprocessing": {
                "recommendations": [{
                    "operation": "review_missingness",
                    "rationale": "Assess the effect of missing customer identifiers.",
                    "table_id": "orders",
                }],
            },
        },
    ))

    assert "12 row(s)" in response.text
    assert "A required identifier has missing values." in response.text
    assert "customers (customer_id) -> orders (customer_id)" in response.text
    assert "Assess the effect of missing customer identifiers." in response.text
    assert response.metadata["mock"] is True
    assert response.metadata["network_access"] is False


def test_factory_selects_mock_provider() -> None:
    provider = create_llm_provider(load_llm_settings({"LLM_PROVIDER": "mock"}))

    assert provider.provider_identifier == "mock"


def test_unsupported_provider_handling() -> None:
    settings = LLMSettings(
        provider="future",
        timeout_seconds=30,
        max_retries=2,
        openai_api_key=None,
        openai_model=None,
        gemini_api_key=None,
        gemini_model=None,
    )

    with pytest.raises(UnsupportedProviderError, match="future"):
        create_llm_provider(settings)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("LLM_TIMEOUT_SECONDS", "0"),
        ("LLM_TIMEOUT_SECONDS", "-1"),
        ("LLM_TIMEOUT_SECONDS", "invalid"),
        ("LLM_TOTAL_REQUEST_TIMEOUT_SECONDS", "0"),
        ("LLM_TOTAL_REQUEST_TIMEOUT_SECONDS", "nan"),
        ("LLM_MAX_RETRIES", "-1"),
        ("LLM_MAX_RETRIES", "invalid"),
    ],
)
def test_invalid_timeout_and_retry_configuration(name: str, value: str) -> None:
    with pytest.raises(LLMConfigurationError):
        load_llm_settings({"LLM_PROVIDER": "mock", name: value})


def test_mock_provider_requires_no_network_access(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_network(*args: object, **kwargs: object) -> object:
        raise AssertionError("Mock provider attempted network access")

    monkeypatch.setattr("socket.create_connection", fail_network)
    response = MockLLMProvider().execute(
        LLMRequest(user_prompt="No network operation"),
    )

    assert response.metadata["network_access"] is False
