"""Network-isolated tests for the Gemini provider adapter."""

from __future__ import annotations

import json
import socket
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from config.llm_settings import LLMSettings, load_llm_settings
from llm.contracts import LLMRequest, LLMResponse
from llm.exceptions import (
    InvalidProviderRequestError,
    InvalidProviderResponseError,
    LLMConfigurationError,
    ProviderAuthenticationError,
    ProviderExecutionError,
    ProviderNetworkError,
    ProviderRateLimitError,
    ProviderTemporaryError,
    ProviderTimeoutError,
    UnsupportedProviderError,
    UnsupportedModelError,
)
from llm.factory import PROVIDER_REGISTRY, create_llm_provider
from llm.providers.gemini import GeminiProvider
from llm.providers.mock import MockLLMProvider


def _settings(
    *,
    api_key: str | None = "test-gemini-key",
    model: str | None = "test-gemini-model",
    timeout: float = 12.5,
    retries: int = 2,
    total_timeout: float | None = None,
) -> LLMSettings:
    return LLMSettings(
        provider="gemini",
        timeout_seconds=timeout,
        max_retries=retries,
        total_request_timeout_seconds=total_timeout,
        gemini_api_key=api_key,
        gemini_model=model,
    )


class FakeInteractions:
    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


class FakeClient:
    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.interactions = FakeInteractions(response=response, error=error)


class SequencedInteractions:
    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class SequencedClient:
    def __init__(self, outcomes: list[Any]) -> None:
        self.interactions = SequencedInteractions(outcomes)


def _install_fake_sdk(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    captured: dict[str, Any] = {}

    class HttpRetryOptions:
        def __init__(self, *, attempts: int) -> None:
            self.attempts = attempts

    class HttpOptions:
        def __init__(self, *, timeout: int, retry_options: HttpRetryOptions) -> None:
            self.timeout = timeout
            self.retry_options = retry_options

    class Client:
        def __init__(self, *, api_key: str, http_options: HttpOptions) -> None:
            captured["api_key"] = api_key
            captured["http_options"] = http_options

    google_module = ModuleType("google")
    genai_module = ModuleType("google.genai")
    types_module = ModuleType("google.genai.types")
    setattr(genai_module, "Client", Client)
    setattr(genai_module, "types", types_module)
    setattr(types_module, "HttpOptions", HttpOptions)
    setattr(types_module, "HttpRetryOptions", HttpRetryOptions)
    setattr(google_module, "genai", genai_module)

    monkeypatch.setitem(sys.modules, "google", google_module)
    monkeypatch.setitem(sys.modules, "google.genai", genai_module)
    monkeypatch.setitem(sys.modules, "google.genai.types", types_module)
    return captured


def _response(
    text: str = "Gemini response",
    usage: Any = None,
) -> SimpleNamespace:
    return SimpleNamespace(output_text=text, usage=usage)


def test_initializes_official_sdk_using_configured_credentials_and_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _install_fake_sdk(monkeypatch)

    provider = GeminiProvider(_settings())

    assert provider.provider_identifier == "gemini"
    assert provider.model_identifier == "test-gemini-model"
    assert captured["api_key"] == "test-gemini-key"
    assert captured["http_options"].timeout == 12_500
    assert captured["http_options"].retry_options.attempts == 1


def test_missing_credentials_are_reported_without_revealing_secrets() -> None:
    with pytest.raises(LLMConfigurationError, match="GEMINI_API_KEY"):
        GeminiProvider(_settings(api_key=None))

    with pytest.raises(LLMConfigurationError, match="GEMINI_MODEL"):
        GeminiProvider(_settings(model=None))

    with pytest.raises(LLMConfigurationError, match="GEMINI_API_KEY"):
        load_llm_settings({"LLM_PROVIDER": "gemini"})


def test_converts_normalized_request_to_interactions_api_arguments() -> None:
    client = FakeClient(response=_response())
    provider = GeminiProvider(_settings(), client=client)
    request = LLMRequest(
        system_instructions="Use concise, evidence-based language.",
        user_prompt="Summarize these facts.",
        context={"rows": 12, "mean": 4.5},
        response_format="json",
    )

    provider.generate(request)

    arguments = client.interactions.calls[0]
    assert arguments["model"] == "test-gemini-model"
    assert arguments["system_instruction"] == "Use concise, evidence-based language."
    assert arguments["input"].startswith("Summarize these facts.")
    assert json.loads(arguments["input"].split("Structured context (JSON):\n", 1)[1]) == {
        "mean": 4.5,
        "rows": 12,
    }
    assert arguments["response_format"] == {
        "type": "text",
        "mime_type": "application/json",
    }
    assert arguments["store"] is False
    assert arguments["timeout"] == 12.5
    assert arguments["response_mime_type"] == "application/json"


def test_passes_dictionary_response_format_to_sdk() -> None:
    client = FakeClient(response=_response())
    provider = GeminiProvider(_settings(), client=client)
    schema = {"type": "text", "mime_type": "application/json", "schema": {"type": "object"}}

    provider.generate(LLMRequest(user_prompt="Return structured output", response_format=schema))

    assert client.interactions.calls[0]["response_format"] == schema
    assert client.interactions.calls[0]["response_mime_type"] == "application/json"


def test_plain_text_interpretation_omits_response_format_arguments() -> None:
    client = FakeClient(response=_response("## Executive Summary\nEvidence-based text."))
    provider = GeminiProvider(_settings(), client=client)
    request = LLMRequest(
        system_instructions="Interpret supplied profiling results.",
        user_prompt="Explain the context in Markdown.",
        context={"dataset": {"table_count": 1}},
    )

    response = provider.generate(request)

    arguments = client.interactions.calls[0]
    assert response.text == "## Executive Summary\nEvidence-based text."
    assert arguments["model"] == "test-gemini-model"
    assert arguments["store"] is False
    assert arguments["timeout"] == 12.5
    assert arguments["input"].startswith("Explain the context in Markdown.")
    assert '"table_count": 1' in arguments["input"]
    assert "response_format" not in arguments
    assert "response_mime_type" not in arguments


def test_unexpected_interactions_response_shape_is_a_typed_error() -> None:
    provider = GeminiProvider(
        _settings(),
        client=FakeClient(response={"steps": [{"type": "model_output"}]}),
    )

    with pytest.raises(InvalidProviderResponseError, match="empty or unusable"):
        provider.generate(LLMRequest(user_prompt="Interpret context"))


def test_returns_normalized_response_and_extracts_token_usage() -> None:
    client = FakeClient(response=_response(
        usage=SimpleNamespace(
            total_input_tokens=20,
            total_output_tokens=7,
            total_tokens=27,
        ),
    ))
    provider = GeminiProvider(_settings(), client=client)

    response = provider.generate(LLMRequest(user_prompt="Hello"))

    assert isinstance(response, LLMResponse)
    assert response.text == "Gemini response"
    assert response.provider_identifier == "gemini"
    assert response.model_identifier == "test-gemini-model"
    assert response.usage.model_dump() == {
        "prompt_tokens": 20,
        "completion_tokens": 7,
        "total_tokens": 27,
    }
    assert response.metadata["stored_remotely"] is False
    assert response.metadata["request_diagnostics"]["status"] == "completed"
    assert response.metadata["request_diagnostics"]["attempt_number"] == 1


def test_missing_usage_metadata_is_optional() -> None:
    response = GeminiProvider(
        _settings(),
        client=FakeClient(response=_response(usage=None)),
    ).generate(LLMRequest(user_prompt="Hello"))

    assert response.usage is None


@pytest.mark.parametrize("text", ["", "  ", None])
def test_empty_response_is_rejected(text: str | None) -> None:
    with pytest.raises(InvalidProviderResponseError, match="empty or unusable"):
        GeminiProvider(
            _settings(),
            client=FakeClient(response=_response(text=text)),
        ).generate(LLMRequest(user_prompt="Hello"))


@pytest.mark.parametrize(
    ("exception", "normalized_type"),
    [
        (RuntimeError("unauthorized response with test-gemini-key"), ProviderAuthenticationError),
        (RuntimeError("API key is not valid"), ProviderAuthenticationError),
        (RuntimeError("rate limited"), ProviderRateLimitError),
        (TimeoutError("timeout"), ProviderTimeoutError),
        (ConnectionError("connection interrupted"), ProviderNetworkError),
        (RuntimeError("invalid request"), InvalidProviderRequestError),
        (RuntimeError("unknown provider failure"), ProviderExecutionError),
    ],
)
def test_translates_provider_errors_without_copying_error_messages(
    exception: Exception,
    normalized_type: type[ProviderExecutionError],
) -> None:
    status_codes = {
        ProviderAuthenticationError: 401,
        ProviderRateLimitError: 429,
        InvalidProviderRequestError: 400,
    }
    status_code = status_codes.get(normalized_type)
    if status_code is not None:
        setattr(exception, "status_code", status_code)
    elif isinstance(exception, RuntimeError) and str(exception).startswith("unauthorized"):
        setattr(exception, "status_code", 401)

    provider = GeminiProvider(
        _settings(retries=0),
        client=FakeClient(error=exception),
    )
    with pytest.raises(normalized_type) as caught:
        provider.generate(LLMRequest(user_prompt="Hello"))

    assert "test-gemini-key" not in str(caught.value)
    assert "test-gemini-key" not in json.dumps(caught.value.diagnostics)


def test_404_is_classified_as_unsupported_model() -> None:
    error = RuntimeError("model not found")
    setattr(error, "status_code", 404)
    provider = GeminiProvider(_settings(), client=FakeClient(error=error))

    with pytest.raises(UnsupportedModelError, match="model was not found"):
        provider.generate(LLMRequest(user_prompt="Hello"))


def test_sdk_level_retries_are_disabled_to_prevent_retry_multiplication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _install_fake_sdk(monkeypatch)
    GeminiProvider(_settings(retries=4))

    assert captured["http_options"].retry_options.attempts == 1


def test_continuation_timeout_is_normalized_as_provider_timeout() -> None:
    continuation_error = RuntimeError("continuation interrupted")
    continuation_error.__cause__ = TimeoutError("overall deadline")
    provider = GeminiProvider(
        _settings(retries=0),
        client=FakeClient(error=continuation_error),
    )

    with pytest.raises(ProviderTimeoutError, match="request timed out"):
        provider.generate(LLMRequest(user_prompt="Hello"))


def test_non_retryable_request_error_is_not_retried() -> None:
    error = RuntimeError("bad request")
    setattr(error, "status_code", 400)
    client = FakeClient(error=error)
    provider = GeminiProvider(_settings(retries=3), client=client)

    with pytest.raises(InvalidProviderRequestError):
        provider.generate(LLMRequest(user_prompt="Hello"))

    assert len(client.interactions.calls) == 1


def test_temporary_server_error_retries_within_the_application_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    temporary_error = RuntimeError("temporary server failure")
    setattr(temporary_error, "status_code", 503)
    client = SequencedClient([temporary_error, _response("recovered")])
    provider = GeminiProvider(
        _settings(retries=1, timeout=5.0, total_timeout=5.0),
        client=client,
    )

    def skip_sleep(delay: float) -> None:
        del delay

    monkeypatch.setattr("llm.providers.gemini.time.sleep", skip_sleep)

    response = provider.generate(LLMRequest(user_prompt="Hello"))

    assert response.text == "recovered"
    assert len(client.interactions.calls) == 2
    assert response.metadata["request_diagnostics"]["retry_occurred"] is True
    assert response.metadata["request_diagnostics"]["attempt_number"] == 2


def test_retry_attempt_limit_ends_with_the_last_typed_provider_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_error = RuntimeError("temporary server failure")
    setattr(first_error, "status_code", 503)
    last_error = RuntimeError("temporary server failure")
    setattr(last_error, "status_code", 503)
    client = SequencedClient([first_error, last_error, _response("unused")])
    provider = GeminiProvider(
        _settings(retries=1, timeout=5.0, total_timeout=5.0),
        client=client,
    )

    def skip_sleep(delay: float) -> None:
        del delay

    monkeypatch.setattr("llm.providers.gemini.time.sleep", skip_sleep)

    with pytest.raises(ProviderTemporaryError) as caught:
        provider.generate(LLMRequest(user_prompt="Hello"))

    assert len(client.interactions.calls) == 2
    assert caught.value.diagnostics["attempt_number"] == 2
    assert caught.value.diagnostics["maximum_attempts"] == 2
    assert caught.value.diagnostics["retry_occurred"] is True


def test_retry_after_is_honored_without_exceeding_remaining_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rate_limit_error = RuntimeError("rate limited")
    setattr(rate_limit_error, "status_code", 429)
    setattr(
        rate_limit_error,
        "response",
        SimpleNamespace(headers={"Retry-After": "1.25"}),
    )
    client = SequencedClient([rate_limit_error, _response("recovered")])
    provider = GeminiProvider(
        _settings(retries=1, timeout=5.0, total_timeout=5.0),
        client=client,
    )
    delays: list[float] = []
    monkeypatch.setattr(
        "llm.providers.gemini.time.sleep",
        lambda delay: delays.append(delay),
    )

    provider.generate(LLMRequest(user_prompt="Hello"))

    assert delays == [1.25]
    assert len(client.interactions.calls) == 2


def test_total_request_budget_rejects_a_late_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [0.0]

    def slow_success(**_kwargs: Any) -> Any:
        del _kwargs
        clock[0] += 2.0
        return _response("too late")

    client = SimpleNamespace(
        interactions=SimpleNamespace(create=slow_success),
    )
    provider = GeminiProvider(
        _settings(retries=0, timeout=5.0, total_timeout=1.0),
        client=client,
    )
    monkeypatch.setattr("llm.providers.gemini.time.monotonic", lambda: clock[0])

    with pytest.raises(ProviderTimeoutError) as caught:
        provider.generate(LLMRequest(user_prompt="Hello"))

    assert caught.value.diagnostics["status"] == "timed_out"
    assert caught.value.diagnostics["maximum_attempts"] == 1


def test_retry_is_not_started_when_delay_exceeds_remaining_budget() -> None:
    temporary_error = RuntimeError("temporary server failure")
    setattr(temporary_error, "status_code", 503)
    client = SequencedClient([temporary_error, _response("must not be requested")])
    provider = GeminiProvider(
        _settings(retries=2, timeout=5.0, total_timeout=0.1),
        client=client,
    )

    with pytest.raises(ProviderTemporaryError):
        provider.generate(LLMRequest(user_prompt="Hello"))

    assert len(client.interactions.calls) == 1


def test_authentication_errors_are_never_retried() -> None:
    authentication_error = RuntimeError("invalid credentials")
    setattr(authentication_error, "status_code", 401)
    client = FakeClient(error=authentication_error)
    provider = GeminiProvider(_settings(retries=3), client=client)

    with pytest.raises(ProviderAuthenticationError):
        provider.generate(LLMRequest(user_prompt="Hello"))

    assert len(client.interactions.calls) == 1


def test_translated_provider_error_keeps_original_exception_as_cause() -> None:
    original = RuntimeError("temporary server failure")
    setattr(original, "status_code", 503)
    provider = GeminiProvider(_settings(retries=0), client=FakeClient(error=original))

    with pytest.raises(ProviderTemporaryError) as caught:
        provider.generate(LLMRequest(user_prompt="Hello"))

    assert caught.value.__cause__ is original
    assert caught.value.diagnostics["error_category"] == "ProviderTemporaryError"


def test_factory_registers_and_selects_gemini(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_sdk(monkeypatch)
    settings = load_llm_settings({
        "LLM_PROVIDER": "gemini",
        "GEMINI_API_KEY": "test-gemini-key",
        "GEMINI_MODEL": "test-gemini-model",
    })

    provider = create_llm_provider(settings)

    assert PROVIDER_REGISTRY["gemini"] is GeminiProvider
    assert isinstance(provider, GeminiProvider)


def test_openai_remains_unimplemented() -> None:
    settings = LLMSettings(
        provider="openai",
        openai_api_key="test-openai-key",
        openai_model="test-openai-model",
    )

    with pytest.raises(UnsupportedProviderError, match="openai"):
        create_llm_provider(settings)


def test_mock_provider_regression_has_no_network_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_network(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise AssertionError("Mock provider attempted network access")

    monkeypatch.setattr(socket, "create_connection", fail_network)
    response = MockLLMProvider().generate(LLMRequest(user_prompt="Mock only"))

    assert response.provider_identifier == "mock"
    assert response.metadata["network_access"] is False
