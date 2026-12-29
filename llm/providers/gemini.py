"""Google Gemini implementation of the normalized LLM provider contract."""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from uuid import uuid4

from config.llm_settings import LLMSettings
from llm.contracts import LLMRequest, LLMResponse, LLMTokenUsage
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
    UnsupportedModelError,
)
from llm.providers.base import LLMProvider


logger = logging.getLogger(__name__)
_MINIMUM_RETRY_ATTEMPT_BUDGET_SECONDS = 1.0


class GeminiProvider(LLMProvider):
    """Call Gemini through Google's official ``google-genai`` SDK."""

    def __init__(self, settings: LLMSettings, *, client: Any | None = None) -> None:
        if settings.provider != "gemini":
            raise LLMConfigurationError("GeminiProvider requires LLM_PROVIDER=gemini.")
        api_key = settings.gemini_api_key
        if not api_key or not api_key.strip():
            raise LLMConfigurationError(
                "GEMINI_API_KEY is required when LLM_PROVIDER=gemini."
            )
        if not settings.gemini_model:
            raise LLMConfigurationError(
                "GEMINI_MODEL is required when LLM_PROVIDER=gemini."
            )
        if (
            not math.isfinite(settings.timeout_seconds)
            or settings.timeout_seconds <= 0
            or not math.isfinite(settings.total_request_timeout)
            or settings.total_request_timeout <= 0
            or isinstance(settings.max_retries, bool)
            or not isinstance(settings.max_retries, int)
            or settings.max_retries < 0
        ):
            raise LLMConfigurationError(
                "Gemini timeout and retry settings must be valid positive/non-negative values."
            )

        self._settings = settings
        self._client = (
            client
            if client is not None
            else self._create_sdk_client(settings, api_key)
        )

    @property
    def provider_identifier(self) -> str:
        return "gemini"

    @property
    def model_identifier(self) -> str:
        return self._settings.gemini_model or ""

    @staticmethod
    def _create_sdk_client(settings: LLMSettings, api_key: str) -> Any:
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise ProviderExecutionError(
                "The Gemini SDK is unavailable. Install the project dependencies."
            ) from exc

        timeout_milliseconds = max(1, math.ceil(settings.timeout_seconds * 1000))
        http_options = types.HttpOptions(
            timeout=timeout_milliseconds,
            retry_options=types.HttpRetryOptions(
                attempts=1,
            ),
        )
        return genai.Client(
            api_key=api_key,
            http_options=http_options,
        )

    @staticmethod
    def _response_format(value: dict[str, Any] | str | None) -> dict[str, Any] | None:
        if value is None:
            return None
        if isinstance(value, dict):
            return value

        normalized = value.strip().lower()
        mime_type = {
            "json": "application/json",
            "text": "text/plain",
        }.get(normalized, normalized)
        if "/" not in mime_type:
            raise InvalidProviderRequestError(
                "Gemini response_format strings must be a MIME type, 'json', or 'text'."
            )
        return {"type": "text", "mime_type": mime_type}

    @staticmethod
    def _usage(response: Any) -> LLMTokenUsage | None:
        usage = getattr(response, "usage", None)
        if usage is None:
            return None

        def count(attribute: str) -> int | None:
            value = (
                usage.get(attribute)
                if isinstance(usage, Mapping)
                else getattr(usage, attribute, None)
            )
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                return None
            return value

        prompt_tokens = count("total_input_tokens")
        completion_tokens = count("total_output_tokens")
        total_tokens = count("total_tokens")
        if prompt_tokens is None and completion_tokens is None and total_tokens is None:
            return None
        return LLMTokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )

    @staticmethod
    def _translate_error(error: Exception) -> ProviderExecutionError:
        status_code = getattr(error, "status_code", None)
        if not isinstance(status_code, int):
            status_code = getattr(getattr(error, "response", None), "status_code", None)
        if not isinstance(status_code, int):
            status_code = getattr(error, "code", None)
        if not isinstance(status_code, int):
            status_code = None

        error_names: list[str] = []
        cause = error
        for _ in range(5):
            error_names.append(type(cause).__name__.lower())
            next_cause = cause.__cause__ or cause.__context__
            if next_cause is None or next_cause is cause:
                break
            cause = next_cause
        error_name = " ".join(error_names)
        detail = " ".join(
            str(getattr(error, field, ""))
            for field in ("status", "message")
        ) + " " + str(error)
        detail = detail.lower()
        if (
            status_code in (401, 403)
            or "authentication" in error_name
            or "unauthenticated" in error_name
            or (
                status_code == 400
                and ("api key" in detail or "api_key" in detail or "unauth" in detail)
            )
        ):
            return ProviderAuthenticationError("Gemini authentication failed.")
        if (
            status_code == 429
            or "ratelimit" in error_name
            or "resourceexhausted" in error_name
            or "quota" in detail
            or "resource_exhausted" in detail
        ):
            return ProviderRateLimitError(
                "Gemini rate or quota limit was reached.",
                retry_after_seconds=GeminiProvider._retry_after_seconds(error),
            )
        if (
            status_code == 404
            or "notfound" in error_name
            or (
                status_code == 400
                and "model" in detail
                and ("not found" in detail or "unsupported" in detail)
            )
        ):
            return UnsupportedModelError("The configured Gemini model was not found.")
        if status_code in (400, 422) or "badrequest" in error_name:
            return InvalidProviderRequestError("Gemini rejected the request as invalid.")
        if (
            status_code in (408, 504)
            or "timeout" in error_name
            or isinstance(error, TimeoutError)
        ):
            return ProviderTimeoutError("The Gemini request timed out.")
        if (
            "connection" in error_name
            or "connect" in error_name
            or "network" in error_name
            or isinstance(error, OSError)
        ):
            return ProviderNetworkError("The Gemini request failed due to a network error.")
        if status_code in (500, 502, 503, 529):
            return ProviderTemporaryError(
                f"Gemini returned a temporary server error (HTTP {status_code})."
            )
        if status_code is not None:
            return ProviderExecutionError(
                f"Gemini request failed with HTTP status {status_code}."
            )
        return ProviderExecutionError("Gemini request failed.")

    @staticmethod
    def _retry_after_seconds(error: Exception) -> float | None:
        value = getattr(error, "retry_after_seconds", None)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return max(0.0, float(value))

        headers = getattr(error, "headers", None)
        if headers is None:
            headers = getattr(getattr(error, "response", None), "headers", None)
        if not isinstance(headers, Mapping):
            return None
        retry_after = headers.get("Retry-After") or headers.get("retry-after")
        if not isinstance(retry_after, str):
            return None
        try:
            return max(0.0, float(retry_after))
        except ValueError:
            try:
                retry_at = parsedate_to_datetime(retry_after)
            except (TypeError, ValueError, OverflowError):
                return None
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            return max(
                0.0,
                (retry_at - datetime.now(timezone.utc)).total_seconds(),
            )

    @staticmethod
    def _is_retryable(error: ProviderExecutionError) -> bool:
        return isinstance(
            error,
            (
                ProviderRateLimitError,
                ProviderTimeoutError,
                ProviderNetworkError,
                ProviderTemporaryError,
            ),
        )

    @staticmethod
    def _emit_event(
        event_callback: Callable[[Mapping[str, Any]], None] | None,
        event: Mapping[str, Any],
    ) -> None:
        if event_callback is None:
            return
        try:
            event_callback(event)
        except Exception as exc:
            logger.warning(
                "Gemini request observer failed",
                extra={"observer_error_type": type(exc).__name__},
            )

    @staticmethod
    def _log_diagnostic(
        message: str,
        diagnostics: Mapping[str, Any],
        *,
        error_category: str | None = None,
    ) -> None:
        logger.info(
            message,
            extra={
                "provider_name": diagnostics["provider"],
                "model_name": diagnostics["model"],
                "request_id": diagnostics["request_id"],
                "request_status": diagnostics["status"],
                "attempt_number": diagnostics["attempt_number"],
                "maximum_attempts": diagnostics["maximum_attempts"],
                "elapsed_seconds": diagnostics["elapsed_seconds"],
                "retry_occurred": diagnostics["retry_occurred"],
                "error_category": error_category,
            },
        )

    def execute_with_events(
        self,
        request: LLMRequest,
        event_callback: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> LLMResponse:
        return self._generate(request, event_callback)

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Send a normalized request and return a normalized Gemini response."""
        return self._generate(request, None)

    def _generate(
        self,
        request: LLMRequest,
        event_callback: Callable[[Mapping[str, Any]], None] | None,
    ) -> LLMResponse:
        if not isinstance(request, LLMRequest):
            raise InvalidProviderRequestError("GeminiProvider requires an LLMRequest.")
        if not request.user_prompt.strip():
            raise InvalidProviderRequestError("The Gemini user prompt must not be empty.")

        prompt = request.user_prompt
        if request.context:
            try:
                context_json = json.dumps(
                    request.context,
                    ensure_ascii=False,
                    allow_nan=False,
                    sort_keys=True,
                )
            except (TypeError, ValueError) as exc:
                raise InvalidProviderRequestError(
                    "The structured request context must be JSON-serializable."
                ) from exc
            prompt = f"{prompt}\n\nStructured context (JSON):\n{context_json}"

        maximum_attempts = self._settings.max_retries + 1
        request_id = str(uuid4())
        started_monotonic = time.monotonic()
        deadline = started_monotonic + self._settings.total_request_timeout
        started_at = (
            datetime.now(timezone.utc)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z")
        )
        diagnostics: dict[str, Any] = {
            "provider": self.provider_identifier,
            "model": self.model_identifier,
            "request_id": request_id,
            "started_at": started_at,
            "ended_at": None,
            "elapsed_seconds": 0.0,
            "attempt_number": 0,
            "maximum_attempts": maximum_attempts,
            "retry_occurred": False,
            "retry_scheduled": False,
            "error_category": None,
            "status": "running",
        }

        def finish_diagnostics(
            status: str,
            *,
            error_category: str | None = None,
        ) -> dict[str, Any]:
            diagnostics.update({
                "status": status,
                "ended_at": (
                    datetime.now(timezone.utc)
                    .isoformat(timespec="milliseconds")
                    .replace("+00:00", "Z")
                ),
                "elapsed_seconds": round(time.monotonic() - started_monotonic, 3),
                "error_category": error_category,
            })
            return dict(diagnostics)

        self._log_diagnostic("Gemini request started", diagnostics)
        self._emit_event(
            event_callback,
            {
                "event": "request_started",
                "request_id": request_id,
                "attempt_number": 0,
                "maximum_attempts": maximum_attempts,
                "elapsed_seconds": 0.0,
            },
        )
        if request.system_instructions is not None:
            system_instruction = request.system_instructions
        else:
            system_instruction = None
        response_format = self._response_format(request.response_format)
        previous_error: Exception | None = None
        response: Any = None
        for attempt in range(1, maximum_attempts + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0 or (
                attempt > 1
                and remaining < min(
                    _MINIMUM_RETRY_ATTEMPT_BUDGET_SECONDS,
                    self._settings.timeout_seconds,
                )
            ):
                diagnostics = finish_diagnostics(
                    "timed_out",
                    error_category="timeout",
                )
                timeout_error = ProviderTimeoutError(
                    "Gemini request exceeded the total request time budget.",
                    diagnostics=diagnostics,
                )
                self._log_diagnostic(
                    "Gemini request timed out",
                    diagnostics,
                    error_category="timeout",
                )
                raise timeout_error from previous_error

            diagnostics["attempt_number"] = attempt
            diagnostics["retry_occurred"] = attempt > 1
            diagnostics["elapsed_seconds"] = round(
                time.monotonic() - started_monotonic,
                3,
            )
            self._log_diagnostic("Gemini request attempt started", diagnostics)
            self._emit_event(
                event_callback,
                {
                    "event": "attempt_started",
                    "request_id": request_id,
                    "attempt_number": attempt,
                    "maximum_attempts": maximum_attempts,
                    "elapsed_seconds": diagnostics["elapsed_seconds"],
                },
            )
            arguments: dict[str, Any] = {
                "model": self.model_identifier,
                "input": prompt,
                "store": False,
                "timeout": round(min(self._settings.timeout_seconds, remaining), 3),
            }
            if system_instruction is not None:
                arguments["system_instruction"] = system_instruction
            if response_format is not None:
                arguments["response_format"] = response_format
                arguments["response_mime_type"] = (
                    request.response_mime_type
                    or response_format.get("mime_type")
                    or "application/json"
                )

            try:
                response = self._client.interactions.create(**arguments)
                if time.monotonic() > deadline:
                    diagnostics = finish_diagnostics(
                        "timed_out",
                        error_category="timeout",
                    )
                    timeout_error = ProviderTimeoutError(
                        "Gemini request exceeded the total request time budget.",
                        diagnostics=diagnostics,
                    )
                    self._log_diagnostic(
                        "Gemini request timed out",
                        diagnostics,
                        error_category="timeout",
                    )
                    raise timeout_error
                break
            except ProviderTimeoutError as exc:
                diagnostics = finish_diagnostics(
                    "timed_out",
                    error_category="ProviderTimeoutError",
                )
                exc.diagnostics = diagnostics
                self._log_diagnostic(
                    "Gemini request timed out",
                    diagnostics,
                    error_category="ProviderTimeoutError",
                )
                raise
            except Exception as exc:
                previous_error = exc
                translated = self._translate_error(exc)
                error_category = type(translated).__name__
                retryable = (
                    self._is_retryable(translated)
                    and attempt < maximum_attempts
                )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    diagnostics = finish_diagnostics(
                        "timed_out",
                        error_category=error_category,
                    )
                    timeout_error = ProviderTimeoutError(
                        "Gemini request exceeded the total request time budget.",
                        diagnostics=diagnostics,
                    )
                    self._log_diagnostic(
                        "Gemini request timed out",
                        diagnostics,
                        error_category=error_category,
                    )
                    raise timeout_error from exc
                if not retryable:
                    final_status = (
                        "timed_out"
                        if isinstance(translated, ProviderTimeoutError)
                        else "rate_limited"
                        if isinstance(translated, ProviderRateLimitError)
                        else "failed"
                    )
                    diagnostics = finish_diagnostics(
                        final_status,
                        error_category=error_category,
                    )
                    translated.diagnostics = diagnostics
                    self._log_diagnostic(
                        "Gemini request failed",
                        diagnostics,
                        error_category=error_category,
                    )
                    raise translated from exc

                retry_after = getattr(translated, "retry_after_seconds", None)
                delay = (
                    retry_after
                    if isinstance(retry_after, (int, float))
                    and not isinstance(retry_after, bool)
                    else min(0.5 * (2 ** (attempt - 1)), 5.0)
                )
                minimum_retry_budget = min(
                    _MINIMUM_RETRY_ATTEMPT_BUDGET_SECONDS,
                    self._settings.timeout_seconds,
                )
                if delay + minimum_retry_budget >= remaining:
                    diagnostics = finish_diagnostics(
                        (
                            "rate_limited"
                            if isinstance(translated, ProviderRateLimitError)
                            else "failed"
                        ),
                        error_category=error_category,
                    )
                    translated.diagnostics = diagnostics
                    self._log_diagnostic(
                        "Gemini retry skipped because its delay exceeds the remaining budget",
                        diagnostics,
                        error_category=error_category,
                    )
                    raise translated from exc

                diagnostics["retry_scheduled"] = True
                diagnostics["elapsed_seconds"] = round(
                    time.monotonic() - started_monotonic,
                    3,
                )
                self._log_diagnostic(
                    "Gemini request retry scheduled",
                    diagnostics,
                    error_category=error_category,
                )
                self._emit_event(
                    event_callback,
                    {
                        "event": "retry_scheduled",
                        "request_id": request_id,
                        "next_attempt": attempt + 1,
                        "maximum_attempts": maximum_attempts,
                        "elapsed_seconds": diagnostics["elapsed_seconds"],
                        "retry_delay_seconds": round(float(delay), 3),
                        "error_category": error_category,
                    },
                )
                time.sleep(delay)

        diagnostics = finish_diagnostics("completed")
        self._log_diagnostic("Gemini request completed", diagnostics)

        text = getattr(response, "output_text", None)
        if not isinstance(text, str) or not text.strip():
            response_error = InvalidProviderResponseError(
                "Gemini returned an empty or unusable text response.",
            )
            response_error.diagnostics = diagnostics
            raise response_error

        provider_request_id = getattr(response, "id", None)
        return LLMResponse(
            text=text,
            provider_identifier=self.provider_identifier,
            model_identifier=self.model_identifier,
            usage=self._usage(response),
            metadata={
                "stored_remotely": False,
                "request_id": (
                    provider_request_id
                    if isinstance(provider_request_id, str)
                    else request_id
                ),
                "request_diagnostics": diagnostics,
            },
        )
