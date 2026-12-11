"""Environment-driven configuration for the LLM infrastructure."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from os import environ
from pathlib import Path
from typing import Mapping

SUPPORTED_LLM_PROVIDERS = frozenset({"mock", "openai", "gemini"})


@dataclass(frozen=True)
class LLMSettings:
    """Validated provider-independent LLM settings."""

    provider: str = "mock"
    timeout_seconds: float = 30.0
    max_retries: int = 2
    openai_api_key: str | None = None
    openai_model: str | None = None
    gemini_api_key: str | None = None
    gemini_model: str | None = None
    total_request_timeout_seconds: float | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "LLMSettings":
        """Load and validate settings from environment variables."""
        return load_llm_settings(env)

    @property
    def timeout(self) -> float:
        return self.timeout_seconds

    @property
    def total_request_timeout(self) -> float:
        return (
            self.total_request_timeout_seconds
            if self.total_request_timeout_seconds is not None
            else self.timeout_seconds
        )

    @property
    def retry_count(self) -> int:
        return self.max_retries

    @property
    def active_model(self) -> str:
        if self.provider == "openai":
            return self.openai_model or ""
        if self.provider == "gemini":
            return self.gemini_model or ""
        return "mock-model-v1"

    @property
    def active_api_key(self) -> str | None:
        if self.provider == "openai":
            return self.openai_api_key
        if self.provider == "gemini":
            return self.gemini_api_key
        return None


LlmSettings = LLMSettings


def _parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        values[key] = value
    return values


def _positive_float(value: str, name: str) -> float:
    from llm.exceptions import LLMConfigurationError

    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise LLMConfigurationError(f"{name} must be a positive number.") from exc
    if not isfinite(parsed) or parsed <= 0:
        raise LLMConfigurationError(f"{name} must be greater than zero.")
    return parsed


def _non_negative_int(value: str, name: str) -> int:
    from llm.exceptions import LLMConfigurationError

    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise LLMConfigurationError(f"{name} must be a non-negative integer.") from exc
    if parsed < 0:
        raise LLMConfigurationError(f"{name} must be a non-negative integer.")
    return parsed


def load_llm_settings(env: Mapping[str, str] | None = None) -> LLMSettings:
    """Load and validate LLM settings from an explicit mapping or process environment."""
    from llm.exceptions import LLMConfigurationError

    if env is not None:
        values = dict(env)
    else:
        project_root = Path(__file__).resolve().parents[1]
        file_values = _parse_env_file(project_root / ".env")
        values = file_values
        values.update({key: value for key, value in environ.items() if value is not None})

    provider = str(values.get("LLM_PROVIDER", "mock")).strip().lower()
    if provider not in SUPPORTED_LLM_PROVIDERS:
        supported = ", ".join(sorted(SUPPORTED_LLM_PROVIDERS))
        raise LLMConfigurationError(
            f"Unsupported LLM_PROVIDER '{provider}'. Supported providers: {supported}. "
            "Provider adapters must be registered separately."
        )

    timeout = _positive_float(
        str(values.get("LLM_TIMEOUT_SECONDS", "30")),
        "LLM_TIMEOUT_SECONDS",
    )
    total_request_timeout = _positive_float(
        str(values.get("LLM_TOTAL_REQUEST_TIMEOUT_SECONDS", timeout)),
        "LLM_TOTAL_REQUEST_TIMEOUT_SECONDS",
    )
    retries = _non_negative_int(
        str(values.get("LLM_MAX_RETRIES", "2")),
        "LLM_MAX_RETRIES",
    )

    openai_api_key = str(values.get("OPENAI_API_KEY", "")).strip() or None
    openai_model = str(values.get("OPENAI_MODEL", "")).strip() or None
    gemini_api_key = str(values.get("GEMINI_API_KEY", "")).strip() or None
    gemini_model = str(values.get("GEMINI_MODEL", "")).strip() or None

    if provider == "openai":
        if openai_api_key is None:
            raise LLMConfigurationError("OPENAI_API_KEY is required when LLM_PROVIDER=openai.")
        if openai_model is None:
            raise LLMConfigurationError("OPENAI_MODEL is required when LLM_PROVIDER=openai.")
    if provider == "gemini":
        if gemini_api_key is None:
            raise LLMConfigurationError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini.")
        if gemini_model is None:
            raise LLMConfigurationError("GEMINI_MODEL is required when LLM_PROVIDER=gemini.")

    return LLMSettings(
        provider=provider,
        timeout_seconds=timeout,
        total_request_timeout_seconds=total_request_timeout,
        max_retries=retries,
        openai_api_key=openai_api_key,
        openai_model=openai_model,
        gemini_api_key=gemini_api_key,
        gemini_model=gemini_model,
    )


def get_llm_settings() -> LLMSettings:
    """Load validated settings from the environment."""
    return load_llm_settings()


load_settings = load_llm_settings
get_settings = get_llm_settings