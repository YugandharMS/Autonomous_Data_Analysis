"""Provider registration and construction."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from config.llm_settings import LLMSettings, load_llm_settings
from llm.exceptions import UnsupportedProviderError
from llm.providers.base import LLMProvider
from llm.providers.gemini import GeminiProvider
from llm.providers.mock import MockLLMProvider


ProviderConstructor = Callable[[LLMSettings], LLMProvider]

PROVIDER_REGISTRY: dict[str, ProviderConstructor] = {
    "mock": lambda _settings: MockLLMProvider(),
    "gemini": GeminiProvider,
}


def register_provider(name: str, constructor: ProviderConstructor) -> None:
    """Register a provider constructor for future provider implementations."""
    normalized = name.strip().lower()
    if not normalized:
        raise ValueError("Provider name must be non-empty.")
    PROVIDER_REGISTRY[normalized] = constructor


def create_llm_provider(settings: LLMSettings | None = None) -> LLMProvider:
    """Create the configured provider or raise a clear provider error."""
    active_settings = settings if settings is not None else load_llm_settings()
    constructor = PROVIDER_REGISTRY.get(active_settings.provider)
    if constructor is None:
        raise UnsupportedProviderError(
            f"No provider implementation is registered for '{active_settings.provider}'."
        )
    return constructor(active_settings)


def get_llm_provider(settings: LLMSettings | None = None) -> LLMProvider:
    """Backward-friendly factory alias."""
    return create_llm_provider(settings)


create_provider = create_llm_provider
get_provider = get_llm_provider