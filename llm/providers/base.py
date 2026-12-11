"""Abstract provider interface for the LLM infrastructure."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from typing import Any

from llm.contracts import LLMRequest, LLMResponse


class LLMProvider(ABC):
    """Common interface implemented by every LLM provider."""

    @property
    @abstractmethod
    def provider_identifier(self) -> str:
        """Stable provider identifier."""
        raise NotImplementedError

    @property
    @abstractmethod
    def model_identifier(self) -> str:
        """Model identifier used for provider requests."""
        raise NotImplementedError

    @abstractmethod
    def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate a normalized response for a vendor-independent request."""
        raise NotImplementedError

    def execute(self, request: LLMRequest) -> LLMResponse:
        """Execute a provider request through the common provider contract."""
        return self.generate(request)

    def execute_with_events(
        self,
        request: LLMRequest,
        event_callback: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> LLMResponse:
        """Execute a request, optionally reporting provider-level progress events."""
        del event_callback
        return self.execute(request)