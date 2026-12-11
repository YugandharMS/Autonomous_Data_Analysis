"""Exceptions for the provider-independent LLM foundation."""


class LLMError(RuntimeError):
    """Base exception for LLM infrastructure failures."""


class LLMConfigurationError(LLMError):
    """Raised when LLM environment configuration is invalid or incomplete."""


class UnsupportedProviderError(LLMError):
    """Raised when no provider implementation is registered for a provider."""


class ProviderExecutionError(LLMError):
    """Raised when a provider cannot execute a valid request."""

    def __init__(
        self,
        message: str,
        *,
        diagnostics: dict[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics or {}


class ProviderAuthenticationError(ProviderExecutionError):
    """Raised when provider authentication fails."""


class ProviderRateLimitError(ProviderExecutionError):
    """Raised when a provider rejects a request due to rate or quota limits."""

    def __init__(
        self,
        message: str,
        *,
        retry_after_seconds: float | None = None,
        diagnostics: dict[str, object] | None = None,
    ) -> None:
        super().__init__(message, diagnostics=diagnostics)
        self.retry_after_seconds = retry_after_seconds


class ProviderTimeoutError(ProviderExecutionError):
    """Raised when a provider request times out."""


class ProviderNetworkError(ProviderExecutionError):
    """Raised when a provider request fails due to a network problem."""


class ProviderTemporaryError(ProviderExecutionError):
    """Raised when a provider returns a transient server-side failure."""


class UnsupportedModelError(ProviderExecutionError):
    """Raised when the configured model is not available."""


class InvalidProviderRequestError(ProviderExecutionError):
    """Raised when the provider rejects a request as invalid."""


class InvalidProviderResponseError(LLMError):
    """Raised when a provider returns a response that violates the normalized contract."""


ConfigurationError = LLMConfigurationError


class LLMContextError(LLMError):
    """Raised when interpretation context construction fails."""


class InvalidContextInputError(LLMContextError):
    """Raised when a context input is not a valid ProfilingReport."""


class InvalidContextOptionsError(LLMContextError):
    """Raised when context-building limits or options are invalid."""


class ContextSerializationError(LLMContextError):
    """Raised when a constructed context cannot be serialized as JSON."""


class InterpretationError(LLMError):
    """Base exception for interpretation-pipeline failures."""


class InvalidInterpretationResponseError(InterpretationError):
    """Raised when a provider response is not valid interpretation JSON."""


class InterpretationSchemaValidationError(
    InvalidInterpretationResponseError
):
    """Raised when interpretation JSON does not match the application schema."""


class UnsupportedEvidenceReferenceError(
    InterpretationSchemaValidationError
):
    """Raised when interpretation output references an object absent from context."""


class InterpretationServiceError(InterpretationError):
    """Raised when the interpretation workflow cannot complete."""