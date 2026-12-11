"""Normalized request and response contracts for LLM providers."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class LLMRequest(BaseModel):
    """Vendor-independent input sent to an LLM provider."""

    model_config = ConfigDict(extra="forbid")

    system_instructions: str | None = None
    user_prompt: str = Field(..., min_length=1)
    context: dict[str, Any] = Field(default_factory=dict)
    response_format: dict[str, Any] | str | None = None
    response_mime_type: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _accept_common_aliases(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        normalized = dict(value)
        if "user_prompt" not in normalized:
            for alias in ("prompt", "user_prompt_text"):
                if alias in normalized:
                    normalized["user_prompt"] = normalized.pop(alias)
                    break
        if "system_instructions" not in normalized:
            for alias in ("system_prompt", "system_instruction"):
                if alias in normalized:
                    normalized["system_instructions"] = normalized.pop(alias)
                    break
        if "context" not in normalized:
            for alias in ("structured_context", "request_context"):
                if alias in normalized:
                    normalized["context"] = normalized.pop(alias)
                    break
        return normalized

    @property
    def prompt(self) -> str:
        return self.user_prompt

    @property
    def structured_context(self) -> dict[str, Any]:
        return self.context


class LLMTokenUsage(BaseModel):
    """Optional normalized token usage metadata."""

    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)


class LLMResponse(BaseModel):
    """Vendor-independent output returned by an LLM provider."""

    model_config = ConfigDict(extra="forbid")

    text: str
    provider_identifier: str = Field(..., min_length=1)
    model_identifier: str = Field(..., min_length=1)
    usage: LLMTokenUsage | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _accept_provider_aliases(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        normalized = dict(value)
        if "provider_identifier" not in normalized:
            for alias in ("provider", "provider_id"):
                if alias in normalized:
                    normalized["provider_identifier"] = normalized.pop(alias)
                    break
        if "model_identifier" not in normalized:
            for alias in ("model", "model_id"):
                if alias in normalized:
                    normalized["model_identifier"] = normalized.pop(alias)
                    break
        return normalized

    @property
    def provider(self) -> str:
        return self.provider_identifier

    @property
    def model(self) -> str:
        return self.model_identifier

    @property
    def provider_id(self) -> str:
        return self.provider_identifier

    @property
    def model_id(self) -> str:
        return self.model_identifier

    @property
    def token_usage(self) -> LLMTokenUsage | None:
        return self.usage