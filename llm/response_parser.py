"""Compatibility helpers for parsing interpretation provider text."""

from __future__ import annotations

from llm.response_validator import (
    validate_interpretation_payload,
    validate_provider_response,
    validate_text_response,
)


parse_interpretation_payload = validate_interpretation_payload
parse_provider_response = validate_provider_response
parse_text_response = validate_text_response