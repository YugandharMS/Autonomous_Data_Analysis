"""Explicit manual check for a configured Gemini model.

This module intentionally performs no network work on import.
Run it only when GEMINI_API_KEY and GEMINI_MODEL are explicitly configured.
"""

from __future__ import annotations

import os

from google import genai


def run_manual_check() -> int:
    api_key = os.environ.get("GEMINI_API_KEY")
    model = os.environ.get("GEMINI_MODEL")
    if not api_key or not model:
        raise RuntimeError(
            "Set GEMINI_API_KEY and GEMINI_MODEL before running this manual check."
        )

    client = genai.Client(api_key=api_key)
    try:
        response = client.interactions.create(
            model=model,
            input="Reply with exactly: Gemini connection successful.",
            store=False,
        )
    except Exception as exc:
        print("Gemini request failed.")
        print("Error type:", type(exc).__name__)
        return 1

    print("Gemini request succeeded.")
    print("Model:", model)
    print("Response received.")
    for item in getattr(response, "outputs", []) or []:
        if getattr(item, "type", None) == "text":
            print(getattr(item, "text", ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(run_manual_check())
