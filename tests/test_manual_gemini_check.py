"""Collection safety tests for the manual Gemini provider check."""

import manual_gemini_model_check as manual_check


def test_manual_gemini_module_is_importable_without_credentials(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    assert callable(manual_check.run_manual_check)
    assert not hasattr(manual_check, "client")
