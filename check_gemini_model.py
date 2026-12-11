
import os
from google import genai

api_key = os.environ.get("GEMINI_API_KEY")

if not api_key:
    raise RuntimeError(
        "GEMINI_API_KEY is not available in this terminal session."
    )

client = genai.Client(api_key=api_key)

print("\nModels returned by your Gemini API key:\n")

try:
    for model in client.models.list():
        print("Model:", model.name)
        print("Display name:", getattr(model, "display_name", None))
        print(
            "Supported actions:",
            getattr(model, "supported_actions", None)
        )
        print("-" * 55)

except Exception as exc:
    print("Could not list models.")
    print("Error type:", type(exc).__name__)
    print("Check API key, project access and API configuration.")
