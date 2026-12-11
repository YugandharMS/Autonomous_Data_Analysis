
import os
from google import genai

api_key = os.environ.get("GEMINI_API_KEY")
model = os.environ.get("GEMINI_MODEL")

if not api_key or not model:
    raise RuntimeError(
        "Set GEMINI_API_KEY and GEMINI_MODEL first."
    )

client = genai.Client(api_key=api_key)

try:
    response = client.interactions.create(
        model=model,
        input="Reply with exactly: Gemini connection successful.",
        store=False,
    )

    print("Gemini request succeeded.")
    print("Model:", model)
    print("Response received.")

    # Print only the response text, not request headers or credentials.
    for item in getattr(response, "outputs", []) or []:
        if getattr(item, "type", None) == "text":
            print(getattr(item, "text", ""))

except Exception as exc:
    print("Gemini request failed.")
    print("Error type:", type(exc).__name__)
    print("Error:", str(exc))
