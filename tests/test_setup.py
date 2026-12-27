import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from google import genai

from src.config import settings

REQUIRED_KEYS = (
    "GEMINI_API_KEY",
    "TAVILY_API_KEY",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_BASE_URL",
)


def test_env_keys_loaded() -> None:
    """Verify all required configuration keys are present and non-empty."""
    for key in REQUIRED_KEYS:
        value = getattr(settings, key, None)
        assert isinstance(value, str) and value.strip(), f"Missing or empty config key: {key}"
        print(f"{key}: loaded")


def test_gemini_connection() -> None:
    """Make a minimal Gemini API call and verify an OK response."""
    client = genai.Client(api_key=settings.GEMINI_API_KEY)
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents="Reply with OK and nothing else.",
    )
    reply = (response.text or "").strip()
    print(f"Gemini reply: {reply}")
    assert "OK" in reply.upper(), f"Unexpected Gemini response: {reply!r}"


if __name__ == "__main__":
    test_env_keys_loaded()
    test_gemini_connection()
    print("Setup verification passed.")
