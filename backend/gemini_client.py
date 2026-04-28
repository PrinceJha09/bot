import os

from dotenv import load_dotenv


load_dotenv()

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
_gemini_key = os.getenv("GEMINI_KEY")
_backend_name = None
_backend = None


if _gemini_key:
    try:
        from google import genai as modern_genai

        _backend_name = "google-genai"
        _backend = modern_genai.Client(api_key=_gemini_key)
    except Exception:
        try:
            import google.generativeai as legacy_genai

            legacy_genai.configure(api_key=_gemini_key)
            _backend_name = "google-generativeai"
            _backend = legacy_genai
        except Exception:
            _backend_name = None
            _backend = None


def gemini_backend_name():
    return _backend_name


def gemini_available():
    return bool(_backend and _gemini_key)


def _extract_legacy_text(response):
    text = getattr(response, "text", "")
    if text:
        return text.strip()

    parts = []
    for candidate in getattr(response, "candidates", []) or []:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", []) or []:
            part_text = getattr(part, "text", "")
            if part_text:
                parts.append(part_text)
    return "\n".join(parts).strip()


def generate_gemini_text(prompt, model=DEFAULT_GEMINI_MODEL):
    if not gemini_available():
        raise RuntimeError("Gemini client is not available. Check GEMINI_KEY and installed package.")

    if _backend_name == "google-genai":
        response = _backend.models.generate_content(
            model=model,
            contents=prompt,
        )
        return (getattr(response, "text", "") or "").strip()

    response = _backend.GenerativeModel(model).generate_content(prompt)
    return _extract_legacy_text(response)
