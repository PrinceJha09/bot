import re

from gemini_client import DEFAULT_GEMINI_MODEL, generate_gemini_text, gemini_available


def contains_devanagari(text):
    return bool(re.search(r"[\u0900-\u097F]", text or ""))


def is_basic_english_text(text):
    if not text:
        return True
    return all(ord(ch) < 128 for ch in text)


def enforce_language(user_question, answer):
    if not answer:
        return answer

    # Structured English answers like syllabus/course responses do not need an
    # extra Gemini rewrite pass. Skipping here avoids unnecessary latency/stalls.
    if is_basic_english_text(user_question) and is_basic_english_text(answer):
        return answer

    print("\nLANGUAGE ENFORCEMENT DEBUG")
    print("QUESTION:", user_question)
    print("ANSWER BEFORE LANGUAGE MATCH:")
    print(answer)

    prompt = f"""
User question:
{user_question}

Bot answer:
{answer}

Rewrite the bot answer in SAME LANGUAGE as user's question.
If Hindi → Hindi
If English → English
If Hinglish → Hinglish
If mixed → match tone

Do not change meaning.
Return only rewritten answer.
"""
    try:
        if not gemini_available():
            return answer
        rewritten = generate_gemini_text(
            prompt,
            model=DEFAULT_GEMINI_MODEL,
        )
        print("ANSWER AFTER LANGUAGE MATCH:")
        print(rewritten)
        return rewritten
    except Exception as exc:
        print("LANGUAGE ENFORCEMENT FAILED:", exc)
        return answer
