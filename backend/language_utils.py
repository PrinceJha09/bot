from google import genai
import os

client = genai.Client(api_key=os.getenv("GEMINI_KEY"))

def enforce_language(user_question, answer):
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

    res = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return res.text.strip()
