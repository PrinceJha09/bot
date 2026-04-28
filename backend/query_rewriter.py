import re
import json

from gemini_client import DEFAULT_GEMINI_MODEL, generate_gemini_text, gemini_available

GEMINI_MODEL = DEFAULT_GEMINI_MODEL
INTENT_LABELS = {
    "PROF",
    "COMPARE_PROF",
    "NOTICE",
    "ACAD_PROGRAM",
    "SYLLABUS",
    "DEPARTMENT",
    "GENERAL",
    "SUBJECT",
    "AUTO",
}
SEARCH_SCOPES = {
    "FACULTY",
    "DEPARTMENT",
    "GENERAL",
    "SYLLABUS",
    "ACADEMIC_PROGRAM",
    "NOTICE",
    "AUTO",
}


def _history_text(history):
    lines = []
    for item in (history or [])[-4:]:
        role = (item.get("role") or "").strip() or "user"
        text = (item.get("text") or item.get("msg") or "").strip()
        if text:
            lines.append(f"{role}: {text}")
    return "\n".join(lines)


def _clean_rewritten_query(original_question, rewritten_text):
    candidate = (rewritten_text or "").strip().strip("`")
    if not candidate:
        return original_question

    lines = [line.strip() for line in candidate.splitlines() if line.strip()]
    if lines:
        candidate = lines[0]

    candidate = re.sub(
        r"^(rewritten query|reframed query|query|question)\s*:\s*",
        "",
        candidate,
        flags=re.IGNORECASE,
    )
    candidate = candidate.strip(" \"'")
    candidate = re.sub(r"\s+", " ", candidate).strip()
    return candidate or original_question


def _extract_json_payload(raw_text):
    text = (raw_text or "").strip()
    if not text:
        return {}

    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return {}
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return {}


def _clean_intent_label(value):
    label = (value or "").strip().upper()
    return label if label in INTENT_LABELS else "AUTO"


def _clean_search_scope(value):
    scope = (value or "").strip().upper()
    return scope if scope in SEARCH_SCOPES else "AUTO"


def _clean_subject_terms(value):
    cleaned = []
    for item in value or []:
        term = re.sub(r"\s+", " ", str(item or "").strip())
        if term and term.lower() not in {seen.lower() for seen in cleaned}:
            cleaned.append(term)
    return cleaned


def _clean_match_mode(value):
    mode = (value or "").strip().lower()
    return mode if mode in {"all", "any"} else "any"


def rewrite_query_for_retrieval(question, history=None):
    original_question = (question or "").strip()
    if not original_question:
        return {
            "reframed_question": "",
            "intent_label": "AUTO",
            "search_scope": "AUTO",
            "subject_terms": [],
            "match_mode": "any",
            "used_llm": False,
            "model": None,
            "error": None,
        }

    if not gemini_available():
        return {
            "reframed_question": original_question,
            "intent_label": "AUTO",
            "search_scope": "AUTO",
            "subject_terms": [],
            "match_mode": "any",
            "used_llm": False,
            "model": None,
            "error": "gemini_unavailable",
        }

    history_text = _history_text(history)
    prompt = f"""
You are an intent and query-understanding layer for an NIT Patna assistant.

Recent conversation:
{history_text or "(none)"}

User query:
{original_question}

Rules:
- Understand what the user is trying to ask.
- Correct spelling, grammar, and word order.
- Keep the meaning unchanged.
- Preserve names, departments, course codes, and abbreviations like ML, AI, CSE, ECE, B.Tech, M.Tech, MCA, PhD.
- Expand shorthand only when it helps retrieval.
- If a terse query mentions a program/branch and semester like "btech aids 3rd sem" or "mtech cs 3 sem",
  rewrite it as an explicit syllabus/course-structure question for that semester.
- If a terse query names a faculty/profile attribute like mail, phone, research interest, publications, or designation,
  rewrite it as an explicit question asking for that attribute.
- Treat "sir", "madam", "prof", "dr", initials, and short name-like tokens near profile attributes as faculty clues.
- Do not reinterpret shorthand publication words such as "jrnl", "jrnls", "journals", "papers", or "pubs" as upcoming events.
- Example: "upr sir 2025 jrnls" means "What are UPR sir's journal papers in 2025?", not upcoming journals.
- Use recent conversation only if it clearly resolves a pronoun or omitted subject.
- Do not answer the question.
- Do not add facts.
- Detect the main intent label using exactly one of:
  PROF, COMPARE_PROF, NOTICE, ACAD_PROGRAM, SYLLABUS, DEPARTMENT, GENERAL, SUBJECT, AUTO
- Detect the search scope using exactly one of:
  FACULTY, DEPARTMENT, GENERAL, SYLLABUS, ACADEMIC_PROGRAM, NOTICE, AUTO
- `PROF` is for professor/faculty profile questions about a specific professor.
- `COMPARE_PROF` is for comparison between professors.
- `SUBJECT` is for who-teaches / subject-area / research-area style queries like "which prof teaches AI and ML".
- `SYLLABUS` is for semester syllabus / course structure / curriculum detail queries.
- `ACAD_PROGRAM` is for programs offered / degree structure / admission-route-to-program queries.
- `DEPARTMENT` is for department page content like about, mission, labs, PO, projects, journals.
- `GENERAL` is for institute-wide/general college facilities and services like hostel, mess, library,
  computer center, health/medical facilities, sports facilities, bank, incubation center, women cell,
  SC/ST cell, EMU, ESU, student resources, clubs/societies, anti-ragging, student activity center,
  scholarship, NSS, E-Cell, Unnat Bharat, student exchange, ID-card, and the NIT Patna Facilities
  or Student sections.
- `NOTICE` is for notice/announcement/circular style questions.
- For subject-style questions, also extract the core subject/filter terms in `subject_terms`.
- If the query asks for all/both of multiple areas, set `match_mode` to `all`; otherwise use `any`.
- Return strict JSON only with keys:
  `reframed_question`, `intent_label`, `search_scope`, `subject_terms`, `match_mode`.

Examples:
{{"reframed_question":"Whose research interest is ML?","intent_label":"SUBJECT","search_scope":"FACULTY","subject_terms":["ML"],"match_mode":"any"}}
{{"reframed_question":"What is the B.Tech CSE 3rd semester syllabus?","intent_label":"SYLLABUS","search_scope":"SYLLABUS","subject_terms":[],"match_mode":"any"}}
{{"reframed_question":"What is the M.Tech CSE 3rd semester syllabus?","intent_label":"SYLLABUS","search_scope":"SYLLABUS","subject_terms":[],"match_mode":"any"}}
{{"reframed_question":"What is the B.Tech AI&DS 3rd semester syllabus?","intent_label":"SYLLABUS","search_scope":"SYLLABUS","subject_terms":[],"match_mode":"any"}}
{{"reframed_question":"What is Dr. Singh's email ID?","intent_label":"PROF","search_scope":"FACULTY","subject_terms":[],"match_mode":"any"}}
{{"reframed_question":"Which professor teaches both AI and ML?","intent_label":"SUBJECT","search_scope":"FACULTY","subject_terms":["AI","ML"],"match_mode":"all"}}
{{"reframed_question":"What hostel and mess facilities are available at NIT Patna?","intent_label":"GENERAL","search_scope":"GENERAL","subject_terms":[],"match_mode":"any"}}
{{"reframed_question":"What library facilities are available at NIT Patna?","intent_label":"GENERAL","search_scope":"GENERAL","subject_terms":[],"match_mode":"any"}}
{{"reframed_question":"What clubs and societies are available for students at NIT Patna?","intent_label":"GENERAL","search_scope":"GENERAL","subject_terms":[],"match_mode":"any"}}
{{"reframed_question":"What anti-ragging resources are available for students at NIT Patna?","intent_label":"GENERAL","search_scope":"GENERAL","subject_terms":[],"match_mode":"any"}}
"""

    print("\nQUERY REWRITE DEBUG")
    print("ORIGINAL QUESTION:", original_question)
    print("HISTORY FOR REWRITE:")
    print(history_text or "(empty)")

    try:
        raw_response = generate_gemini_text(prompt, model=GEMINI_MODEL)
        payload = _extract_json_payload(raw_response)
        reframed_question = _clean_rewritten_query(
            original_question,
            payload.get("reframed_question") or raw_response,
        )
        intent_label = _clean_intent_label(payload.get("intent_label"))
        search_scope = _clean_search_scope(payload.get("search_scope"))
        subject_terms = _clean_subject_terms(payload.get("subject_terms"))
        match_mode = _clean_match_mode(payload.get("match_mode"))
        print("REFRAMED QUESTION:", reframed_question)
        print("INTENT LABEL:", intent_label)
        print("SEARCH SCOPE:", search_scope)
        print("SUBJECT TERMS:", subject_terms)
        print("MATCH MODE:", match_mode)
        return {
            "reframed_question": reframed_question,
            "intent_label": intent_label,
            "search_scope": search_scope,
            "subject_terms": subject_terms,
            "match_mode": match_mode,
            "used_llm": True,
            "model": GEMINI_MODEL,
            "error": None,
        }
    except Exception as exc:
        print("QUERY REWRITE FAILED:", exc)
        return {
            "reframed_question": original_question,
            "intent_label": "AUTO",
            "search_scope": "AUTO",
            "subject_terms": [],
            "match_mode": "any",
            "used_llm": False,
            "model": GEMINI_MODEL,
            "error": str(exc),
        }
