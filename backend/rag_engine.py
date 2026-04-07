import os
import re
import json

import requests
from dotenv import load_dotenv
from google import genai

from prof_detector import detect_professors
from retrieval.department_retriever import retrieve_department_context
from utils.json_search import search_json

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_KEY"))

MAIN_API = "https://admin.nitp.ac.in/api/faculty?type=all"
DETAIL_API = "https://admin.nitp.ac.in/api/faculty?type="

print("Loading main faculty cache...")
try:
    main_cache = requests.get(MAIN_API, timeout=20).json()
except requests.RequestException:
    main_cache = []

detail_cache = {}


def get_detailed(email):
    if email in detail_cache:
        return detail_cache[email]

    url = DETAIL_API + email
    try:
        data = requests.get(url, timeout=20).json()
    except requests.RequestException:
        data = {}

    detail_cache[email] = data
    return data


def resolve_professor_from_history(question, history):
    if not history:
        return question

    lower_q = question.lower()

    if "both" in lower_q or "compare" in lower_q:
        profs = []
        for h in reversed(history):
            text = h.get("text") or h.get("msg", "")
            cands = detect_professors(text)
            if cands:
                name = cands[0]["name"]
                if name not in profs:
                    profs.append(name)
            if len(profs) == 2:
                break

        if len(profs) == 2:
            return question + f" of {profs[0]} and {profs[1]}"

    for h in reversed(history):
        text = h.get("text") or h.get("msg", "")
        cands = detect_professors(text)
        if cands:
            return question + f" about {cands[0]['name']}"

    return question


def retrieve_faculty_context(question, prof):
    email = prof["email"]

    deep_keywords = [
        "journal",
        "journals",
        "publication",
        "paper",
        "research",
        "phd",
    ]
    is_deep_query = any(k in question.lower() for k in deep_keywords)

    main_data = next((f for f in main_cache if f.get("email") == email), {})
    results = search_json(main_data, question)

    if results:
        best_score = results[0]["score"]
        if not is_deep_query and best_score >= 3:
            return [
                {
                    "source": "faculty_api",
                    "text": r["text"],
                    "score": r["score"],
                    "url": f"{DETAIL_API}{email}",
                    "heading": "faculty_data",
                }
                for r in results
            ]

    detailed_data = get_detailed(email)
    results = search_json(detailed_data, question)

    return [
        {
            "source": "faculty_api",
            "text": r["text"],
            "score": r["score"],
            "url": f"{DETAIL_API}{email}",
            "heading": "faculty_data",
        }
        for r in results
    ]


SUBJECT_STOPWORDS = {
    "who", "what", "is", "are", "the", "a", "an", "in", "of", "for", "to",
    "does", "do", "teach", "teaches", "teaching", "course", "courses",
    "subject", "subjects", "about", "please", "tell", "me",
}

SUBJECT_ALIASES = {
    "ml": ["machine learning"],
    "ai": ["artificial intelligence"],
    "dl": ["deep learning"],
    "nlp": ["natural language processing"],
    "iot": ["internet of things"],
    "cv": ["computer vision"],
    "dbms": ["database management systems"],
}


def is_subject_query(question):
    q = question.lower()
    markers = [
        "who teaches",
        "teach",
        "teaches",
        "course",
        "subject",
        "subjects",
        "research interest",
        "research area",
    ]
    return any(m in q for m in markers)


def build_subject_terms(question):
    tokens = re.findall(r"[a-z0-9]+", (question or "").lower())
    terms = [t for t in tokens if t not in SUBJECT_STOPWORDS and len(t) > 1]
    phrases = []
    for t in terms:
        phrases.extend(SUBJECT_ALIASES.get(t, []))
    return terms, phrases


def subject_score(text, terms, phrases):
    hay = (text or "").lower()
    score = 0
    for p in phrases:
        if p in hay:
            score += 4
    for t in terms:
        if t in hay:
            score += 1
    return score


def retrieve_subject_from_main_api(question, top_k=6, min_score=2):
    terms, phrases = build_subject_terms(question)
    if not terms and not phrases:
        return []

    expanded_query = " ".join(terms + phrases)
    scored = []

    for prof in main_cache:
        email = prof.get("email")
        name = prof.get("name")
        if not email or not name:
            continue

        hay = json.dumps(prof, ensure_ascii=False)
        score = subject_score(hay, terms, phrases)
        if score < min_score:
            continue

        snippets = search_json(prof, expanded_query, top_k=2)
        snippet_text = " | ".join(s["text"] for s in snippets) if snippets else ""
        text = f"Professor: {name} | Email: {email}"
        if snippet_text:
            text += f" | Match: {snippet_text}"

        scored.append(
            {
                "source": "faculty_main_api",
                "score": score,
                "text": text,
                "url": f"{DETAIL_API}{email}",
                "heading": "subject_match",
            }
        )

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


def retrieve_subject_from_detailed_api(question, top_k=6, min_score=2):
    terms, phrases = build_subject_terms(question)
    if not terms and not phrases:
        return []

    expanded_query = " ".join(terms + phrases)
    scored = []

    for prof in main_cache:
        email = prof.get("email")
        name = prof.get("name")
        if not email or not name:
            continue

        detailed = get_detailed(email)
        if not detailed:
            continue

        hay = json.dumps(detailed, ensure_ascii=False)
        score = subject_score(hay, terms, phrases)
        if score < min_score:
            continue

        snippets = search_json(detailed, expanded_query, top_k=2)
        snippet_text = " | ".join(s["text"] for s in snippets) if snippets else ""
        text = f"Professor: {name} | Email: {email}"
        if snippet_text:
            text += f" | Match: {snippet_text}"

        scored.append(
            {
                "source": "faculty_detailed_api",
                "score": score,
                "text": text,
                "url": f"{DETAIL_API}{email}",
                "heading": "subject_match",
            }
        )

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


def is_department_question(question):
    q = question.lower()
    keywords = [
        "department",
        "branch",
        "program",
        "programs",
        "academic",
        "curriculum",
        "syllabus",
        "labs",
        "lab",
        "vision",
        "mission",
        "hod",
        "overview",
        "cse",
        "ece",
        "electrical",
        "computer science",
        "civil",
        "mechanical",
        "architecture",
        "mathematics",
        "humanities",
        "mechatronics",
        "btech",
        "mtech",
        "mca",
    ]
    return any(k in q for k in keywords)


def is_syllabus_question(question):
    q = question.lower()
    syllabus_words = [
        "syllabus",
        "semester",
        "course code",
        "credits",
        "l-t-p",
        "ltp",
        "btech",
        "b.tech",
        "undergraduate",
        "mtech",
        "m.tech",
        "mca",
        "dual",
        "integrated",
        "phd",
        "curriculum",
        "course structure",
    ]
    return any(w in q for w in syllabus_words)


SUPPORTED_SYLLABUS_DEPTS = {"CSE", "ECE", "EE", "ME"}


def has_word(text, phrase):
    escaped = re.escape(phrase.lower())
    pattern = r"(?<![a-z0-9])" + escaped + r"(?![a-z0-9])"
    return re.search(pattern, text.lower()) is not None


def detect_requested_department(question):
    q = question.lower()
    mapping = [
        ("MAE", ["mechatronics", "automation"]),
        ("CSE", ["cse", "computer science"]),
        ("ECE", ["ece", "electronics and communication", "electronics"]),
        ("EE", ["ee", "electrical"]),
        ("ME", ["mechanical"]),
        ("CE", ["civil"]),
        ("AR", ["architecture", "planning"]),
        ("CHE", ["chemical"]),
        ("PHY", ["physics"]),
        ("HSS", ["humanities", "social sciences"]),
        ("MA", ["mathematics"]),
    ]
    for dept, hints in mapping:
        if any(has_word(q, h) for h in hints):
            return dept
    return None


def is_btech_undergraduate_question(question):
    q = question.lower()
    return any(k in q for k in ["btech", "b.tech", "undergraduate", "4 year", "4-year"])


def detect_program_intent(question):
    q = question.lower()
    if any(k in q for k in ["dual", "integrated"]):
        return "dual"
    if any(k in q for k in ["mtech", "m.tech"]):
        return "mtech"
    if "mca" in q:
        return "mca"
    if "phd" in q:
        return "phd"
    if any(k in q for k in ["btech", "b.tech", "undergraduate", "4 year", "4-year"]):
        return "btech"
    return "any"


def document_matches_program(text, program_intent):
    txt = (text or "").lower()
    if program_intent == "btech":
        return any(k in txt for k in ["b.tech", "btech", "undergraduate", "course structure", "curriculum"])
    if program_intent == "mtech":
        return any(k in txt for k in ["m.tech", "mtech"])
    if program_intent == "mca":
        return "mca" in txt
    if program_intent == "dual":
        return any(k in txt for k in ["dual", "integrated"])
    if program_intent == "phd":
        return "phd" in txt
    return any(k in txt for k in ["syllabus", "curriculum", "course structure"])


def source_url_matches_program(url, program_intent):
    u = (url or "").lower()
    if program_intent == "btech":
        return "btech" in u
    if program_intent == "mtech":
        return "mtech" in u
    if program_intent == "mca":
        return "mca" in u
    if program_intent == "dual":
        return "dual" in u
    if program_intent == "phd":
        return "phd" in u
    return True


def extract_requested_semester(question):
    q = question.lower()

    patterns = [
        r"\bsemester\s*(\d+)\b",
        r"\bsem\s*(\d+)\b",
        r"\b(\d+)(st|nd|rd|th)\s*semester\b",
        r"\b(\d+)(st|nd|rd|th)\s*sem\b",
    ]

    for pattern in patterns:
        m = re.search(pattern, q)
        if not m:
            continue
        try:
            return int(m.group(1))
        except (TypeError, ValueError):
            continue

    return None


def parse_syllabus_row_text(text):
    parts = [p.strip() for p in (text or "").split("|")]
    out = {}
    for p in parts:
        if ":" not in p:
            continue
        key, value = p.split(":", 1)
        out[key.strip().lower()] = value.strip()

    semester_raw = out.get("semester", "")
    sem_match = re.search(r"\d+", semester_raw)
    semester = int(sem_match.group()) if sem_match else None

    return {
        "semester": semester,
        "course_code": out.get("course code", ""),
        "course": out.get("course", ""),
        "ltp": out.get("l-t-p", ""),
        "credits": out.get("credits", ""),
    }


def extract_document_url_from_text(text):
    m = re.search(r"Document:\s*(https?://\S+)", text or "")
    if not m:
        return ""
    return m.group(1).strip()


def load_syllabus_rows_for_url(url):
    if not url:
        return []

    chunks_file = os.path.join(os.path.dirname(__file__), "knowledge", "department_chunks.jsonl")
    if not os.path.exists(chunks_file):
        return []

    rows = []
    with open(chunks_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue

            if item.get("url") != url:
                continue
            if item.get("heading") != "Syllabus Row":
                continue

            parsed = parse_syllabus_row_text(item.get("text", ""))
            if parsed["semester"] and parsed["course_code"]:
                rows.append(parsed)

    return rows


def load_syllabus_rows_for_dept(dept_code):
    if not dept_code:
        return []

    chunks_file = os.path.join(os.path.dirname(__file__), "knowledge", "department_chunks.jsonl")
    if not os.path.exists(chunks_file):
        return []

    rows = []
    dept_code = dept_code.upper()
    with open(chunks_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue

            if (item.get("dept") or "").upper() != dept_code:
                continue
            if item.get("heading") != "Syllabus Row":
                continue

            parsed = parse_syllabus_row_text(item.get("text", ""))
            if parsed["semester"] and parsed["course_code"]:
                rows.append(parsed)

    return rows


def load_syllabus_rows_for_dept_program(dept_code, program_intent):
    if not dept_code:
        return [], set()

    chunks_file = os.path.join(os.path.dirname(__file__), "knowledge", "department_chunks.jsonl")
    if not os.path.exists(chunks_file):
        return [], set()

    rows = []
    sources = set()
    dept_code = dept_code.upper()

    with open(chunks_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue

            if (item.get("dept") or "").upper() != dept_code:
                continue
            if item.get("heading") != "Syllabus Row":
                continue

            row_url = item.get("url") or ""
            if not source_url_matches_program(row_url, program_intent):
                continue

            parsed = parse_syllabus_row_text(item.get("text", ""))
            if parsed["semester"] and parsed["course_code"]:
                rows.append(parsed)
                if row_url:
                    sources.add(row_url)

    return rows, sources


def build_syllabus_answer(question, results):
    row_items = []
    source_url = ""
    source_urls = set()
    requested_dept = detect_requested_department(question)
    btech_ug_intent = is_btech_undergraduate_question(question)
    program_intent = detect_program_intent(question)

    if requested_dept and requested_dept not in SUPPORTED_SYLLABUS_DEPTS:
        return f"Mujhe {requested_dept} department ka detailed syllabus abhi indexed format me nahi mila."

    preferred_source_url = ""
    candidate_source_urls = set()
    for r in results:
        if r.get("heading") != "Syllabus Document":
            continue
        row_dept = (r.get("dept") or "").upper()
        if requested_dept and row_dept and row_dept != requested_dept:
            continue

        if not document_matches_program(r.get("text", ""), program_intent):
            continue

        doc_url = extract_document_url_from_text(r.get("text", ""))
        if doc_url:
            candidate_source_urls.add(doc_url)
            if not preferred_source_url:
                preferred_source_url = doc_url

    for r in results:
        if r.get("heading") != "Syllabus Row":
            continue
        row_dept = (r.get("dept") or "").upper()
        if requested_dept and row_dept and row_dept != requested_dept:
            continue
        if not source_url_matches_program(r.get("url", ""), program_intent):
            continue
        if preferred_source_url and (r.get("url") or "") != preferred_source_url:
            continue
        parsed = parse_syllabus_row_text(r.get("text", ""))
        if not parsed["semester"] or not parsed["course_code"]:
            continue
        row_items.append(parsed)
        if not source_url:
            source_url = r.get("url")
        if r.get("url"):
            source_urls.add(r.get("url"))

    if preferred_source_url:
        source_url = preferred_source_url

    if not row_items:
        if requested_dept:
            dept_rows, dept_sources = load_syllabus_rows_for_dept_program(requested_dept, program_intent)
            if dept_rows:
                row_items = dept_rows
                source_urls = dept_sources
                if dept_sources:
                    source_url = sorted(dept_sources)[0]
            else:
                return f"Mujhe {requested_dept} department ka syllabus indexed data me nahi mila."
        return None

    requested_sem = extract_requested_semester(question)

    # For whole-course and semester-specific queries, use full rows from the source syllabus page,
    # not just the retrieval slice, so later semesters are included.
    if candidate_source_urls:
        full_rows = []
        full_sources = []
        for u in sorted(candidate_source_urls):
            if not source_url_matches_program(u, program_intent):
                continue
            rows = load_syllabus_rows_for_url(u)
            if rows:
                full_rows.extend(rows)
                full_sources.append(u)
        if full_rows:
            row_items = full_rows
            source_urls = set(full_sources)
            source_url = full_sources[0]
    elif source_url:
        full_rows = load_syllabus_rows_for_url(source_url)
        if full_rows:
            row_items = full_rows

    if btech_ug_intent:
        row_items = [
            x for x in row_items
            if x["semester"] in {1, 2, 3, 4, 5, 6, 7, 8}
            and re.match(r"^[A-Z]{2,6}\d{5,7}$", x["course_code"] or "")
        ]
        semester_coverage = {x["semester"] for x in row_items}
        if requested_dept and len(semester_coverage) < 3:
            dept_rows = load_syllabus_rows_for_dept(requested_dept)
            dept_rows = [
                x for x in dept_rows
                if x["semester"] in {1, 2, 3, 4, 5, 6, 7, 8}
                and re.match(r"^[A-Z]{2,6}\d{5,7}$", x["course_code"] or "")
            ]
            if dept_rows:
                row_items = dept_rows
        if not row_items:
            return "Mujhe B.Tech undergraduate core semester rows indexed data me nahi mile."

    if requested_sem is not None:
        row_items = [x for x in row_items if x["semester"] == requested_sem]
        if not row_items:
            return (
                f"Mujhe Semester {requested_sem} ka syllabus indexed data me nahi mila.\n\n"
                f"Sources:\n- {source_url}" if source_url else
                f"Mujhe Semester {requested_sem} ka syllabus indexed data me nahi mila."
            )

    # dedupe and stable order
    seen = set()
    unique_rows = []
    for item in row_items:
        key = (item["semester"], item["course_code"], item["course"], item["ltp"], item["credits"])
        if key in seen:
            continue
        seen.add(key)
        unique_rows.append(item)

    unique_rows.sort(key=lambda x: (x["semester"], x["course_code"]))

    grouped = {}
    for item in unique_rows:
        grouped.setdefault(item["semester"], []).append(item)

    lines = []
    for sem in sorted(grouped.keys()):
        lines.append(f"Semester {sem}:")
        for row in grouped[sem]:
            details = f"{row['course_code']}: {row['course']}"
            if row["ltp"]:
                details += f" (L-T-P: {row['ltp']}"
                if row["credits"]:
                    details += f", Credits: {row['credits']})"
                else:
                    details += ")"
            elif row["credits"]:
                details += f" (Credits: {row['credits']})"
            lines.append(details)
        lines.append("")

    answer = "\n".join(lines).strip()
    if source_urls:
        source_lines = "\n".join(f"- {u}" for u in sorted(source_urls))
        answer += f"\n\nSources:\n{source_lines}"
    elif source_url:
        answer += f"\n\nSources:\n- {source_url}"
    return answer


def choose_knowledge_path(question, faculty_candidates, department_results):
    if not department_results and faculty_candidates:
        return "faculty"

    if department_results and not faculty_candidates:
        return "department"

    if not faculty_candidates and not department_results:
        return "none"

    top_faculty_score = faculty_candidates[0]["score"]
    top_dept_score = department_results[0]["score"]

    if is_department_question(question):
        if top_dept_score >= 4:
            return "department"

    if top_faculty_score >= 0.72 and not is_department_question(question):
        return "faculty"

    if top_dept_score >= 5:
        return "department"

    return "faculty"


def build_context(results):
    context_lines = []

    for i, r in enumerate(results, start=1):
        source = r.get("source", "unknown")
        heading = r.get("heading") or "section"
        text = (r.get("text") or "").strip()
        url = r.get("url") or ""

        if len(text) > 1100:
            text = text[:1100] + "..."

        context_lines.append(
            f"[{i}] source={source} heading={heading} url={url}\n{text}"
        )

    return "\n\n".join(context_lines)


def build_sources_block(results):
    seen = set()
    lines = []

    for r in results:
        url = r.get("url") or ""
        if not url or url in seen:
            continue
        seen.add(url)
        lines.append(f"- {url}")

    if not lines:
        return ""

    return "\n\nSources:\n" + "\n".join(lines)


def generate_final_answer(question, context, history=None):
    history_text = ""
    if history:
        for h in history[-6:]:
            role = h.get("role")
            text = h.get("text") or h.get("msg", "")
            history_text += f"{role}: {text}\n"

    prompt = f"""
You are an intelligent NIT Patna assistant.

QUESTION:
{question}

CONTEXT:
{context}

HISTORY:
{history_text}

Rules:
- Use only the provided context.
- If information is missing, clearly say you could not find it in indexed sources.
- Keep answer concise and factual.
- When possible, refer to supporting context IDs like [1], [2].
- If the question asks for syllabus/course structure, provide semester-wise course details directly from context
  (course code, title, L-T-P, credits) instead of redirecting to any website.
- Do not answer with "visit website" when relevant course rows are present in context.
"""

    res = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )

    return res.text.strip()


def answer_question(question, history=None):
    print("\nUSER QUESTION:", question)

    resolved_question = resolve_professor_from_history(question, history)
    faculty_candidates = detect_professors(resolved_question)
    department_top_k = 220 if is_syllabus_question(question) else 6
    department_results = retrieve_department_context(question, top_k=department_top_k, min_score=2)

    # Subject-intent flow (no clear professor): Main API first, then Detailed API.
    if is_subject_query(question) and (not faculty_candidates or faculty_candidates[0]["score"] < 0.72):
        subject_main = retrieve_subject_from_main_api(question, top_k=8, min_score=2)
        if subject_main:
            context = build_context(subject_main)
            answer = generate_final_answer(question, context, history)
            return answer + build_sources_block(subject_main)

        subject_detailed = retrieve_subject_from_detailed_api(question, top_k=8, min_score=2)
        if subject_detailed:
            context = build_context(subject_detailed)
            answer = generate_final_answer(question, context, history)
            return answer + build_sources_block(subject_detailed)

        return "Mujhe is subject ke liye main aur detailed API dono me relevant info nahi mila."

    # Force syllabus queries to department knowledge path so program-level syllabus
    # (B.Tech/M.Tech/MCA/Dual/PhD) does not get hijacked by professor detection.
    if is_syllabus_question(question):
        path = "department"
    else:
        path = choose_knowledge_path(question, faculty_candidates, department_results)

    if path == "department":
        context_results = department_results
    elif path == "faculty":
        if len(faculty_candidates) > 1 and faculty_candidates[1]["score"] > 0.75:
            names = [c["name"] for c in faculty_candidates[:2]]
            return f"Do you mean {names[0]} or {names[1]}?"

        if not faculty_candidates:
            if department_results:
                context_results = department_results
            else:
                return "Mujhe relevant info nahi mila, thoda aur detail me poochoge?"
        else:
            context_results = retrieve_faculty_context(resolved_question, faculty_candidates[0])
            if not context_results and department_results:
                context_results = department_results
    else:
        return "Mujhe relevant info nahi mila, thoda aur detail me poochoge?"

    if not context_results:
        return "Mujhe relevant info nahi mila, thoda aur detail me poochoge?"

    if path == "department" and is_syllabus_question(question):
        syllabus_answer = build_syllabus_answer(question, context_results)
        if syllabus_answer:
            return syllabus_answer

    context = build_context(context_results)
    answer = generate_final_answer(question, context, history)

    return answer + build_sources_block(context_results)
