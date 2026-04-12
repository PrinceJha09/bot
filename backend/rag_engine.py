import os
import re
import json

import requests
from dotenv import load_dotenv
from google import genai
from rapidfuzz import fuzz

from prof_detector import detect_professors
from retrieval.department_retriever import retrieve_department_context
from utils.json_search import search_json

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_KEY"))

MAIN_API = "https://admin.nitp.ac.in/api/faculty?type=all"
DETAIL_API = "https://admin.nitp.ac.in/api/faculty?type="
LOCAL_MAIN_FACULTY_FILE = os.path.join(os.path.dirname(__file__), "data", "all_faculty.json")
LOCAL_FACULTY_DIR = os.path.join(os.path.dirname(__file__), "data")

print("Loading main faculty cache...")
try:
    main_cache = requests.get(MAIN_API, timeout=20).json()
except requests.RequestException:
    main_cache = []

if not main_cache and os.path.exists(LOCAL_MAIN_FACULTY_FILE):
    try:
        with open(LOCAL_MAIN_FACULTY_FILE, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        if isinstance(loaded, list):
            main_cache = loaded
    except (OSError, json.JSONDecodeError):
        pass

detail_cache = {}


def load_local_faculty_detail(email):
    if not email:
        return {}

    local_name = email.split("@")[0].strip()
    if not local_name:
        return {}

    path = os.path.join(LOCAL_FACULTY_DIR, f"{local_name}.json")
    if not os.path.exists(path):
        return {}

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def get_detailed(email):
    if email in detail_cache:
        return detail_cache[email]

    url = DETAIL_API + email
    try:
        data = requests.get(url, timeout=20).json()
    except requests.RequestException:
        data = {}

    if not data:
        data = load_local_faculty_detail(email)

    detail_cache[email] = data
    return data


def extract_year_from_question(question):
    match = re.search(r"\b(19|20)\d{2}\b", question or "")
    if not match:
        return None
    try:
        return int(match.group(0))
    except ValueError:
        return None


def is_publication_title_query(question):
    q = (question or "").lower()
    journal_markers = ["journal", "journals", "jounral", "jounrals", "publication", "publications", "paper", "papers"]
    title_markers = ["title", "titles", "name", "names", "published in"]
    return any(marker in q for marker in journal_markers) and (
        any(marker in q for marker in title_markers) or extract_year_from_question(q) is not None
    )


def build_publication_title_context(email, detailed_data, question):
    if not is_publication_title_query(question):
        return []

    year_filter = extract_year_from_question(question)
    q = (question or "").lower()
    want_conference = "conference" in q
    want_journal = any(word in q for word in ["journal", "journals", "jounral", "jounrals"])
    want_publication = any(word in q for word in ["publication", "publications", "paper", "papers"])

    include_journals = want_journal or want_publication or not want_conference
    include_conferences = want_conference and not want_journal

    records = []

    if include_journals:
        for item in detailed_data.get("journal_papers") or []:
            year = item.get("publication_year")
            if year_filter is not None and year != year_filter:
                continue
            title = (item.get("title") or "").strip()
            if not title:
                continue
            journal_name = (item.get("journal_name") or "").strip()
            text = f"Journal title: {title}"
            if journal_name:
                text += f" | Journal: {journal_name}"
            if year:
                text += f" | Year: {year}"
            records.append(
                {
                    "source": "faculty_api",
                    "text": text,
                    "score": 10,
                    "url": f"{DETAIL_API}{email}",
                    "heading": "journal_papers",
                }
            )

    if include_conferences:
        for item in detailed_data.get("conference_papers") or []:
            year = item.get("conference_year")
            if year_filter is not None and year != year_filter:
                continue
            title = (item.get("title") or "").strip()
            if not title:
                continue
            conf_name = (item.get("conference_name") or "").strip()
            text = f"Conference paper title: {title}"
            if conf_name:
                text += f" | Conference: {conf_name}"
            if year:
                text += f" | Year: {year}"
            records.append(
                {
                    "source": "faculty_api",
                    "text": text,
                    "score": 9,
                    "url": f"{DETAIL_API}{email}",
                    "heading": "conference_papers",
                }
            )

    return records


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
        "jounral",
        "jounrals",
        "publication",
        "publications",
        "paper",
        "papers",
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
    publication_context = build_publication_title_context(email, detailed_data, question)
    if publication_context:
        return publication_context

    if is_subject_query(question):
        subject_records = []
        seen_texts = set()

        teaching_rows = detailed_data.get("teaching_engagement") or []
        for row in teaching_rows:
            course_title = (row.get("course_title") or "").strip()
            if not course_title:
                continue

            semester = (row.get("semester") or "").strip()
            level = (row.get("level") or "").strip()
            course_number = (row.get("course_number") or "").strip()
            course_type = (row.get("course_type") or "").strip()
            years_offered = (row.get("years_offered") or "").strip()

            parts = [f"Subject taught: {course_title}"]
            if course_number:
                parts.append(f"Course code: {course_number}")
            if semester:
                parts.append(f"Semester: {semester}")
            if level:
                parts.append(f"Level: {level}")
            if course_type:
                parts.append(f"Type: {course_type}")
            if years_offered:
                parts.append(f"Years offered: {years_offered}")

            text = " | ".join(parts)
            if text in seen_texts:
                continue
            seen_texts.add(text)
            subject_records.append(
                {
                    "source": "faculty_api",
                    "text": text,
                    "score": 8,
                    "url": f"{DETAIL_API}{email}",
                    "heading": "teaching_engagement",
                }
            )

        research_interest = (detailed_data.get("profile") or {}).get("research_interest")
        research_interest = (research_interest or "").strip()
        if research_interest and research_interest.lower() not in {"null", "nil", "na", "n/a"}:
            text = f"Research interests related to taught/possible subject areas: {research_interest}"
            if text not in seen_texts:
                subject_records.append(
                    {
                        "source": "faculty_api",
                        "text": text,
                        "score": 6,
                        "url": f"{DETAIL_API}{email}",
                        "heading": "research_interest",
                    }
                )

        if subject_records:
            return subject_records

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
    if is_syllabus_question(question):
        return False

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
    terms = [t for t in tokens if t not in SUBJECT_STOPWORDS and (len(t) > 1 or t in SUBJECT_ALIASES)]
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

    scored.sort(key=lambda x: (x["score"], x["text"]), reverse=True)
    if top_k is None:
        return scored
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


def subject_matches_research_interest(research_interest, terms, phrases, query_phrase=""):
    text = (research_interest or "").lower()
    if not text:
        return False, 0

    score = 0
    phrase_hit = False
    for phrase in phrases:
        if phrase in text:
            phrase_hit = True
            score += 5

    term_hits = [term for term in terms if term in text]
    score += len(term_hits)
    normalized_query_phrase = (query_phrase or "").strip().lower()

    if phrases:
        if phrase_hit:
            return True, score
        if normalized_query_phrase and normalized_query_phrase in text:
            return True, score
        return False, score

    if len(terms) >= 2:
        if normalized_query_phrase:
            return normalized_query_phrase in text, score
        return len(term_hits) == len(terms), score
    return bool(term_hits), score


def retrieve_subject_listing_from_main_api(question):
    terms, phrases = build_subject_terms(question)
    if not terms and not phrases:
        return []
    query_phrase = " ".join(terms)

    scored = []
    for prof in main_cache:
        if (prof.get("role") or "").upper() != "FACULTY":
            continue

        email = prof.get("email")
        name = prof.get("name")
        research_interest = (prof.get("research_interest") or "").strip()
        if not email or not name or not research_interest:
            continue

        matched, score = subject_matches_research_interest(
            research_interest,
            terms,
            phrases,
            query_phrase=query_phrase,
        )
        if not matched:
            continue

        scored.append(
            {
                "source": "faculty_main_api",
                "score": score,
                "text": f"Professor: {name} | Email: {email} | Match: research_interest {research_interest}",
                "url": f"{DETAIL_API}{email}",
                "heading": "subject_match",
            }
        )

    scored.sort(key=lambda x: (x["score"], x["text"]), reverse=True)
    return scored


COUNT_FIELD_HINTS = [
    ("journal_papers_count", "journal papers", ["journal", "journals"]),
    ("conference_papers_count", "conference papers", ["conference paper", "conference papers"]),
    ("book_chapters_count", "book chapters", ["book chapter", "book chapters"]),
    ("edited_books_count", "edited books", ["edited book", "edited books"]),
    ("textbooks_count", "textbooks", ["textbook", "textbooks"]),
    ("memberships_count", "memberships", ["membership", "memberships", "member", "members"]),
    ("patents_count", "patents", ["patent", "patents"]),
    ("ipr_count", "IPRs", ["ipr", "iprs"]),
    ("phd_candidates_count", "PhD candidates", ["phd candidate", "phd candidates", "phd student", "phd students"]),
    ("project_supervision_count", "project supervisions", ["project supervision", "project supervisions", "projects supervised"]),
    ("teaching_engagement_count", "teaching engagements", ["teaching engagement", "teaching engagements"]),
    ("workshops_conferences_count", "workshops/conferences", ["workshop", "workshops", "conference", "conferences"]),
    ("talks_and_lectures_count", "talks/lectures", ["talk", "talks", "lecture", "lectures"]),
    ("international_journal_reviewers_count", "international journal reviews", ["reviewer", "reviewers", "journal review", "journal reviews"]),
]


RESPONSIBILITY_HINTS = [
    "dean",
    "hod",
    "head",
    "coordinator",
    "chairperson",
    "chair",
    "registrar",
    "warden",
    "principal",
    "director",
]


def get_main_cache_faculty_by_email(email):
    if not email:
        return None
    return next((f for f in main_cache if f.get("email") == email), None)


def detect_count_field(question):
    q = (question or "").lower()
    if not any(token in q for token in ["count", "how many", "number of"]):
        return None

    for field, label, hints in COUNT_FIELD_HINTS:
        if any(hint in q for hint in hints):
            return field, label
    return None


def answer_responsibility_query(question):
    q = (question or "").lower()
    matched_hint = next((hint for hint in RESPONSIBILITY_HINTS if hint in q), None)
    if not matched_hint:
        return None

    matches = []
    for prof in main_cache:
        if (prof.get("role") or "").upper() != "FACULTY":
            continue
        responsibility = (prof.get("academic_responsibility") or "").strip()
        if not responsibility:
            continue
        if matched_hint not in responsibility.lower():
            continue
        matches.append(
            {
                "name": prof.get("name", ""),
                "department": prof.get("department", ""),
                "responsibility": responsibility,
                "email": prof.get("email", ""),
            }
        )

    if not matches:
        return None

    lines = [f"{matched_hint.title()} related faculty roles:"]
    for item in matches:
        line = f"- {item['name']}"
        if item["department"]:
            line += f" ({item['department']})"
        line += f": {item['responsibility']}"
        lines.append(line)

    source_lines = "\n".join(
        f"- {DETAIL_API}{item['email']}" for item in matches if item.get("email")
    )
    if source_lines:
        lines.append("")
        lines.append("Sources:")
        lines.append(source_lines)

    return "\n".join(lines)


def answer_main_cache_count_query(question, faculty_candidates):
    field_info = detect_count_field(question)
    if not field_info or not faculty_candidates:
        return None

    field, label = field_info
    prof = get_main_cache_faculty_by_email(faculty_candidates[0].get("email"))
    if not prof:
        return None

    raw_value = prof.get(field)
    if raw_value in (None, ""):
        return None

    name = prof.get("name", "This faculty member")
    value = str(raw_value).strip()
    answer = f"{name} has {value} {label}."
    email = prof.get("email")
    if email:
        answer += f"\n\nSources:\n- {DETAIL_API}{email}"
    return answer


def is_broad_subject_listing_query(question):
    q = (question or "").lower()
    markers = [
        "who teaches",
        "who teach",
        "which professor",
        "which professors",
        "which faculty",
        "kaun",
        "kon",
        "list",
    ]
    return any(marker in q for marker in markers)


def format_subject_listing_answer(question, results):
    if not results:
        return "Mujhe is subject ke liye main API me relevant faculty nahi mile."

    terms, phrases = build_subject_terms(question)
    subject_label = " / ".join(phrases or terms) or "this subject"
    lines = [f"{subject_label.title()} se related faculty:"]

    for item in results:
        text = item.get("text", "")
        pieces = [p.strip() for p in text.split("|")]
        name = pieces[0].replace("Professor:", "").strip() if pieces else ""
        email = ""
        match = ""
        for piece in pieces[1:]:
            if piece.startswith("Email:"):
                email = piece.replace("Email:", "").strip()
            elif piece.startswith("Match:"):
                match = piece.replace("Match:", "").strip()
        line = f"- {name}"
        if email:
            line += f" ({email})"
        if match:
            line += f": {match}"
        lines.append(line)

    source_lines = "\n".join(f"- {r['url']}" for r in results if r.get("url"))
    if source_lines:
        lines.append("")
        lines.append("Sources:")
        lines.append(source_lines)

    return "\n".join(lines)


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
    if any(k in q for k in ["ai ds", "ai&ds", "ai and ds", "artificial intelligence and data science", "aids"]):
        return "btech-ai-ds"
    if any(k in q for k in ["dual ds", "dual degree ds", "dual degree data science", "integrated data science"]):
        return "dual-ds"
    if any(k in q for k in ["mtech ds", "m.tech ds", "mtech in ds", "m.tech in ds", "mtech dse", "m.tech dse", "data science and engineering", "dse"]):
        return "mtech-ds"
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
    if program_intent == "btech-ai-ds":
        return any(k in txt for k in ["ai ds", "ai&ds", "ai and ds", "artificial intelligence and data science", "aids"])
    if program_intent == "dual-ds":
        return any(k in txt for k in ["dual ds", "dual degree ds", "dual degree data science", "integrated data science"])
    if program_intent == "mtech-ds":
        return any(k in txt for k in ["mtech ds", "m.tech ds", "mtech in ds", "m.tech in ds", "data science and engineering", "dse"])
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
    if program_intent in {"btech-ai-ds", "dual-ds", "mtech-ds"}:
        return program_intent in u
    if program_intent == "btech":
        return "btech" in u and "btech-ai-ds" not in u
    if program_intent == "mtech":
        return "mtech" in u and "mtech-ds" not in u
    if program_intent == "mca":
        return "mca" in u
    if program_intent == "dual":
        return "dual" in u and "dual-ds" not in u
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

    semester_raw = out.get("semester", "").strip()
    sem_match = re.search(r"\d+", semester_raw)
    semester = int(sem_match.group()) if sem_match and semester_raw.isdigit() else None

    return {
        "semester": semester,
        "semester_label": semester_raw,
        "course_code": out.get("course code", ""),
        "course": out.get("course", ""),
        "ltp": out.get("l-t-p", ""),
        "credits": out.get("credits", ""),
    }


def normalize_course_text(text):
    text = (text or "").lower()
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\bsystems\b", "system", text)
    text = re.sub(r"\boperating\b", "operat", text)
    text = re.sub(r"\boperation\b", "operat", text)
    text = re.sub(r"\bsubjects\b", "subject", text)
    return re.sub(r"\s+", " ", text).strip()


def is_subject_attribute_query(question):
    q = question.lower()
    explicit_markers = ["credit", "credits", "ltp", "l-t-p", "course code", "code"]
    if any(k in q for k in explicit_markers):
        return True

    if any(k in q for k in ["semester", "sem"]):
        generic_semester_queries = [
            "syllabus",
            "subjects in",
            "courses in",
            "course structure",
            "subjects",
            "courses",
            "konse",
            "kaunse",
            "which subjects",
            "which courses",
            "list",
        ]
        if any(k in q for k in generic_semester_queries):
            return False
        subject_text = extract_subject_query_text(question)
        return len(subject_text.split()) >= 1

    return False


def requested_subject_fields(question):
    q = question.lower()
    fields = []
    if any(k in q for k in ["credit", "credits"]):
        fields.append("credits")
    if any(k in q for k in ["ltp", "l-t-p"]):
        fields.append("ltp")
    if any(k in q for k in ["semester", "sem"]):
        fields.append("semester")
    if any(k in q for k in ["course code", "code"]):
        fields.append("course_code")
    return fields or ["semester", "ltp", "credits"]


def extract_subject_query_text(question):
    q = normalize_course_text(question)
    patterns = [
        r"^(.+?)\s+(?:is|are)\b",
        r"^(.+?)\s+(?:ka|ki|ke)\b",
        r"(?:of|for)\s+(.+)$",
    ]

    for pattern in patterns:
        m = re.search(pattern, q)
        if m:
            candidate = m.group(1).strip()
            if candidate:
                q = candidate
                break

    removals = [
        "how much credit",
        "how many credits",
        "what is the credit",
        "what are the credits",
        "credit",
        "credits",
        "ltp",
        "l t p",
        "semester",
        "sem",
        "which semester",
        "in which semester",
        "which sem",
        "course code",
        "code",
        "in which",
        "what is",
        "what are",
        "of how much",
        "how much",
        "which",
        "give",
        "tell me",
        "its",
        "and",
    ]
    for item in removals:
        q = q.replace(item, " ")

    return re.sub(r"\s+", " ", q).strip()


def find_subject_row(rows, question):
    subject_text = extract_subject_query_text(question)
    if not subject_text:
        return None, None

    best_row = None
    best_score = -1.0
    query_tokens = set(subject_text.split())

    for row in rows:
        course = normalize_course_text(row.get("course", ""))
        code = normalize_course_text(row.get("course_code", ""))
        if not course:
            continue

        score = max(
            fuzz.ratio(subject_text, course) / 100.0,
            fuzz.partial_ratio(subject_text, course) / 100.0,
            fuzz.token_set_ratio(subject_text, course) / 100.0,
            fuzz.token_sort_ratio(subject_text, course) / 100.0,
        )

        course_tokens = set(course.split())
        if query_tokens and course_tokens:
            overlap = len(query_tokens & course_tokens) / max(len(query_tokens), 1)
            score = max(score, overlap)
            if overlap < 0.5 and len(query_tokens) >= 2:
                score -= 0.2

        if code:
            score = max(score, fuzz.ratio(subject_text, code) / 100.0)

        if score > best_score:
            best_score = score
            best_row = row

    return best_row, best_score


def format_subject_attribute_answer(row, question, source_url):
    fields = requested_subject_fields(question)
    bits = []

    for field in fields:
        if field == "credits" and row.get("credits"):
            bits.append(f"Credits: {row['credits']}")
        elif field == "ltp" and row.get("ltp"):
            bits.append(f"L-T-P: {row['ltp']}")
        elif field == "semester":
            sem_label = row.get("semester_label") or row.get("semester")
            if sem_label:
                bits.append(f"Semester: {sem_label}")
        elif field == "course_code" and row.get("course_code"):
            bits.append(f"Course code: {row['course_code']}")

    if not bits:
        bits = [
            f"Semester: {row.get('semester_label') or row.get('semester')}",
            f"L-T-P: {row.get('ltp', '')}",
            f"Credits: {row.get('credits', '')}",
        ]
        bits = [b for b in bits if not b.endswith(": ")]

    answer = f"{row['course']}: " + " | ".join(bits)
    if source_url:
        answer += f"\n\nSources:\n- {source_url}"
    return answer


def is_elective_list_label(label):
    normalized = (label or "").upper().replace("-", "").replace(" ", "")
    return normalized in {"EL", "EL1", "EL2", "EL3", "EL4", "ELECTIVE"}


def is_placeholder_elective_row(row):
    course = (row.get("course") or "").lower()
    code = (row.get("course_code") or "").upper()
    elective_markers = ["elective", "open elective", "dept elective", "mooc"]
    if any(marker in course for marker in elective_markers):
        return True
    if "XXX" in code:
        return True
    return False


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
            if (parsed["semester"] is not None or parsed["semester_label"]) and parsed["course_code"]:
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
            if (parsed["semester"] is not None or parsed["semester_label"]) and parsed["course_code"]:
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
            if (parsed["semester"] is not None or parsed["semester_label"]) and parsed["course_code"]:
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
    requested_sem = extract_requested_semester(question)

    if requested_dept and requested_dept not in SUPPORTED_SYLLABUS_DEPTS:
        return f"Mujhe {requested_dept} department ka detailed syllabus abhi indexed format me nahi mila."

    if is_subject_attribute_query(question):
        default_program = "btech"
        btech_rows, btech_sources = load_syllabus_rows_for_dept_program("CSE", default_program)
        subject_row, score = find_subject_row(btech_rows, question)
        if subject_row and score is not None and score >= 0.72:
            source = sorted(btech_sources)[0] if btech_sources else ""
            return format_subject_attribute_answer(subject_row, question, source)

        return (
            "Mujhe B.Tech CSE syllabus me yeh subject confidently nahi mila. "
            "Kaunsa program check karun: B.Tech CSE, B.Tech AI&DS, Dual CS, Dual DS, MCA AI, MCA DS, ya M.Tech?"
        )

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
        if (parsed["semester"] is None and not parsed["semester_label"]) or not parsed["course_code"]:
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
        else:
            return None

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

    all_program_rows = list(row_items)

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

    semester_elective_slots = {}
    elective_groups = {}
    for item in all_program_rows:
        sem_label = (item.get("semester_label") or "").strip()
        normalized_label = sem_label.upper().replace("-", "").replace(" ", "")
        if is_elective_list_label(sem_label):
            elective_groups.setdefault(normalized_label, []).append(item)
            continue
        if item.get("semester") is not None and is_placeholder_elective_row(item):
            semester_elective_slots.setdefault(item["semester"], []).append(item)

    if requested_sem is not None:
        row_items = [
            x for x in row_items
            if x["semester"] == requested_sem and not is_placeholder_elective_row(x)
        ]
        if not row_items:
            return (
                f"Mujhe Semester {requested_sem} ka syllabus indexed data me nahi mila.\n\n"
                f"Sources:\n- {source_url}" if source_url else
                f"Mujhe Semester {requested_sem} ka syllabus indexed data me nahi mila."
            )

    row_items = [x for x in row_items if not is_placeholder_elective_row(x)]

    # dedupe and stable order
    seen = set()
    unique_rows = []
    for item in row_items:
        key = (item["semester"], item["course_code"], item["course"], item["ltp"], item["credits"])
        if key in seen:
            continue
        seen.add(key)
        unique_rows.append(item)

    unique_rows.sort(key=lambda x: ((x["semester"] or 999), x["course_code"]))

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
        if sem in semester_elective_slots:
            slot_names = ", ".join(sorted({row["course"] for row in semester_elective_slots[sem]}))
            lines.append(f"Elective note: Semester {sem} also has elective slot(s): {slot_names}. Ask if you want the elective list.")
        lines.append("")

    if requested_sem is not None and elective_groups:
        elective_labels = ", ".join(sorted(elective_groups.keys()))
        lines.append(
            f"Note: {elective_labels} are elective lists, not Semester {requested_sem}. "
            f"If you want, ask for the elective list separately."
        )
    elif requested_sem is None and elective_groups:
        elective_labels = ", ".join(sorted(elective_groups.keys()))
        lines.append(
            f"Note: This program also has elective list(s) {elective_labels}. "
            f"If you want, ask for the elective list separately."
        )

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


def should_clarify_faculty(candidates):
    if len(candidates) < 2:
        return False

    top = candidates[0]
    second = candidates[1]
    score_gap = top["score"] - second["score"]
    top_window = (top.get("matched_window") or "").strip().lower()
    second_window = (second.get("matched_window") or "").strip().lower()
    top_alias = top.get("alias_match", 0.0)
    top_token = top.get("token_score", 0.0)
    top_name = top.get("name_score", 0.0)
    second_alias = second.get("alias_match", 0.0)
    second_token = second.get("token_score", 0.0)
    second_name = second.get("name_score", 0.0)

    top_last = top["name"].split()[-1].strip(".").lower()
    second_last = second["name"].split()[-1].strip(".").lower()
    same_surname = top_last and top_last == second_last

    # Strong explicit short-name hits like "mp singh" should not ask for clarification
    # just because another "... singh" candidate scored high on surname overlap.
    if len(top_window.split()) >= 2 and top_alias >= 0.98 and top_token >= 0.95:
        return False

    if top_window and second_window and top_window != second_window and top_alias >= 0.95:
        return False

    if (
        len(top_window.split()) == 1
        and top_window == second_window
        and top_alias >= 0.95
        and second_alias >= 0.7
        and top_name >= 0.95
        and second_name >= 0.95
    ):
        return True

    if second["score"] > 0.88 and score_gap < 0.08 and second_alias >= 0.90 and second_token >= 0.70:
        return True

    if same_surname and top_window == second_window and second["score"] > 0.78 and score_gap < 0.12:
        return True

    return False


def has_strong_faculty_match(candidates):
    if not candidates:
        return False

    top = candidates[0]
    matched_window = (top.get("matched_window") or "").strip()
    alias_match = top.get("alias_match", 0.0)
    token_score = top.get("token_score", 0.0)
    name_score = top.get("name_score", 0.0)
    window_tokens = matched_window.split()

    if len(window_tokens) >= 2 and name_score >= 0.72:
        return True

    if len(window_tokens) >= 2 and alias_match >= 0.72 and token_score >= 0.45:
        return True

    if alias_match >= 0.9 and name_score >= 0.68:
        return True

    return top.get("score", 0.0) >= 0.72


def log_gemini_request(model, question, context, history_text, prompt):
    payload = {
        "model": model,
        "contents": prompt,
    }

    print("\n" + "=" * 80)
    print("GEMINI REQUEST DEBUG")
    print("=" * 80)
    print("MODEL:")
    print(model)
    print("\nQUESTION:")
    print(question)
    print("\nHISTORY SENT TO GEMINI:")
    print(history_text.strip() or "(empty)")
    print("\nCONTEXT SENT TO GEMINI:")
    print(context or "(empty)")
    print("\nFINAL PROMPT SENT TO GEMINI:")
    print(prompt.strip())
    print("\nPAYLOAD SENT TO GEMINI:")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print("=" * 80)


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

    model_name = "gemini-2.5-flash"
    log_gemini_request(
        model=model_name,
        question=question,
        context=context,
        history_text=history_text,
        prompt=prompt,
    )

    res = client.models.generate_content(
        model=model_name,
        contents=prompt,
    )

    return res.text.strip()


def answer_question(question, history=None):
    print("\nUSER QUESTION:", question)

    syllabus_query = is_syllabus_question(question)
    resolved_question = resolve_professor_from_history(question, history)
    if syllabus_query:
        print("Skipping faculty detection for syllabus query.")
        faculty_candidates = []
    else:
        faculty_candidates = detect_professors(resolved_question)

    department_top_k = 220 if syllabus_query else 6
    department_results = retrieve_department_context(question, top_k=department_top_k, min_score=2)

    responsibility_answer = answer_responsibility_query(question)
    if responsibility_answer:
        return responsibility_answer

    count_answer = answer_main_cache_count_query(question, faculty_candidates)
    if count_answer:
        return count_answer

    # Force syllabus queries to department knowledge path so program-level syllabus
    # (B.Tech/M.Tech/MCA/Dual/PhD) does not get hijacked by professor detection.
    if syllabus_query:
        path = "department"
    else:
        path = choose_knowledge_path(question, faculty_candidates, department_results)

    # Subject-intent flow (no clear professor): Main API first, then Detailed API.
    if (
        not syllabus_query
        and is_subject_query(question)
        and not has_strong_faculty_match(faculty_candidates)
    ):
        if is_broad_subject_listing_query(question):
            subject_main = retrieve_subject_listing_from_main_api(question)
            if subject_main:
                return format_subject_listing_answer(question, subject_main)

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

    if path == "department":
        context_results = department_results
    elif path == "faculty":
        if should_clarify_faculty(faculty_candidates):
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

    if path == "department" and syllabus_query:
        syllabus_answer = build_syllabus_answer(question, context_results)
        if syllabus_answer:
            return syllabus_answer

    context = build_context(context_results)
    answer = generate_final_answer(question, context, history)

    return answer + build_sources_block(context_results)
