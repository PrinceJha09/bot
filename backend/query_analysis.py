import re

from rapidfuzz import fuzz

from config_loader import load_json_config
from prof_detector import detect_professors
from query_rewriter import rewrite_query_for_retrieval

QUERY_ANALYSIS_CONFIG = load_json_config("query_analysis.json")
KEYWORD_NORMALIZATION_GROUPS = QUERY_ANALYSIS_CONFIG["keyword_normalization_groups"]

KEYWORD_NORMALIZATION_LEXICON = {}
for canonical, variants in KEYWORD_NORMALIZATION_GROUPS.items():
    for variant in variants:
        KEYWORD_NORMALIZATION_LEXICON[variant] = canonical

NORMALIZATION_EXEMPT_TOKENS = set(QUERY_ANALYSIS_CONFIG["normalization_exempt_tokens"])


def normalize_keyword_token(token, allow_fuzzy=True):
    raw = (token or "").strip()
    if not raw:
        return raw, None

    lowered = raw.lower()
    if lowered in KEYWORD_NORMALIZATION_LEXICON:
        canonical = KEYWORD_NORMALIZATION_LEXICON[lowered]
        if canonical != lowered:
            return canonical, {
                "original": raw,
                "normalized": canonical,
                "score": 100.0,
            }
        return raw, None

    if not re.fullmatch(r"[a-zA-Z][a-zA-Z.\-]*", raw):
        return raw, None
    if lowered in NORMALIZATION_EXEMPT_TOKENS:
        return raw, None
    if len(lowered) < 4:
        return raw, None

    if allow_fuzzy:
        best_variant = None
        best_canonical = None
        best_score = 0.0
        second_best = 0.0
        for variant, canonical in KEYWORD_NORMALIZATION_LEXICON.items():
            score = max(
                fuzz.ratio(lowered, variant) / 100.0,
                fuzz.partial_ratio(lowered, variant) / 100.0,
            )
            if score > best_score:
                second_best = best_score
                best_score = score
                best_variant = variant
                best_canonical = canonical
            elif score > second_best:
                second_best = score

        strong_keyword_match = (
            best_canonical
            and best_score >= 0.80
            and (best_score - second_best) >= 0.02
            and lowered[0] == best_variant[0]
        )
        low_confidence_shape_match = (
            best_canonical
            and best_score >= 0.72
            and lowered[0] == best_variant[0]
            and lowered[-1] == best_variant[-1]
            and abs(len(lowered) - len(best_variant)) <= 2
        )

        if strong_keyword_match or low_confidence_shape_match:
            return best_canonical, {
                "original": raw,
                "normalized": best_canonical,
                "matched_variant": best_variant,
                "score": round(best_score, 4),
            }

    return raw, None


def normalize_query_keywords(question, allow_fuzzy=True):
    tokens = re.findall(r"\d+(?:st|nd|rd|th)?|[A-Za-z][A-Za-z.\-]*|[^\w\s]+|\s+", question or "")
    normalized_parts = []
    corrections = []

    for token in tokens:
        if token.isspace() or re.fullmatch(r"[^\w\s]+", token) or re.fullmatch(r"\d+(?:st|nd|rd|th)?", token):
            normalized_parts.append(token)
            continue

        normalized, correction = normalize_keyword_token(token, allow_fuzzy=allow_fuzzy)
        normalized_parts.append(normalized)
        if correction:
            corrections.append(correction)

    normalized_question = "".join(normalized_parts)
    normalized_question = re.sub(r"\s+", " ", normalized_question).strip()
    return normalized_question, corrections


def merge_faculty_candidates(*candidate_lists):
    merged = {}
    for candidates in candidate_lists:
        for candidate in candidates or []:
            email = candidate.get("email")
            if not email:
                continue
            current = merged.get(email)
            if current is None or candidate.get("score", 0.0) > current.get("score", 0.0):
                merged[email] = dict(candidate)

    merged_list = list(merged.values())
    merged_list.sort(key=lambda item: item.get("score", 0.0), reverse=True)
    return merged_list


def build_clarification_prompt(question, analysis, localized_text_fn):
    corrections = analysis.get("low_confidence_corrections") or []
    if corrections:
        parts = [f"{item['original']} -> {item['normalized']}" for item in corrections[:3]]
        return localized_text_fn(
            question,
            f"Did you mean: {', '.join(parts)}?",
            f"क्या आपका मतलब था: {', '.join(parts)}?",
            f"Kya aapka matlab tha: {', '.join(parts)}?",
        )
    return None


def extract_year_from_question(question):
    match = re.search(r"\b(19|20)\d{2}\b", question or "")
    if not match:
        return None
    try:
        return int(match.group(0))
    except ValueError:
        return None


def has_word(text, phrase):
    escaped = re.escape(phrase.lower())
    pattern = r"(?<![a-z0-9])" + escaped + r"(?![a-z0-9])"
    return re.search(pattern, text.lower()) is not None


def detect_requested_department(question):
    q = normalize_query_keywords(question or "")[0].lower()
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
        if any(has_word(q, hint) for hint in hints):
            return dept
    return None


def is_department_question(question):
    q = normalize_query_keywords(question or "")[0].lower()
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
    return any(keyword in q for keyword in keywords)


def is_general_facilities_question(question):
    q = normalize_query_keywords(question or "")[0].lower()
    facility_markers = [
        "facility",
        "facilities",
        "hostel",
        "mess",
        "library",
        "computer center",
        "computer centre",
        "it service",
        "health center",
        "health centre",
        "medical",
        "sports",
        "bank",
        "atm",
        "incubation",
        "women cell",
        "woman cell",
        "sc/st cell",
        "sc st cell",
        "emu",
        "esu",
    ]
    return any(marker in q for marker in facility_markers)


def is_general_student_question(question):
    q = normalize_query_keywords(question or "")[0].lower()
    student_markers = [
        "student resource",
        "student resources",
        "student activity",
        "student portal",
        "student section",
        "club",
        "clubs",
        "society",
        "societies",
        "anti ragging",
        "ragging",
        "scholarship",
        "scholarships",
        "fellowship",
        "fellowships",
        "nss",
        "national service scheme",
        "e-cell",
        "e cell",
        "ecell",
        "entrepreneurship cell",
        "unnat bharat",
        "id card",
        "id-card",
        "student exchange",
        "tech fest",
        "sports fest",
    ]
    return any(marker in q for marker in student_markers)


def is_syllabus_question(question):
    q = normalize_query_keywords(question or "")[0].lower()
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
    return any(word in q for word in syllabus_words)


def is_btech_undergraduate_question(question):
    q = normalize_query_keywords(question or "")[0].lower()
    return any(keyword in q for keyword in ["btech", "b.tech", "undergraduate", "4 year", "4-year"])


def detect_program_intent(question):
    q = normalize_query_keywords(question or "")[0].lower()
    if any(keyword in q for keyword in ["ai ds", "ai&ds", "ai and ds", "artificial intelligence and data science", "aids"]):
        return "btech-ai-ds"
    if any(keyword in q for keyword in ["dual ds", "dual degree ds", "dual degree data science", "integrated data science"]):
        return "dual-ds"
    if any(keyword in q for keyword in ["mtech ds", "m.tech ds", "mtech in ds", "m.tech in ds", "mtech dse", "m.tech dse", "data science and engineering", "dse"]):
        return "mtech-ds"
    if any(keyword in q for keyword in ["dual", "integrated"]):
        return "dual"
    if any(keyword in q for keyword in ["mtech", "m.tech"]):
        return "mtech"
    if "mca" in q:
        return "mca"
    if "phd" in q:
        return "phd"
    if any(keyword in q for keyword in ["btech", "b.tech", "undergraduate", "4 year", "4-year"]):
        return "btech"
    return "any"


def is_academic_program_question(question):
    q = normalize_query_keywords(question or "")[0].lower()
    dept_hint = detect_requested_department(question)
    explicit_syllabus_markers = [
        "syllabus",
        "semester",
        "course code",
        "credits",
        "ltp",
        "l-t-p",
        "curriculum",
        "course structure",
    ]
    if any(keyword in q for keyword in explicit_syllabus_markers):
        return False

    program_markers = [
        "academic program",
        "academic programs",
        "acad program",
        "acad programs",
        "program offered",
        "programs offered",
        "what programs",
        "which programs",
        "program in",
        "programs in",
        "courses in",
        "what courses",
        "which courses",
        "course in",
        "programs are there",
        "courses are there",
    ]
    if any(keyword in q for keyword in program_markers):
        return True

    if dept_hint and detect_program_intent(question) != "any":
        return True

    if dept_hint and any(keyword in q for keyword in ["program", "programs", "course", "courses"]):
        teaching_markers = ["who teaches", "teach", "teaches", "teaching", "subject", "subjects"]
        return not any(keyword in q for keyword in teaching_markers)

    return False


def is_faculty_comparison_question(question):
    q = normalize_query_keywords(question or "")[0].lower()
    markers = ["compare", "comparison", "difference between", "vs", "versus", "better"]
    return any(marker in q for marker in markers)


def has_faculty_intent_markers(question):
    q = normalize_query_keywords(question or "")[0].lower()
    markers = [
        "professor",
        "faculty",
        "teacher",
        "teachers",
        "research interest",
        "research interests",
        "research area",
        "publication",
        "publications",
        "paper",
        "papers",
        "journal",
        "journals",
        "email",
        "phone",
        "contact",
        "designation",
        "experience",
        "profile",
        "cv",
        "who teaches",
        "who teach",
        "teach",
        "teaches",
        "teaching",
        "guide",
        "guided by",
        "supervisor",
    ]
    return any(marker in q for marker in markers)


def has_person_title_marker(question):
    q = normalize_query_keywords(question or "")[0].lower()
    return any(re.search(rf"\b{marker}\b", q) for marker in ["sir", "madam", "prof", "professor", "dr"])


def should_repair_faculty_rewrite(original_question, intent, faculty_candidates):
    if not faculty_candidates:
        return False
    if intent.get("primary_intent") not in {"department", "notice", "academic_program", "syllabus", "general"}:
        return False
    return has_faculty_intent_markers(original_question) or has_person_title_marker(original_question)


def is_subject_query(question):
    q = question.lower()
    if is_syllabus_question(question) or is_academic_program_question(question):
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
    return any(marker in q for marker in markers)


def detect_query_intent(question):
    dept_hint = detect_requested_department(question)
    academic_program_query = is_academic_program_question(question)
    syllabus_query = is_syllabus_question(question) and not academic_program_query
    subject_query = is_subject_query(question)
    faculty_compare_query = is_faculty_comparison_question(question)
    faculty_marked_query = has_faculty_intent_markers(question)
    facilities_query = is_general_facilities_question(question)
    student_query = is_general_student_question(question)
    department_query = is_department_question(question)

    if student_query and not dept_hint:
        return {
            "primary_intent": "general",
            "route": "student",
            "skip_faculty_detection": True,
            "academic_program_query": False,
            "syllabus_query": False,
            "subject_query": False,
            "dept_hint": None,
        }

    if facilities_query and not dept_hint:
        return {
            "primary_intent": "general",
            "route": "facilities",
            "skip_faculty_detection": True,
            "academic_program_query": False,
            "syllabus_query": False,
            "subject_query": False,
            "dept_hint": None,
        }

    if syllabus_query:
        return {
            "primary_intent": "syllabus",
            "route": "department",
            "skip_faculty_detection": True,
            "academic_program_query": False,
            "syllabus_query": True,
            "subject_query": False,
            "dept_hint": dept_hint,
        }

    if academic_program_query:
        return {
            "primary_intent": "academic_program",
            "route": "department",
            "skip_faculty_detection": True,
            "academic_program_query": True,
            "syllabus_query": False,
            "subject_query": False,
            "dept_hint": dept_hint,
        }

    if dept_hint and department_query and not faculty_marked_query and not faculty_compare_query:
        return {
            "primary_intent": "department",
            "route": "department",
            "skip_faculty_detection": True,
            "academic_program_query": False,
            "syllabus_query": False,
            "subject_query": False,
            "dept_hint": dept_hint,
        }

    if subject_query:
        return {
            "primary_intent": "subject",
            "route": "auto",
            "skip_faculty_detection": False,
            "academic_program_query": False,
            "syllabus_query": False,
            "subject_query": True,
            "dept_hint": dept_hint,
        }

    if faculty_marked_query or faculty_compare_query:
        return {
            "primary_intent": "faculty",
            "route": "faculty",
            "skip_faculty_detection": False,
            "academic_program_query": False,
            "syllabus_query": False,
            "subject_query": False,
            "dept_hint": dept_hint,
        }

    return {
        "primary_intent": "auto",
        "route": "auto",
        "skip_faculty_detection": False,
        "academic_program_query": False,
        "syllabus_query": False,
        "subject_query": False,
        "dept_hint": dept_hint,
    }


def intent_from_label(question, intent_label):
    label = (intent_label or "AUTO").upper()
    dept_hint = detect_requested_department(question)

    if label == "SYLLABUS":
        return {
            "primary_intent": "syllabus",
            "route": "department",
            "skip_faculty_detection": True,
            "academic_program_query": False,
            "syllabus_query": True,
            "subject_query": False,
            "dept_hint": dept_hint,
            "llm_intent_label": label,
        }

    if label == "ACAD_PROGRAM":
        return {
            "primary_intent": "academic_program",
            "route": "department",
            "skip_faculty_detection": True,
            "academic_program_query": True,
            "syllabus_query": False,
            "subject_query": False,
            "dept_hint": dept_hint,
            "llm_intent_label": label,
        }

    if label == "GENERAL":
        route = "student" if is_general_student_question(question) else "facilities"
        return {
            "primary_intent": "general",
            "route": route,
            "skip_faculty_detection": True,
            "academic_program_query": False,
            "syllabus_query": False,
            "subject_query": False,
            "dept_hint": None,
            "llm_intent_label": label,
        }

    if label in {"DEPARTMENT", "NOTICE"}:
        return {
            "primary_intent": "department" if label == "DEPARTMENT" else "notice",
            "route": "department",
            "skip_faculty_detection": True,
            "academic_program_query": False,
            "syllabus_query": False,
            "subject_query": False,
            "dept_hint": dept_hint,
            "llm_intent_label": label,
        }

    if label == "SUBJECT":
        return {
            "primary_intent": "subject",
            "route": "auto",
            "skip_faculty_detection": False,
            "academic_program_query": False,
            "syllabus_query": False,
            "subject_query": True,
            "dept_hint": dept_hint,
            "llm_intent_label": label,
        }

    if label in {"PROF", "COMPARE_PROF"}:
        return {
            "primary_intent": "faculty",
            "route": "faculty",
            "skip_faculty_detection": False,
            "academic_program_query": False,
            "syllabus_query": False,
            "subject_query": False,
            "dept_hint": dept_hint,
            "llm_intent_label": label,
        }

    intent = detect_query_intent(question)
    intent["llm_intent_label"] = label
    return intent


def heading_matches_program_intent(heading, program_intent):
    txt = (heading or "").lower()
    if program_intent == "btech-ai-ds":
        return any(keyword in txt for keyword in ["artificial intelligence and data science", "ai and data science", "ai&ds"])
    if program_intent == "dual-ds":
        return "dual degree" in txt and "data science" in txt
    if program_intent == "mtech-ds":
        return "m.tech" in txt and "data science" in txt
    if program_intent == "btech":
        return "b.tech" in txt and "dual degree" not in txt
    if program_intent == "mtech":
        return "m.tech" in txt and "dual degree" not in txt
    if program_intent == "mca":
        return "mca" in txt
    if program_intent == "dual":
        return "dual degree" in txt or "integrated" in txt
    if program_intent == "phd":
        return "ph.d" in txt or "phd" in txt
    return True


def document_matches_program(text, program_intent):
    txt = (text or "").lower()
    if program_intent == "btech-ai-ds":
        return any(keyword in txt for keyword in ["ai ds", "ai&ds", "ai and ds", "artificial intelligence and data science", "aids"])
    if program_intent == "dual-ds":
        return any(keyword in txt for keyword in ["dual ds", "dual degree ds", "dual degree data science", "integrated data science"])
    if program_intent == "mtech-ds":
        return any(keyword in txt for keyword in ["mtech ds", "m.tech ds", "mtech in ds", "m.tech in ds", "data science and engineering", "dse"])
    if program_intent == "btech":
        return any(keyword in txt for keyword in ["b.tech", "btech", "undergraduate", "course structure", "curriculum"])
    if program_intent == "mtech":
        return any(keyword in txt for keyword in ["m.tech", "mtech"])
    if program_intent == "mca":
        return "mca" in txt
    if program_intent == "dual":
        return any(keyword in txt for keyword in ["dual", "integrated"])
    if program_intent == "phd":
        return "phd" in txt
    return any(keyword in txt for keyword in ["syllabus", "curriculum", "course structure"])


def source_url_matches_program(url, program_intent):
    normalized_url = (url or "").lower()
    if program_intent in {"btech-ai-ds", "dual-ds", "mtech-ds"}:
        return program_intent in normalized_url
    if program_intent == "btech":
        return "btech" in normalized_url and "btech-ai-ds" not in normalized_url
    if program_intent == "mtech":
        return "mtech" in normalized_url and "mtech-ds" not in normalized_url
    if program_intent == "mca":
        return "mca" in normalized_url
    if program_intent == "dual":
        return "dual" in normalized_url and "dual-ds" not in normalized_url
    if program_intent == "phd":
        return "phd" in normalized_url
    return True


def extract_requested_semester(question):
    q = normalize_query_keywords(question or "")[0].lower()
    patterns = [
        r"\bsemester\s*(\d+)\b",
        r"\bsem\s*(\d+)\b",
        r"\b(\d+)(st|nd|rd|th)\s*semester\b",
        r"\b(\d+)(st|nd|rd|th)\s*sem\b",
    ]

    for pattern in patterns:
        match = re.search(pattern, q)
        if not match:
            continue
        try:
            return int(match.group(1))
        except (TypeError, ValueError):
            continue

    return None


def normalize_course_text(text):
    normalized = (text or "").lower()
    normalized = normalized.replace("&", " and ")
    normalized = re.sub(r"[^a-z0-9\s]", " ", normalized)
    normalized = re.sub(r"\bsystems\b", "system", normalized)
    normalized = re.sub(r"\boperating\b", "operat", normalized)
    normalized = re.sub(r"\boperation\b", "operat", normalized)
    normalized = re.sub(r"\bsubjects\b", "subject", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def is_subject_attribute_query(question):
    q = question.lower()
    explicit_markers = ["credit", "credits", "ltp", "l-t-p", "course code", "code"]
    if any(marker in q for marker in explicit_markers):
        return True

    if any(marker in q for marker in ["semester", "sem"]):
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
        if any(marker in q for marker in generic_semester_queries):
            return False
        subject_text = extract_subject_query_text(question)
        return len(subject_text.split()) >= 1

    return False


def requested_subject_fields(question):
    q = question.lower()
    fields = []
    if any(keyword in q for keyword in ["credit", "credits"]):
        fields.append("credits")
    if any(keyword in q for keyword in ["ltp", "l-t-p"]):
        fields.append("ltp")
    if any(keyword in q for keyword in ["semester", "sem"]):
        fields.append("semester")
    if any(keyword in q for keyword in ["course code", "code"]):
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
        match = re.search(pattern, q)
        if match:
            candidate = match.group(1).strip()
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


class QueryAnalyzer:
    def __init__(
        self,
        *,
        resolve_professor_from_history_fn,
        detect_response_language_fn,
        detect_query_intent_fn=detect_query_intent,
        detect_professors_fn=detect_professors,
        extract_year_from_question_fn=extract_year_from_question,
        rewrite_query_fn=rewrite_query_for_retrieval,
    ):
        self.resolve_professor_from_history_fn = resolve_professor_from_history_fn
        self.detect_response_language_fn = detect_response_language_fn
        self.detect_query_intent_fn = detect_query_intent_fn
        self.detect_professors_fn = detect_professors_fn
        self.extract_year_from_question_fn = extract_year_from_question_fn
        self.rewrite_query_fn = rewrite_query_fn

    def analyze(self, question, history=None):
        rewrite_result = self.rewrite_query_fn(question, history) if self.rewrite_query_fn else {}
        reframed_question = (rewrite_result.get("reframed_question") or question or "").strip()
        used_llm = rewrite_result.get("used_llm", False)
        original_normalized_question, original_corrections = normalize_query_keywords(
            question,
            allow_fuzzy=True,
        )
        normalized_question, corrections = normalize_query_keywords(
            reframed_question,
            allow_fuzzy=not used_llm,
        )
        resolved_question = self.resolve_professor_from_history_fn(normalized_question, history)
        intent_label = rewrite_result.get("intent_label", "AUTO")
        intent = intent_from_label(normalized_question, intent_label)
        search_scope = rewrite_result.get("search_scope", "AUTO")

        faculty_candidates = []
        should_detect_faculty = (
            not intent["skip_faculty_detection"]
            or has_faculty_intent_markers(original_normalized_question)
            or has_person_title_marker(question)
        )
        if should_detect_faculty:
            original_resolved_question = self.resolve_professor_from_history_fn(original_normalized_question, history)
            reframed_resolved_question = self.resolve_professor_from_history_fn(reframed_question, history)
            raw_resolved_question = self.resolve_professor_from_history_fn(question, history)
            candidate_inputs = [original_resolved_question, raw_resolved_question]
            for candidate_input in [reframed_resolved_question, resolved_question]:
                if candidate_input not in candidate_inputs:
                    candidate_inputs.append(candidate_input)
            faculty_candidates = merge_faculty_candidates(
                *[self.detect_professors_fn(candidate_input) for candidate_input in candidate_inputs if candidate_input]
            )

        repaired_rewrite = should_repair_faculty_rewrite(original_normalized_question, intent, faculty_candidates)
        if repaired_rewrite:
            intent_label = "PROF"
            search_scope = "FACULTY"
            intent = intent_from_label(original_normalized_question, intent_label)

        all_corrections = []
        seen_corrections = set()
        for correction in corrections + original_corrections:
            key = (correction.get("original"), correction.get("normalized"))
            if key in seen_corrections:
                continue
            seen_corrections.add(key)
            all_corrections.append(correction)

        low_confidence_corrections = [
            item
            for item in all_corrections
            if item.get("score", 1.0) < 0.93 and item.get("original", "").lower() != item.get("normalized", "").lower()
        ]

        retrieval_question = original_normalized_question if repaired_rewrite else (
            normalized_question if not used_llm else reframed_question
        )

        return {
            "original_question": question,
            "reframed_question": reframed_question,
            "rewrite_changed": reframed_question.lower() != (question or "").strip().lower(),
            "rewrite_used_llm": used_llm,
            "rewrite_model": rewrite_result.get("model"),
            "rewrite_error": rewrite_result.get("error"),
            "rewrite_repaired": repaired_rewrite,
            "intent_label": intent_label,
            "search_scope": search_scope,
            "subject_terms": rewrite_result.get("subject_terms", []),
            "match_mode": rewrite_result.get("match_mode", "any"),
            "normalized_question": normalized_question,
            "retrieval_question": retrieval_question,
            "resolved_question": resolved_question,
            "intent": intent,
            "corrections": all_corrections,
            "low_confidence_corrections": low_confidence_corrections,
            "faculty_candidates": faculty_candidates,
            "year": self.extract_year_from_question_fn(retrieval_question),
            "language": self.detect_response_language_fn(question),
        }


def analyze_user_query(
    question,
    history=None,
    *,
    resolve_professor_from_history_fn,
    detect_response_language_fn,
    rewrite_query_fn=rewrite_query_for_retrieval,
):
    analyzer = QueryAnalyzer(
        resolve_professor_from_history_fn=resolve_professor_from_history_fn,
        detect_response_language_fn=detect_response_language_fn,
        rewrite_query_fn=rewrite_query_fn,
    )
    return analyzer.analyze(question, history)
