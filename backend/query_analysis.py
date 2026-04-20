import re

from rapidfuzz import fuzz


KEYWORD_NORMALIZATION_GROUPS = {
    "journal": ["journal", "jrnal", "jurnal", "jounral", "jurnl", "jornal"],
    "journals": ["journals", "jrnals", "journels", "jounrals"],
    "publication": ["publication", "publcation", "pubication", "publiction", "publikcation"],
    "publications": ["publications", "publcations", "pubications", "publictions"],
    "paper": ["paper", "papr", "ppr"],
    "papers": ["papers", "paprs", "pprs"],
    "conference": ["conference", "confrence", "conferance", "confarence"],
    "conferences": ["conferences", "confrences", "conferances"],
    "syllabus": ["syllabus", "sylabus", "syllbus", "sylbus"],
    "semester": ["semester", "semster", "semestr", "sem"],
    "course": ["course", "cours", "cors", "crse"],
    "courses": ["courses", "courss", "corses"],
    "program": ["program", "programme", "prgram", "progrm"],
    "programs": ["programs", "programmes", "prgrams", "progrms"],
    "faculty": ["faculty", "facuty", "faculity", "faclty"],
    "department": ["department", "departmant", "departmnt", "dept"],
    "research": ["research", "reserch", "reseach", "reasearch"],
    "interest": ["interest", "intrest", "intrst"],
    "interests": ["interests", "intrests", "intrsts"],
    "compare": ["compare", "compar", "comapre"],
    "comparison": ["comparison", "comparision", "comparson"],
    "email": ["email", "mail", "e-mail"],
    "contact": ["contact", "cntact"],
    "phone": ["phone", "fone", "phn"],
    "teacher": ["teacher", "techer"],
    "teachers": ["teachers", "techers"],
    "teach": ["teach", "teac"],
    "teaches": ["teaches", "teachs"],
    "teaching": ["teaching", "teachng"],
    "lab": ["lab", "labb"],
    "labs": ["labs", "labss"],
    "overview": ["overview", "overvew"],
    "admission": ["admission", "admisson", "admision"],
    "btech": ["btech", "b.tech", "btch"],
    "mtech": ["mtech", "m.tech", "mtch"],
    "mca": ["mca"],
    "phd": ["phd", "ph.d", "phd."],
    "dual": ["dual", "duel"],
    "integrated": ["integrated", "integerated", "integratd"],
}

KEYWORD_NORMALIZATION_LEXICON = {}
for canonical, variants in KEYWORD_NORMALIZATION_GROUPS.items():
    for variant in variants:
        KEYWORD_NORMALIZATION_LEXICON[variant] = canonical

NORMALIZATION_EXEMPT_TOKENS = {
    "cse", "ece", "ee", "ce", "me", "mae", "che", "phy", "hss", "ma", "ar",
}


def normalize_keyword_token(token):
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

    if not re.fullmatch(r"[a-zA-Z][a-zA-Z\.\-]*", raw):
        return raw, None
    if lowered in NORMALIZATION_EXEMPT_TOKENS:
        return raw, None
    if len(lowered) < 4:
        return raw, None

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


def normalize_query_keywords(question):
    tokens = re.findall(r"\d+(?:st|nd|rd|th)?|[A-Za-z][A-Za-z\.\-]*|[^\w\s]+|\s+", question or "")
    normalized_parts = []
    corrections = []

    for token in tokens:
        if token.isspace() or re.fullmatch(r"[^\w\s]+", token) or re.fullmatch(r"\d+(?:st|nd|rd|th)?", token):
            normalized_parts.append(token)
            continue

        normalized, correction = normalize_keyword_token(token)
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


class QueryAnalyzer:
    def __init__(
        self,
        *,
        resolve_professor_from_history_fn,
        detect_query_intent_fn,
        detect_professors_fn,
        extract_year_from_question_fn,
        detect_response_language_fn,
    ):
        self.resolve_professor_from_history_fn = resolve_professor_from_history_fn
        self.detect_query_intent_fn = detect_query_intent_fn
        self.detect_professors_fn = detect_professors_fn
        self.extract_year_from_question_fn = extract_year_from_question_fn
        self.detect_response_language_fn = detect_response_language_fn

    def analyze(self, question, history=None):
        normalized_question, corrections = normalize_query_keywords(question)
        resolved_question = self.resolve_professor_from_history_fn(normalized_question, history)
        intent = self.detect_query_intent_fn(normalized_question)

        faculty_candidates = []
        if not intent["skip_faculty_detection"]:
            raw_resolved_question = self.resolve_professor_from_history_fn(question, history)
            faculty_candidates = merge_faculty_candidates(
                self.detect_professors_fn(raw_resolved_question),
                self.detect_professors_fn(resolved_question) if resolved_question != raw_resolved_question else [],
            )

        low_confidence_corrections = [
            item for item in corrections
            if item.get("score", 1.0) < 0.93 and item.get("original", "").lower() != item.get("normalized", "").lower()
        ]

        return {
            "original_question": question,
            "normalized_question": normalized_question,
            "resolved_question": resolved_question,
            "intent": intent,
            "corrections": corrections,
            "low_confidence_corrections": low_confidence_corrections,
            "faculty_candidates": faculty_candidates,
            "year": self.extract_year_from_question_fn(normalized_question),
            "language": self.detect_response_language_fn(question),
        }
