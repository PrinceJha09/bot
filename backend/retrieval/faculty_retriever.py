import json
import re

from config_loader import load_json_config
from faculty_data import DETAIL_API, get_detailed, get_main_cache, get_main_cache_faculty_by_email
from query_analysis import extract_year_from_question, is_subject_query, normalize_query_keywords
from utils.json_search import search_json

FACULTY_RETRIEVER_CONFIG = load_json_config("faculty_retriever.json")
SUBJECT_STOPWORDS = set(FACULTY_RETRIEVER_CONFIG["subject_stopwords"])
SUBJECT_ALIASES = FACULTY_RETRIEVER_CONFIG["subject_aliases"]
COUNT_FIELD_HINTS = FACULTY_RETRIEVER_CONFIG["count_field_hints"]
RESPONSIBILITY_HINTS = FACULTY_RETRIEVER_CONFIG["responsibility_hints"]


def is_publication_title_query(question):
    q = normalize_query_keywords(question or "")[0].lower()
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
            conference_name = (item.get("conference_name") or "").strip()
            text = f"Conference paper title: {title}"
            if conference_name:
                text += f" | Conference: {conference_name}"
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


def retrieve_faculty_context(question, professor):
    email = professor["email"]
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
    is_deep_query = any(keyword in question.lower() for keyword in deep_keywords)

    main_data = get_main_cache_faculty_by_email(email) or {}
    results = search_json(main_data, question)
    if results:
        best_score = results[0]["score"]
        if not is_deep_query and best_score >= 3:
            return [
                {
                    "source": "faculty_api",
                    "text": result["text"],
                    "score": result["score"],
                    "url": f"{DETAIL_API}{email}",
                    "heading": "faculty_data",
                }
                for result in results
            ]

    detailed_data = get_detailed(email)
    publication_context = build_publication_title_context(email, detailed_data, question)
    if publication_context:
        return publication_context

    if is_subject_query(question):
        subject_records = []
        seen_texts = set()

        for row in detailed_data.get("teaching_engagement") or []:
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

        research_interest = ((detailed_data.get("profile") or {}).get("research_interest") or "").strip()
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
            "text": result["text"],
            "score": result["score"],
            "url": f"{DETAIL_API}{email}",
            "heading": "faculty_data",
        }
        for result in results
    ]


def build_subject_terms(question):
    tokens = re.findall(r"[a-z0-9]+", (question or "").lower())
    terms = [token for token in tokens if token not in SUBJECT_STOPWORDS and (len(token) > 1 or token in SUBJECT_ALIASES)]
    phrases = []
    for term in terms:
        phrases.extend(SUBJECT_ALIASES.get(term, []))
    return terms, phrases


def build_adjacent_subject_phrases(question):
    tokens = re.findall(r"[a-z0-9]+", (question or "").lower())
    connector_words = {"and", "or", "both", "all"}
    phrase_tokens = []
    phrases = []

    def flush_phrase():
        if len(phrase_tokens) >= 2:
            phrases.append(" ".join(phrase_tokens))
        phrase_tokens.clear()

    for token in tokens:
        if token in SUBJECT_STOPWORDS or token in connector_words:
            flush_phrase()
            continue
        phrase_tokens.append(token)
    flush_phrase()

    return list(dict.fromkeys(phrases))


def build_subject_search_spec(question, search_hints=None):
    hint_terms = [str(term).strip() for term in (search_hints or {}).get("subject_terms", []) if str(term).strip()]
    match_mode = (search_hints or {}).get("match_mode", "any")
    match_mode = match_mode if match_mode in {"all", "any"} else "any"

    if hint_terms:
        concepts = []
        seen = set()
        for term in hint_terms:
            normalized = term.lower().strip()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            variants = [normalized]
            variants.extend(alias.lower() for alias in SUBJECT_ALIASES.get(normalized, []))
            concepts.append(
                {
                    "label": term,
                    "variants": list(dict.fromkeys(v for v in variants if v)),
                }
            )
        query_terms = [variant for concept in concepts for variant in concept["variants"]]
        return {
            "concepts": concepts,
            "match_mode": match_mode,
            "query_terms": list(dict.fromkeys(query_terms)),
            "display_terms": hint_terms,
        }

    adjacent_phrases = build_adjacent_subject_phrases(question)
    if adjacent_phrases:
        concepts = []
        for phrase in adjacent_phrases:
            concepts.append(
                {
                    "label": phrase,
                    "variants": [phrase],
                }
            )
        return {
            "concepts": concepts,
            "match_mode": match_mode,
            "query_terms": adjacent_phrases,
            "display_terms": adjacent_phrases,
        }

    terms, phrases = build_subject_terms(question)
    concepts = []
    seen = set()
    for term in terms:
        if term in seen:
            continue
        seen.add(term)
        variants = [term]
        variants.extend(alias.lower() for alias in SUBJECT_ALIASES.get(term, []))
        concepts.append(
            {
                "label": term,
                "variants": list(dict.fromkeys(v for v in variants if v)),
            }
        )

    query_terms = [variant for concept in concepts for variant in concept["variants"]]
    return {
        "concepts": concepts,
        "match_mode": match_mode,
        "query_terms": list(dict.fromkeys(query_terms)),
        "display_terms": [concept["label"] for concept in concepts],
    }


def _concept_match_details(text, search_spec, phrase_weight=4, token_weight=2):
    haystack = (text or "").lower()
    concepts = search_spec.get("concepts", [])
    if not haystack or not concepts:
        return False, 0, []

    score = 0
    matched_labels = []
    for concept in concepts:
        best_concept_score = 0
        for variant in concept["variants"]:
            if not variant:
                continue
            if variant in haystack:
                best_concept_score = max(best_concept_score, phrase_weight if " " in variant else token_weight)
        if best_concept_score > 0:
            matched_labels.append(concept["label"])
            score += best_concept_score

    if search_spec.get("match_mode") == "all":
        return len(matched_labels) == len(concepts), score, matched_labels
    return bool(matched_labels), score, matched_labels


def subject_score(text, search_spec):
    matched, score, _ = _concept_match_details(text, search_spec, phrase_weight=4, token_weight=2)
    return score if matched else 0


def retrieve_subject_from_main_api(question, top_k=6, min_score=2, search_hints=None):
    search_spec = build_subject_search_spec(question, search_hints=search_hints)
    if not search_spec["concepts"]:
        return []

    expanded_query = " ".join(search_spec["query_terms"])
    scored = []
    for professor in get_main_cache():
        email = professor.get("email")
        name = professor.get("name")
        if not email or not name:
            continue

        haystack = json.dumps(professor, ensure_ascii=False)
        score = subject_score(haystack, search_spec)
        if score < min_score:
            continue

        snippets = search_json(professor, expanded_query, top_k=2)
        snippet_text = " | ".join(snippet["text"] for snippet in snippets) if snippets else ""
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

    scored.sort(key=lambda item: (item["score"], item["text"]), reverse=True)
    if top_k is None:
        return scored
    return scored[:top_k]


def retrieve_subject_from_detailed_api(question, top_k=6, min_score=2, search_hints=None):
    search_spec = build_subject_search_spec(question, search_hints=search_hints)
    if not search_spec["concepts"]:
        return []

    expanded_query = " ".join(search_spec["query_terms"])
    scored = []
    for professor in get_main_cache():
        email = professor.get("email")
        name = professor.get("name")
        if not email or not name:
            continue

        detailed = get_detailed(email)
        if not detailed:
            continue

        haystack = json.dumps(detailed, ensure_ascii=False)
        score = subject_score(haystack, search_spec)
        if score < min_score:
            continue

        snippets = search_json(detailed, expanded_query, top_k=2)
        snippet_text = " | ".join(snippet["text"] for snippet in snippets) if snippets else ""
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

    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:top_k]


def subject_matches_research_interest(research_interest, search_spec):
    matched, score, _ = _concept_match_details(
        research_interest,
        search_spec,
        phrase_weight=5,
        token_weight=2,
    )
    return matched, score


def retrieve_subject_faculty_matches(question, top_k=10, search_hints=None):
    search_spec = build_subject_search_spec(question, search_hints=search_hints)
    if not search_spec["concepts"]:
        return []

    scored = []
    for professor in get_main_cache():
        if (professor.get("role") or "").upper() != "FACULTY":
            continue

        email = professor.get("email")
        name = professor.get("name")
        if not email or not name:
            continue

        evidences = []
        total_score = 0

        research_interest = (professor.get("research_interest") or "").strip()
        matched_research, research_score = subject_matches_research_interest(research_interest, search_spec)
        if matched_research and research_interest:
            total_score += research_score + 2
            evidences.append(f"research_interest {research_interest}")

        detailed = get_detailed(email)
        for row in detailed.get("teaching_engagement") or []:
            course_title = (row.get("course_title") or "").strip()
            if not course_title:
                continue
            matched_course, course_score, _ = _concept_match_details(
                course_title,
                search_spec,
                phrase_weight=6,
                token_weight=3,
            )
            if not matched_course:
                continue

            parts = [f"teaches {course_title}"]
            course_number = (row.get("course_number") or "").strip()
            semester = (row.get("semester") or "").strip()
            level = (row.get("level") or "").strip()
            years_offered = (row.get("years_offered") or "").strip()
            if course_number:
                parts.append(f"course code {course_number}")
            if semester:
                parts.append(f"semester {semester}")
            if level:
                parts.append(f"level {level}")
            if years_offered:
                parts.append(f"years {years_offered}")

            evidence = ", ".join(parts)
            if evidence not in evidences:
                evidences.append(evidence)
            total_score += course_score + 6

        if total_score <= 0 or not evidences:
            continue

        match_text = " ; ".join(evidences[:3])
        scored.append(
            {
                "source": "faculty_subject_search",
                "score": total_score,
                "text": f"Professor: {name} | Email: {email} | Match: {match_text}",
                "url": f"{DETAIL_API}{email}",
                "heading": "subject_match",
            }
        )

    scored.sort(key=lambda item: (item["score"], item["text"]), reverse=True)
    return scored[:top_k]


def retrieve_subject_listing_from_main_api(question, search_hints=None):
    search_spec = build_subject_search_spec(question, search_hints=search_hints)
    if not search_spec["concepts"]:
        return []

    scored = []
    for professor in get_main_cache():
        if (professor.get("role") or "").upper() != "FACULTY":
            continue

        email = professor.get("email")
        name = professor.get("name")
        research_interest = (professor.get("research_interest") or "").strip()
        if not email or not name or not research_interest:
            continue

        matched, score = subject_matches_research_interest(research_interest, search_spec)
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

    scored.sort(key=lambda item: (item["score"], item["text"]), reverse=True)
    return scored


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
    for professor in get_main_cache():
        if (professor.get("role") or "").upper() != "FACULTY":
            continue
        responsibility = (professor.get("academic_responsibility") or "").strip()
        if not responsibility:
            continue
        if matched_hint not in responsibility.lower():
            continue
        matches.append(
            {
                "name": professor.get("name", ""),
                "department": professor.get("department", ""),
                "responsibility": responsibility,
                "email": professor.get("email", ""),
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

    source_lines = "\n".join(f"- {DETAIL_API}{item['email']}" for item in matches if item.get("email"))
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
    professor = get_main_cache_faculty_by_email(faculty_candidates[0].get("email"))
    if not professor:
        return None

    raw_value = professor.get(field)
    if raw_value in (None, ""):
        return None

    name = professor.get("name", "This faculty member")
    value = str(raw_value).strip()
    answer = f"{name} has {value} {label}."
    email = professor.get("email")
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


def format_subject_listing_answer(question, results, search_hints=None):
    if not results:
        return "Mujhe is subject ke liye main API me relevant faculty nahi mile."

    search_spec = build_subject_search_spec(question, search_hints=search_hints)
    subject_label = " / ".join(search_spec["display_terms"]) or "this subject"
    lines = [f"{subject_label.title()} se related faculty:"]

    for item in results:
        text = item.get("text", "")
        pieces = [piece.strip() for piece in text.split("|")]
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

    source_lines = "\n".join(f"- {result['url']}" for result in results if result.get("url"))
    if source_lines:
        lines.append("")
        lines.append("Sources:")
        lines.append(source_lines)

    return "\n".join(lines)
