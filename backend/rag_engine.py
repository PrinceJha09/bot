import json

from gemini_client import DEFAULT_GEMINI_MODEL, generate_gemini_text, gemini_available
from prof_detector import detect_professors
from query_analysis import (
    analyze_user_query,
    build_clarification_prompt,
    is_department_question,
)
from response_utils import append_follow_up_question, detect_response_language, localized_text
from retrieval.department_answers import (
    build_academic_program_answer,
    build_department_content_answer,
    build_syllabus_answer,
)
from retrieval.department_retriever import retrieve_department_context
from retrieval.faculty_retriever import (
    answer_main_cache_count_query,
    answer_responsibility_query,
    format_subject_listing_answer,
    is_broad_subject_listing_query,
    retrieve_subject_faculty_matches,
    retrieve_faculty_context,
    retrieve_subject_from_detailed_api,
    retrieve_subject_from_main_api,
    retrieve_subject_listing_from_main_api,
)
from retrieval.facilities_retriever import retrieve_facilities_context
from retrieval.student_retriever import retrieve_student_context

def resolve_professor_from_history(question, history):
    if not history:
        return question

    lower_q = (question or "").lower()

    if "both" in lower_q or "compare" in lower_q:
        professors = []
        for candidate in detect_professors(question):
            name = candidate["name"]
            if name not in professors:
                professors.append(name)

        for item in reversed(history):
            text = item.get("text") or item.get("msg", "")
            for candidate in detect_professors(text):
                name = candidate["name"]
                if name not in professors:
                    professors.append(name)
                if len(professors) == 2:
                    break
            if len(professors) == 2:
                break

        if len(professors) >= 2:
            return question + f" of {professors[0]} and {professors[1]}"

    if detect_professors(question):
        return question

    for item in reversed(history):
        text = item.get("text") or item.get("msg", "")
        candidates = detect_professors(text)
        if candidates:
            return question + f" about {candidates[0]['name']}"

    return question


def choose_knowledge_path(question, faculty_candidates, department_results):
    if not department_results and faculty_candidates:
        return "faculty"

    if department_results and not faculty_candidates:
        return "department"

    if not faculty_candidates and not department_results:
        return "none"

    top_faculty_score = faculty_candidates[0]["score"]
    top_dept_score = department_results[0]["score"]

    if is_department_question(question) and top_dept_score >= 4:
        return "department"

    if top_faculty_score >= 0.72 and not is_department_question(question):
        return "faculty"

    if top_dept_score >= 5:
        return "department"

    return "faculty"


def build_context(results):
    context_lines = []
    for index, result in enumerate(results, start=1):
        source = result.get("source", "unknown")
        heading = result.get("heading") or "section"
        text = (result.get("text") or "").strip()
        url = result.get("url") or ""

        if len(text) > 1100:
            text = text[:1100] + "..."

        context_lines.append(f"[{index}] source={source} heading={heading} url={url}\n{text}")

    return "\n\n".join(context_lines)


def filter_department_results_by_hint(results, dept_hint):
    if not dept_hint:
        return results
    return [result for result in results if (result.get("dept") or "").upper() == dept_hint.upper()]


def build_sources_block(results):
    seen = set()
    lines = []
    for result in results:
        url = result.get("url") or ""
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


def log_gemini_request(model, original_question, rewritten_question, context, history_text, prompt):
    payload = {
        "model": model,
        "contents": prompt,
    }

    print("\n" + "=" * 80)
    print("GEMINI REQUEST DEBUG")
    print("=" * 80)
    print("MODEL:")
    print(model)
    print("\nORIGINAL QUESTION:")
    print(original_question)
    print("\nREWRITTEN QUESTION:")
    print(rewritten_question)
    print("\nHISTORY SENT TO GEMINI:")
    print(history_text.strip() or "(empty)")
    print("\nCONTEXT SENT TO GEMINI:")
    print(context or "(empty)")
    print("\nFINAL PROMPT SENT TO GEMINI:")
    print(prompt.strip())
    print("\nPAYLOAD SENT TO GEMINI:")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print("=" * 80)


def generate_final_answer(original_question, rewritten_question, context, history=None):
    history_text = ""
    if history:
        for item in history[-6:]:
            role = item.get("role")
            text = item.get("text") or item.get("msg", "")
            history_text += f"{role}: {text}\n"

    rewritten_question = (rewritten_question or original_question or "").strip()
    original_question = (original_question or rewritten_question or "").strip()

    prompt = f"""
You are an intelligent NIT Patna assistant.

PRIMARY QUESTION TO ANSWER:
{rewritten_question}

ORIGINAL USER QUESTION:
{original_question}

NOTE:
- The primary question is the rewritten question above.
- The original user wording is provided only for nuance.
- Answer the rewritten question using only the indexed context.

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

    model_name = DEFAULT_GEMINI_MODEL
    log_gemini_request(
        model=model_name,
        original_question=original_question,
        rewritten_question=rewritten_question,
        context=context,
        history_text=history_text,
        prompt=prompt,
    )

    if not gemini_available():
        raise RuntimeError("GEMINI_KEY is not configured.")

    return generate_gemini_text(prompt, model=model_name)


def answer_question(question, history=None):
    print("\nUSER QUESTION:", question)

    analysis = analyze_user_query(
        question,
        history,
        resolve_professor_from_history_fn=resolve_professor_from_history,
        detect_response_language_fn=detect_response_language,
    )
    intent = analysis["intent"]
    print(
        "QUERY ANALYSIS DEBUG:",
        json.dumps(
            {
                "reframed_question": analysis["reframed_question"],
                "intent_label": analysis["intent_label"],
                "search_scope": analysis["search_scope"],
                "subject_terms": analysis["subject_terms"],
                "match_mode": analysis["match_mode"],
                "rewrite_changed": analysis["rewrite_changed"],
                "rewrite_used_llm": analysis["rewrite_used_llm"],
                "rewrite_error": analysis["rewrite_error"],
                "rewrite_repaired": analysis.get("rewrite_repaired", False),
                "normalized_question": analysis["normalized_question"],
                "corrections": analysis["corrections"],
                "intent": intent,
                "year": analysis["year"],
                "language": analysis["language"],
            },
            ensure_ascii=False,
        ),
    )

    processed_question = analysis["retrieval_question"] or analysis["normalized_question"]
    reframed_question = analysis["reframed_question"] or processed_question
    semantic_question = processed_question if analysis.get("rewrite_repaired") else (reframed_question or processed_question or question)
    search_scope = analysis["search_scope"]
    subject_search_hints = {
        "subject_terms": analysis.get("subject_terms", []),
        "match_mode": analysis.get("match_mode", "any"),
    }
    academic_program_query = intent["academic_program_query"]
    syllabus_query = intent["syllabus_query"]

    if intent["skip_faculty_detection"]:
        print(f"Skipping faculty detection for {intent['primary_intent']} query.")
        faculty_candidates = []
    else:
        faculty_candidates = analysis["faculty_candidates"]

    department_top_k = 220 if syllabus_query else (40 if academic_program_query else (20 if intent["route"] == "department" else 6))
    department_results = retrieve_department_context(processed_question, top_k=department_top_k, min_score=2)
    if intent["route"] == "department" and intent.get("dept_hint"):
        department_results = filter_department_results_by_hint(department_results, intent["dept_hint"])
    facilities_results = []
    if intent["route"] == "facilities" or search_scope == "GENERAL":
        facilities_results = retrieve_facilities_context(processed_question, top_k=8, min_score=2)
    student_results = []
    if intent["route"] == "student" or search_scope == "GENERAL":
        student_results = retrieve_student_context(processed_question, top_k=8, min_score=2)

    if search_scope == "GENERAL" and intent["route"] == "facilities" and student_results and not facilities_results:
        intent["route"] = "student"

    responsibility_answer = answer_responsibility_query(processed_question)
    if responsibility_answer:
        return append_follow_up_question(responsibility_answer, question, "faculty")

    count_answer = answer_main_cache_count_query(processed_question, faculty_candidates)
    if count_answer:
        return append_follow_up_question(count_answer, question, "faculty")

    if intent["route"] != "auto":
        path = intent["route"]
    else:
        path = choose_knowledge_path(processed_question, faculty_candidates, department_results)

    force_subject_flow = analysis["intent_label"] == "SUBJECT" or search_scope == "FACULTY"
    if not syllabus_query and intent["subject_query"] and (force_subject_flow or not has_strong_faculty_match(faculty_candidates)):
        direct_faculty_subject_matches = retrieve_subject_faculty_matches(
            processed_question,
            top_k=10,
            search_hints=subject_search_hints,
        )
        if direct_faculty_subject_matches:
            return append_follow_up_question(
                format_subject_listing_answer(
                    semantic_question,
                    direct_faculty_subject_matches,
                    search_hints=subject_search_hints,
                ),
                question,
                "subject",
            )

        if is_broad_subject_listing_query(processed_question):
            subject_main = retrieve_subject_listing_from_main_api(processed_question, search_hints=subject_search_hints)
            if subject_main:
                return append_follow_up_question(
                    format_subject_listing_answer(semantic_question, subject_main, search_hints=subject_search_hints),
                    question,
                    "subject",
                )

        subject_main = retrieve_subject_from_main_api(processed_question, top_k=8, min_score=2, search_hints=subject_search_hints)
        if subject_main:
            context = build_context(subject_main)
            answer = generate_final_answer(question, semantic_question, context, history)
            return append_follow_up_question(answer + build_sources_block(subject_main), question, "subject")

        subject_detailed = retrieve_subject_from_detailed_api(processed_question, top_k=8, min_score=2, search_hints=subject_search_hints)
        if subject_detailed:
            context = build_context(subject_detailed)
            answer = generate_final_answer(question, semantic_question, context, history)
            return append_follow_up_question(answer + build_sources_block(subject_detailed), question, "subject")

        return localized_text(
            question,
            "I couldn't find relevant information for this subject in either the main API or the detailed API.",
            "मुझे इस subject के लिए main API और detailed API दोनों में relevant info नहीं मिला।",
            "Mujhe is subject ke liye main API aur detailed API dono me relevant info nahi mila.",
        )

    if path == "department":
        context_results = department_results
    elif path == "facilities":
        context_results = facilities_results
    elif path == "student":
        context_results = student_results
    elif path == "faculty":
        if should_clarify_faculty(faculty_candidates):
            names = [candidate["name"] for candidate in faculty_candidates[:2]]
            return f"Do you mean {names[0]} or {names[1]}?"

        if not faculty_candidates:
            if department_results:
                context_results = department_results
            else:
                return localized_text(
                    question,
                    "I couldn't find relevant information. Could you ask with a bit more detail?",
                    "मुझे relevant info नहीं मिला। क्या आप थोड़ा और detail में पूछेंगे?",
                    "Mujhe relevant info nahi mila. Kya aap thoda aur detail me puchenge?",
                )
        else:
            context_results = retrieve_faculty_context(processed_question, faculty_candidates[0])
            if not context_results and department_results:
                context_results = department_results
    else:
        return localized_text(
            question,
            "I couldn't find relevant information. Could you ask with a bit more detail?",
            "मुझे relevant info नहीं मिला। क्या आप थोड़ा और detail में पूछेंगे?",
            "Mujhe relevant info nahi mila. Kya aap thoda aur detail me puchenge?",
        )

    if path == "department" and syllabus_query:
        syllabus_answer = build_syllabus_answer(semantic_question, context_results)
        if syllabus_answer:
            return append_follow_up_question(syllabus_answer, question, "syllabus")

    if path == "department" and academic_program_query:
        academic_program_answer = build_academic_program_answer(semantic_question, context_results)
        if academic_program_answer:
            return append_follow_up_question(academic_program_answer, question, "academic_program")

    if path == "department":
        direct_department_answer = build_department_content_answer(semantic_question, context_results)
        if direct_department_answer:
            return append_follow_up_question(direct_department_answer, question, "department")

    if not context_results:
        clarification_prompt = build_clarification_prompt(question, analysis, localized_text)
        if clarification_prompt:
            return clarification_prompt
        if path == "department" and intent.get("dept_hint"):
            return localized_text(
                question,
                f"I couldn't find indexed department information for the {intent['dept_hint']} department.",
                f"मुझे {intent['dept_hint']} department की indexed information नहीं मिली।",
                f"Mujhe {intent['dept_hint']} department ki indexed information nahi mili.",
            )
        if path == "facilities":
            return localized_text(
                question,
                "I couldn't find indexed facilities information for that query.",
                "मुझे उस query के लिए indexed facilities information नहीं मिली।",
                "Mujhe us query ke liye indexed facilities information nahi mili.",
            )
        if path == "student":
            return localized_text(
                question,
                "I couldn't find indexed student-resource information for that query.",
                "मुझे उस query के लिए indexed student-resource information नहीं मिली।",
                "Mujhe us query ke liye indexed student-resource information nahi mili.",
            )
        return localized_text(
            question,
            "I couldn't find relevant information. Could you ask with a bit more detail?",
            "मुझे relevant info नहीं मिला। क्या आप थोड़ा और detail में पूछेंगे?",
            "Mujhe relevant info nahi mila. Kya aap thoda aur detail me puchenge?",
        )

    context = build_context(context_results)
    answer = generate_final_answer(question, semantic_question, context, history)
    follow_up_type = intent.get("primary_intent") if intent.get("primary_intent") in {
        "faculty",
        "subject",
        "syllabus",
        "academic_program",
        "department",
        "general",
    } else path
    return append_follow_up_question(answer + build_sources_block(context_results), question, follow_up_type)
