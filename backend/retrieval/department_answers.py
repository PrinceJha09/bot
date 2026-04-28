import json
import os
import re

from rapidfuzz import fuzz

from config_loader import load_json_config
from query_analysis import (
    detect_program_intent,
    detect_requested_department,
    document_matches_program,
    extract_requested_semester,
    extract_subject_query_text,
    heading_matches_program_intent,
    is_btech_undergraduate_question,
    is_subject_attribute_query,
    normalize_course_text,
    requested_subject_fields,
    source_url_matches_program,
)
from response_utils import append_follow_up_question, localized_text


BACKEND_ROOT = os.path.dirname(os.path.dirname(__file__))
CHUNKS_FILE = os.path.join(BACKEND_ROOT, "knowledge", "department_chunks.jsonl")
DEPARTMENT_ANSWERS_CONFIG = load_json_config("department_answers.json")
SUPPORTED_SYLLABUS_DEPTS = set(DEPARTMENT_ANSWERS_CONFIG["supported_syllabus_depts"])


def _iter_department_chunks():
    if not os.path.exists(CHUNKS_FILE):
        return

    with open(CHUNKS_FILE, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def parse_syllabus_row_text(text):
    parts = [part.strip() for part in (text or "").split("|")]
    parsed = {}
    for part in parts:
        if ":" not in part:
            continue
        key, value = part.split(":", 1)
        parsed[key.strip().lower()] = value.strip()

    semester_raw = parsed.get("semester", "").strip()
    sem_match = re.search(r"\d+", semester_raw)
    semester = int(sem_match.group()) if sem_match else None

    return {
        "semester": semester,
        "semester_label": semester_raw,
        "course_code": parsed.get("course code", ""),
        "course": parsed.get("course", ""),
        "ltp": parsed.get("l-t-p", ""),
        "credits": parsed.get("credits", ""),
    }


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
    match = re.search(r"Document:\s*(https?://\S+)", text or "")
    if not match:
        return ""
    return match.group(1).strip()


def load_syllabus_rows_for_url(url):
    if not url:
        return []

    rows = []
    for item in _iter_department_chunks() or []:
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

    rows = []
    dept_code = dept_code.upper()
    for item in _iter_department_chunks() or []:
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

    rows = []
    sources = set()
    dept_code = dept_code.upper()
    for item in _iter_department_chunks() or []:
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


def load_acad_program_records_for_dept(dept_code):
    if not dept_code:
        return []

    items = []
    dept_code = dept_code.upper()
    for item in _iter_department_chunks() or []:
        if (item.get("dept") or "").upper() != dept_code:
            continue
        if (item.get("page_type") or "").lower() != "acadprogram":
            continue
        if (item.get("heading") or "").strip().lower() == "page":
            continue
        items.append(item)

    return items


def sort_acad_program_records(records):
    def rank(item):
        heading = (item.get("heading") or "").lower()
        if heading.startswith("b.tech in"):
            return (1, heading)
        if "dual degree" in heading or "integrated" in heading:
            return (2, heading)
        if heading.startswith("mca"):
            return (3, heading)
        if heading.startswith("m.tech"):
            return (4, heading)
        if heading.startswith("ph.d") or heading.startswith("phd"):
            return (5, heading)
        return (9, heading)

    return sorted(records, key=rank)


def summarize_acad_program_record(heading, text):
    txt = re.sub(r"\s+", " ", (text or "")).strip()
    txt = txt.replace("B. Tech.", "B.Tech").replace("M. Tech.", "M.Tech").replace("Ph. D", "Ph.D")

    degree_match = re.search(r"Degree:\s*(.+?)(?=\s+The admission\b|$)", txt, re.IGNORECASE)
    duration_match = re.search(r"\b(\d+-year)\b", txt, re.IGNORECASE)
    admission_match = re.search(r"is through\s+([^.]+?)(?:\.|$)", txt, re.IGNORECASE)

    parts = []
    if degree_match:
        degree = degree_match.group(1).strip()
        if degree:
            parts.append(degree)

    if duration_match:
        duration = duration_match.group(1).strip()
        if not parts or duration.lower() not in parts[0].lower():
            parts.append(f"{duration} program")

    if admission_match:
        admission = admission_match.group(1).strip()
        if admission:
            parts.append(f"Admission through {admission}")

    if "research based" in txt.lower():
        parts.append("Research-based")

    if parts:
        return "; ".join(parts) + "."

    sentences = re.split(r"(?<=[!?])\s+|(?<!\b[A-Z])\.(?!\s*[A-Z]\.)\s+", txt)
    first = next((sentence.strip() for sentence in sentences if sentence.strip()), "")
    return first + ("." if first and not first.endswith(".") else "")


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
        bits = [bit for bit in bits if not bit.endswith(": ")]

    answer = f"{row['course']}: " + " | ".join(bits)
    if source_url:
        answer += f"\n\nSources:\n- {source_url}"
    return answer


def build_academic_program_answer(question, results):
    requested_dept = detect_requested_department(question)
    program_intent = detect_program_intent(question)

    if not requested_dept:
        for result in results:
            row_dept = (result.get("dept") or "").upper()
            if row_dept:
                requested_dept = row_dept
                break

    if not requested_dept:
        return None

    records = load_acad_program_records_for_dept(requested_dept)
    if results:
        seen = {(item.get("heading") or "").strip() for item in records}
        for result in results:
            heading = (result.get("heading") or "").strip()
            url = result.get("url") or ""
            if not heading or heading.lower() == "page":
                continue
            if requested_dept and (result.get("dept") or "").upper() not in {"", requested_dept}:
                continue
            if "/acadprogram" not in url.lower():
                continue
            if heading in seen:
                continue
            seen.add(heading)
            records.append(result)

    filtered = []
    for record in records:
        heading = (record.get("heading") or "").strip()
        if not heading:
            continue
        if not heading_matches_program_intent(heading, program_intent):
            continue
        filtered.append(record)

    if not filtered:
        for record in load_acad_program_records_for_dept(requested_dept):
            heading = (record.get("heading") or "").strip()
            if heading and heading_matches_program_intent(heading, program_intent):
                filtered.append(record)

    if not filtered and program_intent != "any":
        label_map = {
            "btech": "B.Tech",
            "btech-ai-ds": "B.Tech AI&DS",
            "dual": "Dual degree",
            "dual-ds": "Dual degree Data Science",
            "mtech": "M.Tech",
            "mtech-ds": "M.Tech Data Science",
            "mca": "MCA",
            "phd": "Ph.D.",
        }
        label = label_map.get(program_intent, program_intent)
        return localized_text(
            question,
            f"I couldn't find indexed {label} program data for the {requested_dept} department.",
            f"मुझे {requested_dept} department के {label} programs indexed data में नहीं मिले।",
            f"Mujhe {requested_dept} department ke {label} programs indexed data me nahi mile.",
        )

    if not filtered:
        return localized_text(
            question,
            f"I couldn't find indexed academic program data for the {requested_dept} department.",
            f"मुझे {requested_dept} department के academic programs indexed data में नहीं मिले।",
            f"Mujhe {requested_dept} department ke academic programs indexed data me nahi mile.",
        )

    unique = []
    seen = set()
    for record in filtered:
        heading = (record.get("heading") or "").strip()
        if heading in seen:
            continue
        seen.add(heading)
        unique.append(record)

    unique = sort_acad_program_records(unique)
    heading_labels = {
        "btech": "B.Tech programs",
        "btech-ai-ds": "B.Tech AI&DS programs",
        "dual": "Dual degree programs",
        "dual-ds": "Dual degree Data Science programs",
        "mtech": "M.Tech programs",
        "mtech-ds": "M.Tech Data Science programs",
        "mca": "MCA programs",
        "phd": "Ph.D. programs",
        "any": "Academic programs",
    }

    heading_line = localized_text(
        question,
        f"{heading_labels.get(program_intent, 'Academic programs')} in {requested_dept}:",
        f"{requested_dept} में {heading_labels.get(program_intent, 'Academic programs')}:",
        f"{requested_dept} me {heading_labels.get(program_intent, 'Academic programs')}:",
    )
    lines = [heading_line]
    for record in unique:
        heading = (record.get("heading") or "").strip()
        summary = summarize_acad_program_record(heading, record.get("text", ""))
        if summary:
            lines.append(f"- {heading}: {summary}")
        else:
            lines.append(f"- {heading}")

    urls = sorted({record.get("url") for record in unique if record.get("url")})
    if urls:
        lines.append("")
        lines.append(localized_text(question, "Sources:", "स्रोत:", "Sources:"))
        for url in urls:
            lines.append(f"- {url}")

    return append_follow_up_question("\n".join(lines), question, "academic_program")


def build_department_content_answer(question, results):
    if not results:
        return None

    filtered = []
    seen = set()
    for result in results:
        text = re.sub(r"\s+", " ", (result.get("text") or "")).strip()
        if len(text) < 20:
            continue

        heading = (result.get("heading") or "Page").strip()
        key = ((result.get("url") or "").strip(), heading.lower(), text.lower())
        if key in seen:
            continue
        seen.add(key)
        filtered.append(
            {
                "heading": heading,
                "text": text,
                "url": (result.get("url") or "").strip(),
            }
        )

    if not filtered:
        return None

    top_items = filtered[:3]
    if len(top_items) == 1:
        item = top_items[0]
        answer = item["text"]
    else:
        lines = []
        for item in top_items:
            heading = item["heading"]
            text = item["text"]
            if heading and heading.lower() != "page":
                lines.append(f"{heading}: {text}")
            else:
                lines.append(text)
        answer = "\n\n".join(lines)

    urls = []
    seen_urls = set()
    for item in top_items:
        if item["url"] and item["url"] not in seen_urls:
            seen_urls.add(item["url"])
            urls.append(item["url"])

    if urls:
        answer += f"\n\n{localized_text(question, 'Sources:', 'स्रोत:', 'Sources:')}"
        for url in urls:
            answer += f"\n- {url}"

    return answer


def build_syllabus_answer(question, results):
    row_items = []
    source_url = ""
    source_urls = set()
    requested_dept = detect_requested_department(question)
    btech_ug_intent = is_btech_undergraduate_question(question)
    program_intent = detect_program_intent(question)
    requested_sem = extract_requested_semester(question)

    if requested_dept and requested_dept not in SUPPORTED_SYLLABUS_DEPTS:
        return localized_text(
            question,
            f"I couldn't find detailed indexed syllabus data for the {requested_dept} department yet.",
            f"मुझे {requested_dept} department का detailed syllabus अभी indexed format में नहीं मिला।",
            f"Mujhe {requested_dept} department ka detailed syllabus abhi indexed format me nahi mila.",
        )

    if is_subject_attribute_query(question):
        default_program = "btech"
        btech_rows, btech_sources = load_syllabus_rows_for_dept_program("CSE", default_program)
        subject_row, score = find_subject_row(btech_rows, question)
        if subject_row and score is not None and score >= 0.72:
            source = sorted(btech_sources)[0] if btech_sources else ""
            return format_subject_attribute_answer(subject_row, question, source)

        return localized_text(
            question,
            "I couldn't confidently find this subject in the B.Tech CSE syllabus. Which program should I check: B.Tech CSE, B.Tech AI&DS, Dual CS, Dual DS, MCA AI, MCA DS, or M.Tech?",
            "मुझे B.Tech CSE syllabus में यह subject confidently नहीं मिला। मैं कौन-सा program check करूं: B.Tech CSE, B.Tech AI&DS, Dual CS, Dual DS, MCA AI, MCA DS, या M.Tech?",
            "Mujhe B.Tech CSE syllabus me yeh subject confidently nahi mila. Kaunsa program check karun: B.Tech CSE, B.Tech AI&DS, Dual CS, Dual DS, MCA AI, MCA DS, ya M.Tech?",
        )

    preferred_source_url = ""
    candidate_source_urls = set()
    for result in results:
        if result.get("heading") != "Syllabus Document":
            continue
        row_dept = (result.get("dept") or "").upper()
        if requested_dept and row_dept and row_dept != requested_dept:
            continue
        if not document_matches_program(result.get("text", ""), program_intent):
            continue

        doc_url = extract_document_url_from_text(result.get("text", ""))
        if doc_url:
            candidate_source_urls.add(doc_url)
            if not preferred_source_url:
                preferred_source_url = doc_url

    for result in results:
        if result.get("heading") != "Syllabus Row":
            continue
        row_dept = (result.get("dept") or "").upper()
        if requested_dept and row_dept and row_dept != requested_dept:
            continue
        if not source_url_matches_program(result.get("url", ""), program_intent):
            continue
        if preferred_source_url and (result.get("url") or "") != preferred_source_url:
            continue

        parsed = parse_syllabus_row_text(result.get("text", ""))
        if (parsed["semester"] is None and not parsed["semester_label"]) or not parsed["course_code"]:
            continue
        row_items.append(parsed)
        if not source_url:
            source_url = result.get("url")
        if result.get("url"):
            source_urls.add(result.get("url"))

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
                return localized_text(
                    question,
                    f"I couldn't find indexed syllabus data for the {requested_dept} department.",
                    f"मुझे {requested_dept} department का syllabus indexed data में नहीं मिला।",
                    f"Mujhe {requested_dept} department ka syllabus indexed data me nahi mila.",
                )
        else:
            return None

    if candidate_source_urls:
        full_rows = []
        full_sources = []
        for url in sorted(candidate_source_urls):
            if not source_url_matches_program(url, program_intent):
                continue
            rows = load_syllabus_rows_for_url(url)
            if rows:
                full_rows.extend(rows)
                full_sources.append(url)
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
            row
            for row in row_items
            if row["semester"] in {1, 2, 3, 4, 5, 6, 7, 8}
            and re.match(r"^[A-Z]{2,6}\d{5,7}$", row["course_code"] or "")
        ]
        semester_coverage = {row["semester"] for row in row_items}
        if requested_dept and len(semester_coverage) < 3:
            dept_rows = load_syllabus_rows_for_dept(requested_dept)
            dept_rows = [
                row
                for row in dept_rows
                if row["semester"] in {1, 2, 3, 4, 5, 6, 7, 8}
                and re.match(r"^[A-Z]{2,6}\d{5,7}$", row["course_code"] or "")
            ]
            if dept_rows:
                row_items = dept_rows
        if not row_items:
            return localized_text(
                question,
                "I couldn't find indexed B.Tech undergraduate core semester rows.",
                "मुझे B.Tech undergraduate core semester rows indexed data में नहीं मिले।",
                "Mujhe B.Tech undergraduate core semester rows indexed data me nahi mile.",
            )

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
            row
            for row in row_items
            if row["semester"] == requested_sem and not is_placeholder_elective_row(row)
        ]
        if not row_items:
            sem_missing_msg = localized_text(
                question,
                f"I couldn't find indexed syllabus data for Semester {requested_sem}.",
                f"मुझे Semester {requested_sem} का syllabus indexed data में नहीं मिला।",
                f"Mujhe Semester {requested_sem} ka syllabus indexed data me nahi mila.",
            )
            if source_url:
                return (
                    f"{sem_missing_msg}\n\n"
                    f"{localized_text(question, 'Sources:', 'स्रोत:', 'Sources:')}\n- {source_url}"
                )
            return sem_missing_msg

    row_items = [row for row in row_items if not is_placeholder_elective_row(row)]

    seen = set()
    unique_rows = []
    for row in row_items:
        key = (row["semester"], row["course_code"], row["course"], row["ltp"], row["credits"])
        if key in seen:
            continue
        seen.add(key)
        unique_rows.append(row)

    unique_rows.sort(key=lambda row: ((row["semester"] or 999), row["course_code"]))
    grouped = {}
    for row in unique_rows:
        grouped.setdefault(row["semester"], []).append(row)

    lines = []
    for sem in sorted(grouped.keys(), key=lambda value: (value is None, value if isinstance(value, int) else 999)):
        lines.append(localized_text(question, f"Semester {sem}:", f"Semester {sem}:", f"Semester {sem}:"))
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
            lines.append(
                localized_text(
                    question,
                    f"Elective note: Semester {sem} also has elective slot(s): {slot_names}. Ask if you want the elective list.",
                    f"Elective note: Semester {sem} में elective slot(s) भी हैं: {slot_names}. अगर चाहिए तो elective list पूछ सकते हैं।",
                    f"Elective note: Semester {sem} me elective slot(s) bhi hain: {slot_names}. Agar chahiye to elective list puch sakte hain.",
                )
            )
        lines.append("")

    if requested_sem is not None and elective_groups:
        elective_labels = ", ".join(sorted(elective_groups.keys()))
        lines.append(
            localized_text(
                question,
                f"Note: {elective_labels} are elective lists, not Semester {requested_sem}. If you want, ask for the elective list separately.",
                f"Note: {elective_labels} elective lists हैं, Semester {requested_sem} नहीं। अगर चाहिए तो elective list अलग से पूछ सकते हैं।",
                f"Note: {elective_labels} elective lists hain, Semester {requested_sem} nahi. Agar chahiye to elective list alag se puch sakte hain.",
            )
        )
    elif requested_sem is None and elective_groups:
        elective_labels = ", ".join(sorted(elective_groups.keys()))
        lines.append(
            localized_text(
                question,
                f"Note: This program also has elective list(s) {elective_labels}. If you want, ask for the elective list separately.",
                f"Note: इस program में elective list(s) {elective_labels} भी हैं। अगर चाहिए तो elective list अलग से पूछ सकते हैं।",
                f"Note: Is program me elective list(s) {elective_labels} bhi hain. Agar chahiye to elective list alag se puch sakte hain.",
            )
        )

    answer = "\n".join(lines).strip()
    if source_urls:
        source_lines = "\n".join(f"- {url}" for url in sorted(source_urls))
        answer += f"\n\n{localized_text(question, 'Sources:', 'स्रोत:', 'Sources:')}\n{source_lines}"
    elif source_url:
        answer += f"\n\n{localized_text(question, 'Sources:', 'स्रोत:', 'Sources:')}\n- {source_url}"
    return answer
