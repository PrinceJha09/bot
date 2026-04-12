import json
import os
import re
from collections import Counter

BACKEND_ROOT = os.path.dirname(os.path.dirname(__file__))
CHUNKS_FILE = os.path.join(BACKEND_ROOT, "knowledge", "department_chunks.jsonl")

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "to", "of", "for", "in", "on", "at",
    "what", "which", "who", "where", "when", "how", "tell", "me", "about", "do", "does",
    "can", "you", "please", "and", "or", "from", "with", "by", "it", "this", "that", "be",
}

DEPT_HINTS = {
    "CSE": ["cse", "computer science", "ai", "data science", "mca"],
    "ECE": ["ece", "electronics", "communication"],
    "EE": ["ee", "electrical"],
    "ME": ["me", "mechanical"],
    "CE": ["ce", "civil"],
    "AR": ["architecture", "planning", "ar"],
    "CHE": ["chemical"],
    "PHY": ["physics", "materials"],
    "HSS": ["humanities", "social sciences"],
    "MA": ["mathematics", "computing"],
    "MAE": ["mechatronics", "automation"],
}

PROGRAM_HINTS = {
    "btech-ai-ds": ["ai ds", "ai&ds", "ai and ds", "artificial intelligence and data science", "aids"],
    "dual-ds": ["dual ds", "dual degree ds", "dual degree data science", "integrated data science"],
    "mtech-ds": ["mtech ds", "m.tech ds", "mtech in ds", "m.tech in ds", "data science and engineering", "dse"],
    "btech": ["btech cse", "b.tech cse", "btech in cse", "b.tech in cse", "computer science and engineering"],
    "dual": ["dual", "integrated"],
    "mtech": ["mtech", "m.tech"],
    "mca": ["mca"],
    "phd": ["phd"],
}


_chunks_cache = None


def _tokenize(text):
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def _load_chunks(path=CHUNKS_FILE):
    global _chunks_cache

    if _chunks_cache is not None:
        return _chunks_cache

    if not os.path.exists(path):
        _chunks_cache = []
        return _chunks_cache

    chunks = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            item["_tokens"] = _tokenize(item.get("text", ""))
            search_blob = " ".join(
                [
                    item.get("heading", ""),
                    item.get("text", ""),
                    item.get("dept", ""),
                    item.get("page_type", ""),
                    item.get("program_slug", ""),
                ]
            )
            item["_search_tokens"] = _tokenize(search_blob)
            chunks.append(item)

    _chunks_cache = chunks
    return chunks


def _detect_dept_hint(question):
    q = (question or "").lower()
    for dept, hints in DEPT_HINTS.items():
        if any(h in q for h in hints):
            return dept
    return None


def _detect_program_slug(question):
    q = (question or "").lower()
    for slug, hints in PROGRAM_HINTS.items():
        if any(h in q for h in hints):
            return slug
    return None


def retrieve_department_context(question, top_k=6, min_score=2):
    chunks = _load_chunks()
    if not chunks:
        return []

    q_tokens = _tokenize(question)
    if not q_tokens:
        return []

    q_counter = Counter(q_tokens)
    q_text = " ".join(q_tokens)
    dept_hint = _detect_dept_hint(question)
    q_lower = (question or "").lower()
    syllabus_intent = any(
        k in q_lower
        for k in [
            "syllabus",
            "semester",
            "course code",
            "credits",
            "ltp",
            "l-t-p",
            "undergraduate",
            "btech",
            "b.tech",
        ]
    )
    acad_program_intent = any(
        k in q_lower
        for k in [
            "academic program",
            "academic programs",
            "acad program",
            "acad programs",
            "programs offered",
            "what programs",
            "which programs",
        ]
    ) and not syllabus_intent
    btech_intent = any(k in q_lower for k in ["btech", "b.tech", "undergraduate", "4 year", "4-year"])
    mtech_intent = any(k in q_lower for k in ["mtech", "m.tech"])
    mca_intent = "mca" in q_lower
    dual_intent = any(k in q_lower for k in ["dual", "integrated"])
    phd_intent = "phd" in q_lower
    program_slug = _detect_program_slug(question)

    scored = []
    for chunk in chunks:
        c_tokens = chunk.get("_search_tokens") or chunk.get("_tokens", [])
        heading = (chunk.get("heading") or "").lower()
        page_type = (chunk.get("page_type") or "").lower()
        url = (chunk.get("url") or "").lower()
        chunk_program_slug = (chunk.get("program_slug") or "").lower()

        if not c_tokens and not url:
            continue

        c_counter = Counter(c_tokens)
        overlap = sum(min(q_counter[t], c_counter[t]) for t in q_counter)

        url_intent_hit = False
        if syllabus_intent:
            if btech_intent and "btech" in url:
                url_intent_hit = True
            if mtech_intent and "mtech" in url:
                url_intent_hit = True
            if mca_intent and "mca" in url:
                url_intent_hit = True
            if dual_intent and "dual" in url:
                url_intent_hit = True
            if phd_intent and "phd" in url:
                url_intent_hit = True

        if overlap == 0 and not url_intent_hit:
            continue
        if overlap == 0 and url_intent_hit:
            overlap = 1

        score = overlap

        haystack = " ".join(c_tokens)
        if q_text and q_text in haystack:
            score += 2

        if any(k in heading for k in ["program", "curriculum", "mission", "vision", "lab", "faculty"]):
            score += 1

        if any(k in page_type for k in ["acadprogram", "about", "faculty", "lab", "journal", "conference", "project"]):
            score += 1

        if acad_program_intent:
            if "acadprogram" in page_type:
                score += 8
            if "syllabus" in page_type:
                score -= 3

        if syllabus_intent:
            if "syllabus" in page_type or "/syllabus/" in url:
                score += 5
            if "table row" in heading or "syllabus row" in heading:
                score += 4
            if any(k in haystack for k in ["course code", "credits", "semester", "l-t-p"]):
                score += 3
            if btech_intent and "/syllabus/btech" in url and "btech-old" not in url:
                score += 6
            if btech_intent and any(x in url for x in ["/syllabus/dual", "ai-ds", "mtech", "mca"]):
                score -= 4
            if mtech_intent:
                if "mtech" in url or "m.tech" in haystack:
                    score += 6
                if "btech" in url:
                    score -= 3
            if mca_intent:
                if "mca" in url or "mca" in haystack:
                    score += 6
                if "mtech" in url:
                    score -= 2
            if dual_intent:
                if "dual" in url or "integrated" in haystack:
                    score += 6
            if phd_intent:
                if "phd" in url or "phd" in haystack:
                    score += 6

            if program_slug:
                if chunk_program_slug == program_slug:
                    score += 9
                elif program_slug in url:
                    score += 7
                elif program_slug == "btech" and chunk_program_slug.startswith("btech-"):
                    score += 2
                elif program_slug == "dual" and chunk_program_slug.startswith("dual-"):
                    score += 2
                elif chunk_program_slug and chunk_program_slug != program_slug:
                    score -= 4

        if dept_hint and (chunk.get("dept") or "").upper() == dept_hint:
            score += 3

        scored.append((score, chunk))

    scored.sort(key=lambda x: x[0], reverse=True)

    results = []
    for score, chunk in scored[:top_k]:
        if score < min_score:
            continue
        results.append({
            "score": score,
            "text": chunk.get("text", ""),
            "url": chunk.get("url", ""),
            "heading": chunk.get("heading", ""),
            "dept": chunk.get("dept", ""),
            "program_slug": chunk.get("program_slug", ""),
            "source": "department_site",
        })

    return results
