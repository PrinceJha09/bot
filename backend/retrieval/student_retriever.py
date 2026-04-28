import json
import os
import re
from collections import Counter

from config_loader import load_json_config

BACKEND_ROOT = os.path.dirname(os.path.dirname(__file__))
CHUNKS_FILE = os.path.join(BACKEND_ROOT, "knowledge", "student_chunks.jsonl")
STUDENT_RETRIEVER_CONFIG = load_json_config("student_retriever.json")

STOPWORDS = set(STUDENT_RETRIEVER_CONFIG["stopwords"])
STUDENT_HINTS = STUDENT_RETRIEVER_CONFIG["student_hints"]

_chunks_cache = None


def _tokenize(text):
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    return [token for token in tokens if token not in STOPWORDS and len(token) > 1]


def _load_chunks(path=CHUNKS_FILE):
    global _chunks_cache

    if _chunks_cache is not None:
        return _chunks_cache

    if not os.path.exists(path):
        _chunks_cache = []
        return _chunks_cache

    chunks = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            search_blob = " ".join(
                [
                    item.get("title", ""),
                    item.get("heading", ""),
                    item.get("text", ""),
                    item.get("student_slug", ""),
                    item.get("page_type", ""),
                    item.get("url", ""),
                ]
            )
            item["_search_tokens"] = _tokenize(search_blob)
            chunks.append(item)

    _chunks_cache = chunks
    return chunks


def _detect_student_slug(question):
    q = (question or "").lower()
    for slug, hints in STUDENT_HINTS.items():
        if slug == "Student":
            continue
        if any(hint in q for hint in hints):
            return slug
    for hint in STUDENT_HINTS.get("Student", []):
        if hint in q:
            return "Student"
    return ""


def is_student_question(question):
    q = (question or "").lower()
    if "/student" in q:
        return True
    generic_markers = [
        "student resource",
        "student resources",
        "student activity",
        "student portal",
        "student section",
    ]
    if any(marker in q for marker in generic_markers):
        return True
    return bool(_detect_student_slug(question))


def _related_link_matches_request(raw_text, requested_slug, meaningful_q_tokens):
    raw_lower = (raw_text or "").lower()
    raw_tokens = set(_tokenize(raw_lower))

    if requested_slug:
        for hint in STUDENT_HINTS.get(requested_slug, []):
            if hint in raw_lower:
                return True

    return any(token in raw_tokens for token in meaningful_q_tokens)


def retrieve_student_context(question, top_k=8, min_score=2):
    chunks = _load_chunks()
    if not chunks:
        return []

    q_tokens = _tokenize(question)
    if not q_tokens:
        return []

    q_counter = Counter(q_tokens)
    q_text = " ".join(q_tokens)
    q_lower = (question or "").lower()
    meaningful_q_tokens = [
        token for token in q_tokens
        if token not in {"student", "students", "resource", "resources", "center", "centre"}
    ]
    requested_slug = _detect_student_slug(question)

    scored = []
    for chunk in chunks:
        c_tokens = chunk.get("_search_tokens") or []
        if not c_tokens:
            continue

        c_counter = Counter(c_tokens)
        overlap = sum(min(q_counter[token], c_counter[token]) for token in q_counter)
        score = overlap

        haystack = " ".join(c_tokens)
        heading = (chunk.get("heading") or "").lower()
        raw_text = (chunk.get("text") or "").lower()
        student_slug = (chunk.get("student_slug") or "").lower()

        if requested_slug and student_slug not in {requested_slug.lower(), "student"}:
            continue

        if "related link" in heading and "/student" not in raw_text:
            external_student_links = ["tatva", "exam.nitp", "mis.nitp", "docs.google"]
            if not any(marker in raw_text for marker in external_student_links):
                continue

        if "related link" in heading and not _related_link_matches_request(
            raw_text,
            requested_slug,
            meaningful_q_tokens,
        ):
            continue

        if q_text and q_text in haystack:
            score += 3

        if requested_slug:
            if requested_slug.lower() == student_slug:
                score += 8
            elif student_slug == "student":
                score += 3
            elif student_slug and requested_slug.lower() != student_slug:
                score -= 2

        for slug, hints in STUDENT_HINTS.items():
            if slug.lower() == student_slug and any(hint in q_lower for hint in hints):
                score += 4

        if any(keyword in heading for keyword in ["student", "club", "ragging", "scholarship", "nss", "cell"]):
            score += 1

        if score < min_score:
            continue
        scored.append((score, chunk))

    scored.sort(key=lambda item: (item[0], item[1].get("heading", "")), reverse=True)

    results = []
    for score, chunk in scored[:top_k]:
        results.append(
            {
                "score": score,
                "text": chunk.get("text", ""),
                "url": chunk.get("url", ""),
                "heading": chunk.get("heading", ""),
                "student_slug": chunk.get("student_slug", ""),
                "source": "student_site",
            }
        )

    return results
