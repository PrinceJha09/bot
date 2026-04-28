import json
import os
import re
from collections import Counter

from config_loader import load_json_config

BACKEND_ROOT = os.path.dirname(os.path.dirname(__file__))
CHUNKS_FILE = os.path.join(BACKEND_ROOT, "knowledge", "facilities_chunks.jsonl")
FACILITIES_RETRIEVER_CONFIG = load_json_config("facilities_retriever.json")

STOPWORDS = set(FACILITIES_RETRIEVER_CONFIG["stopwords"])
FACILITY_HINTS = FACILITIES_RETRIEVER_CONFIG["facility_hints"]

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
                    item.get("facility_slug", ""),
                    item.get("page_type", ""),
                    item.get("url", ""),
                ]
            )
            item["_search_tokens"] = _tokenize(search_blob)
            chunks.append(item)

    _chunks_cache = chunks
    return chunks


def _detect_facility_slug(question):
    q = (question or "").lower()
    for slug, hints in FACILITY_HINTS.items():
        if any(hint in q for hint in hints):
            return slug
    return ""


def _related_link_matches_request(raw_text, requested_slug, meaningful_q_tokens):
    raw_lower = (raw_text or "").lower()
    raw_tokens = set(_tokenize(raw_lower))

    if requested_slug:
        for hint in FACILITY_HINTS.get(requested_slug, []):
            if hint in raw_lower:
                return True

    return any(token in raw_tokens for token in meaningful_q_tokens)


def is_facilities_question(question):
    q = (question or "").lower()
    if "/facilities" in q:
        return True

    generic_markers = [
        "facility",
        "facilities",
        "campus service",
        "campus services",
        "student service",
        "student services",
    ]
    if any(marker in q for marker in generic_markers):
        return True

    return bool(_detect_facility_slug(question))


def retrieve_facilities_context(question, top_k=8, min_score=2):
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
        if token not in {"facility", "facilities", "cell", "center", "centre"}
    ]
    requested_slug = _detect_facility_slug(question)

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
        url = (chunk.get("url") or "").lower()
        facility_slug = (chunk.get("facility_slug") or "").lower()

        if requested_slug and facility_slug not in {requested_slug.lower(), "facilities"}:
            continue

        if "related link" in heading and "/facilities" not in raw_text:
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
            if requested_slug.lower() == facility_slug:
                score += 8
            elif requested_slug.lower() in url:
                score += 6
            elif facility_slug and requested_slug.lower() != facility_slug:
                score -= 2

        for slug, hints in FACILITY_HINTS.items():
            if slug.lower() == facility_slug and any(hint in q_lower for hint in hints):
                score += 4

        if any(keyword in heading for keyword in ["facility", "hostel", "library", "medical", "sports", "bank"]):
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
                "facility_slug": chunk.get("facility_slug", ""),
                "source": "facilities_site",
            }
        )

    return results
