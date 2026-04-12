import json
import os
import re
from collections import defaultdict

import requests
from rapidfuzz import fuzz

API_URL = "https://admin.nitp.ac.in/api/faculty?type=all"
LOCAL_FACULTY_FILE = os.path.join(os.path.dirname(__file__), "data", "all_faculty.json")

TITLE_WORDS = {
    "dr",
    "prof",
    "professor",
    "mr",
    "mrs",
    "ms",
    "miss",
    "shri",
    "smt",
    "ar",
}

QUERY_STOPWORDS = {
    "about",
    "tell",
    "me",
    "who",
    "is",
    "are",
    "what",
    "details",
    "detail",
    "information",
    "info",
    "of",
    "for",
    "in",
    "to",
    "from",
    "by",
    "with",
    "as",
    "at",
    "on",
    "regarding",
    "sir",
    "madam",
    "faculty",
    "professor",
    "prof",
    "dr",
    "ke",
    "ki",
    "ka",
    "kya",
    "hai",
    "hain",
    "subjects",
    "subject",
    "courses",
    "course",
    "teaches",
    "teach",
    "teaching",
    "journal",
    "journals",
    "publications",
    "publication",
    "papers",
    "paper",
    "research",
    "interests",
    "interest",
}

NAME_TOKEN_EXPANSIONS = {
    "kr": "kumar",
    "kumr": "kumar",
    "kumarh": "kumar",
    "sr": "shri",
}


def load_faculty():
    if os.path.exists(LOCAL_FACULTY_FILE):
        with open(LOCAL_FACULTY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)

    try:
        response = requests.get(API_URL, timeout=20)
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return []


def normalize_text(text):
    text = (text or "").lower()
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def split_tokens(text):
    return [t for t in normalize_text(text).split() if t]


def strip_titles(tokens):
    return [t for t in tokens if t not in TITLE_WORDS]


def expand_name_tokens(tokens):
    return [NAME_TOKEN_EXPANSIONS.get(token, token) for token in tokens]


def compact_text(text):
    return normalize_text(text).replace(" ", "")


def normalize_name_tokens(text):
    return expand_name_tokens(strip_titles(split_tokens(text)))


def build_email_aliases(email):
    local = (email or "").split("@")[0].strip().lower()
    if not local:
        return set()

    aliases = {local, re.sub(r"[^a-z0-9]+", "", local), local.replace(".", " ")}
    return {a.strip() for a in aliases if a.strip()}


def build_initial_aliases(tokens):
    if len(tokens) < 2:
        return set()

    surname = tokens[-1]
    initials = [t[0] for t in tokens[:-1] if t]
    if not initials:
        return set()

    joined = "".join(initials)
    spaced = " ".join(initials)
    return {
        f"{spaced} {surname}".strip(),
        f"{joined} {surname}".strip(),
        f"{joined}{surname}".strip(),
    }


def build_aliases(tokens, email):
    aliases = set()
    if not tokens:
        return aliases

    aliases.add(" ".join(tokens))
    aliases.add(tokens[-1])

    if len(tokens) >= 2:
        aliases.add(f"{tokens[0]} {tokens[-1]}")

    aliases.update(build_initial_aliases(tokens))
    aliases.update(build_email_aliases(email))

    return {a.strip() for a in aliases if a.strip()}


def build_query_tokens(query):
    raw_tokens = split_tokens(query)
    kept = [t for t in raw_tokens if t not in QUERY_STOPWORDS]
    tokens = expand_name_tokens(kept or raw_tokens)
    return [t for t in tokens if t]


def build_query_spans(tokens, max_window=4):
    spans = []
    for start in range(len(tokens)):
        for end in range(start + 1, min(len(tokens), start + max_window) + 1):
            span_tokens = tokens[start:end]
            if len(span_tokens) == 1 and len(span_tokens[0]) < 3:
                continue
            spans.append(span_tokens)
    spans.sort(key=lambda span: (-len(span), span))
    return spans


def profile_quality_score(entry):
    checks = [
        bool((entry.get("personal_webpage") or "").strip()),
        bool((entry.get("research_interest") or "").strip()),
        bool((entry.get("department") or "").strip()),
        bool((entry.get("designation") or "").strip()),
        bool((entry.get("google_scholar") or "").strip()),
        bool((entry.get("scopus") or "").strip()),
        bool((entry.get("vidwan") or "").strip()),
        bool((entry.get("orcid") or "").strip()),
    ]
    return sum(checks) / len(checks)


FACULTY = load_faculty()
VALID_FACULTY = [item for item in FACULTY if item.get("name") and item.get("email")]

FACULTY_INDEX = []
ALIAS_TO_NAMES = defaultdict(set)

for entry in VALID_FACULTY:
    tokens = normalize_name_tokens(entry["name"])
    if not tokens:
        continue

    aliases = build_aliases(tokens, entry.get("email"))
    alias_compact = {compact_text(alias) for alias in aliases}
    name = entry["name"]
    record = {
        "name": name,
        "email": entry["email"],
        "tokens": tokens,
        "first_name": tokens[0],
        "surname": tokens[-1],
        "full_name": " ".join(tokens),
        "aliases": aliases,
        "alias_compact": alias_compact,
        "initial_aliases": build_initial_aliases(tokens),
        "initial_alias_compact": {compact_text(alias) for alias in build_initial_aliases(tokens)},
        "email_aliases": build_email_aliases(entry.get("email")),
        "email_alias_compact": {compact_text(alias) for alias in build_email_aliases(entry.get("email"))},
        "initials": "".join(t[0] for t in tokens[:-1] if t),
        "profile_quality": profile_quality_score(entry),
    }
    FACULTY_INDEX.append(record)

    for alias in aliases:
        ALIAS_TO_NAMES[alias].add(name)
    for alias in alias_compact:
        ALIAS_TO_NAMES[alias].add(name)


def alias_match_details(span_text, span_compact, candidate):
    best = 0.0
    exact_type = ""

    if span_text in candidate["initial_aliases"] or span_compact in candidate["initial_alias_compact"]:
        return 1.0, "initials_exact"
    if span_text in candidate["email_aliases"] or span_compact in candidate["email_alias_compact"]:
        return 1.0, "email_exact"
    if span_text == candidate["full_name"] or span_compact == compact_text(candidate["full_name"]):
        return 1.0, "full_name_exact"
    if span_text in candidate["aliases"] or span_compact in candidate["alias_compact"]:
        return 1.0, "alias_exact"

    for alias in candidate["aliases"]:
        score = fuzz.ratio(span_text, alias) / 100.0
        if score > best:
            best = score
            exact_type = "fuzzy_alias"

    for alias in candidate["alias_compact"]:
        score = fuzz.ratio(span_compact, alias) / 100.0
        if score > best:
            best = score
            exact_type = "fuzzy_alias"

    return best, exact_type


def ordered_name_score(span_tokens, candidate_tokens):
    if not span_tokens or not candidate_tokens:
        return 0.0

    if len(span_tokens) == 1:
        token = span_tokens[0]
        return max(
            fuzz.ratio(token, candidate_tokens[0]) / 100.0,
            fuzz.ratio(token, candidate_tokens[-1]) / 100.0,
        )

    limit = min(len(span_tokens), len(candidate_tokens))
    if limit == 0:
        return 0.0

    total = 0.0
    for i in range(limit):
        total += fuzz.ratio(span_tokens[i], candidate_tokens[i]) / 100.0
    return total / limit


def first_surname_score(span_tokens, candidate):
    if len(span_tokens) < 2:
        return 0.0

    first = fuzz.ratio(span_tokens[0], candidate["first_name"]) / 100.0
    surname = fuzz.ratio(span_tokens[-1], candidate["surname"]) / 100.0
    return (0.65 * first) + (0.35 * surname)


def initials_score(span_tokens, candidate):
    if len(span_tokens) < 2:
        return 0.0

    first_part = "".join(token[0] for token in span_tokens[:-1] if token)
    if not first_part or not candidate["initials"]:
        return 0.0

    first_score = fuzz.ratio(first_part, candidate["initials"]) / 100.0
    surname_score = fuzz.ratio(span_tokens[-1], candidate["surname"]) / 100.0
    return (0.55 * first_score) + (0.45 * surname_score)


def surname_only_penalty(query_tokens, span_tokens, candidate):
    if len(query_tokens) < 2:
        return 0.0
    if len(span_tokens) != 1:
        return 0.0
    if span_tokens[0] != candidate["surname"]:
        return 0.0
    return 0.45


def wrong_first_name_penalty(query_tokens, candidate):
    if len(query_tokens) < 2:
        return 0.0

    first_score = fuzz.ratio(query_tokens[0], candidate["first_name"]) / 100.0
    if first_score >= 0.9:
        return 0.0
    if first_score >= 0.75:
        return 0.08
    return 0.24


def ambiguity_penalty(span_tokens, candidate):
    span_text = " ".join(span_tokens)
    span_compact = compact_text(span_text)
    alias_names = ALIAS_TO_NAMES.get(span_text, set()) | ALIAS_TO_NAMES.get(span_compact, set())

    if len(alias_names) <= 1:
        return 0.0

    if len(span_tokens) == 1:
        return 0.2
    return 0.08


def best_span_match(query_tokens, candidate):
    spans = build_query_spans(query_tokens, max_window=max(4, len(candidate["tokens"])))
    if not spans:
        spans = [query_tokens]

    best = {
        "score": -1.0,
        "matched_window": "",
        "alias_match": 0.0,
        "token_score": 0.0,
        "name_score": 0.0,
        "match_type": "",
    }

    for span_tokens in spans:
        span_text = " ".join(span_tokens)
        span_compact = compact_text(span_text)

        alias_match, match_type = alias_match_details(span_text, span_compact, candidate)
        ordered_score = ordered_name_score(span_tokens, candidate["tokens"])
        first_last_score = first_surname_score(span_tokens, candidate)
        initials_match = initials_score(span_tokens, candidate)
        name_score = max(ordered_score, first_last_score, initials_match)

        score = (
            0.42 * alias_match
            + 0.38 * name_score
            + 0.12 * ordered_score
            + 0.04 * candidate["profile_quality"]
        )

        if len(span_tokens) >= 2 and alias_match >= 0.92 and name_score >= 0.85:
            score += 0.2
        if len(span_tokens) >= 2 and first_last_score >= 0.9:
            score += 0.16
        if match_type == "initials_exact":
            score += 0.42
        elif match_type == "full_name_exact":
            score += 0.3
        elif match_type == "email_exact":
            score += 0.25
        elif match_type == "alias_exact":
            score += 0.18
        if len(span_tokens) == 1 and len(query_tokens) >= 2:
            score -= 0.18

        score -= surname_only_penalty(query_tokens, span_tokens, candidate)
        if match_type != "initials_exact":
            score -= wrong_first_name_penalty(query_tokens, candidate)
        score -= ambiguity_penalty(span_tokens, candidate)

        if score > best["score"]:
            best = {
                "score": score,
                "matched_window": span_text,
                "alias_match": alias_match,
                "token_score": ordered_score,
                "name_score": name_score,
                "match_type": match_type,
            }

    return best


def detect_professors(query, top_k=3):
    query_tokens = build_query_tokens(query)
    if not query_tokens:
        return []

    scored = []
    for candidate in FACULTY_INDEX:
        match = best_span_match(query_tokens, candidate)
        scored.append(
            {
                "name": candidate["name"],
                "email": candidate["email"],
                "score": float(match["score"]),
                "matched_window": match["matched_window"],
                "alias_match": float(match["alias_match"]),
                "token_score": float(match["token_score"]),
                "name_score": float(match["name_score"]),
                "match_type": match["match_type"],
            }
        )

    scored.sort(key=lambda item: item["score"], reverse=True)

    print(f"\nFACULTY MATCH DEBUG for query: {query}")
    for item in scored[:5]:
        print(
            f"  {item['score']:.4f} | {item['name']} | {item['email']} "
            f"| matched_window={item['matched_window']} | name_score={item['name_score']:.3f}"
        )

    results = []
    for item in scored[:top_k]:
        if item["score"] > 0.35:
            results.append(
                {
                    "name": item["name"],
                    "email": item["email"],
                    "score": float(item["score"]),
                    "matched_window": item["matched_window"],
                    "alias_match": item["alias_match"],
                    "token_score": item["token_score"],
                    "name_score": item["name_score"],
                }
            )

    return results
