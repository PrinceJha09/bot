def normalize(text):
    return str(text).lower()


def score_text(query, text):
    query = query.lower()
    text = text.lower()

    query_words = query.split()

    score = 0

    for word in query_words:

        # skip useless words
        if word in ["what", "are", "is", "the", "his", "her"]:
            continue

        # 🔥 HIGH PRIORITY KEYWORDS
        if word in ["journal", "journals", "publication", "paper"]:
            if word in text:
                score += 5

        # 🔥 YEAR BOOST
        elif word.isdigit():
            if word in text:
                score += 5

        # 🔹 NORMAL MATCH
        elif word in text:
            score += 1

    return score
    query_words = set(query.lower().split())
    text_words = set(normalize(text).split())

    score = len(query_words.intersection(text_words))

    # boost if numbers match (like years)
    for word in query_words:
        if word.isdigit() and word in text:
            score += 2

    return score


def recursive_search(data, query, results):
    if isinstance(data, dict):
        for key, value in data.items():
            combined = f"{key} {value}"
            score = score_text(query, combined)

            if score >= 2:
                results.append({
                    "text": combined,
                    "score": score
                })

            recursive_search(value, query, results)

    elif isinstance(data, list):
        for item in data:
            recursive_search(item, query, results)


def search_json(data, query, top_k=5):
    results = []

    recursive_search(data, query, results)

    # filter weak results
    results = [r for r in results if r["score"] >= 2]

    results.sort(key=lambda x: x["score"], reverse=True)

    return results[:top_k]