import requests
import numpy as np
from sentence_transformers import SentenceTransformer
from rapidfuzz import fuzz

API_URL = "https://admin.nitp.ac.in/api/faculty?type=all"

faculty = requests.get(API_URL).json()

valid_faculty = [
    f for f in faculty
    if f.get("name") and f.get("email")
]

names = [f["name"] for f in valid_faculty]

name_to_email = {
    f["name"]: f["email"]
    for f in valid_faculty
}

model = SentenceTransformer("all-MiniLM-L6-v2")

print("🔄 Building faculty embeddings...")
name_embeddings = model.encode(names, normalize_embeddings=True)


def cosine(a, b):
    return np.dot(a, b)


def detect_professors(query, top_k=3):
    query = query.lower()
    q_emb = model.encode([query], normalize_embeddings=True)[0]

    scores = []

    for i, name in enumerate(names):
        name_lower = name.lower()

        emb_score = cosine(q_emb, name_embeddings[i])
        fuzzy_score = fuzz.partial_ratio(query, name_lower) / 100

        final_score = 0.6 * emb_score + 0.4 * fuzzy_score

        scores.append((name, final_score))

    scores.sort(key=lambda x: x[1], reverse=True)

    results = []
    for name, score in scores[:top_k]:
        if score > 0.4:
                if name in name_to_email:
                    results.append({
                        "name": name,
                        "email": name_to_email[name],
                        "score": float(score)
                    })

    return results