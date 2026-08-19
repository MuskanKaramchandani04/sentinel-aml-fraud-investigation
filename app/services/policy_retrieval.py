from __future__ import annotations

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class PolicyRetriever:
    def __init__(self, policy_path: str = "policies/aml_policy.md"):
        text = Path(policy_path).read_text(encoding="utf-8")
        self.sections = [part.strip() for part in text.split("##") if part.strip()]
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform(self.sections)

    def retrieve(self, query: str, k: int = 2) -> list[dict]:
        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self.matrix)[0]
        indexes = scores.argsort()[::-1][:k]
        return [
            {"section": self.sections[i], "similarity": round(float(scores[i]), 4)}
            for i in indexes
            if scores[i] > 0
        ]

