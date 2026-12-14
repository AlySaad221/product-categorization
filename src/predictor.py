"""Lightweight predictor used by the dashboard (no Spark needed).

Naive Bayes and Logistic Regression are both linear models:
    score = W · tfidf(title) + b
so we export W, b, the vocabulary and IDF weights learned by Spark.
"""
import json
import re
from collections import Counter

import numpy as np

TOKEN_SPLIT = re.compile(r"[^a-z0-9]+")


class Predictor:
    def __init__(self, folder):
        arrays = np.load(folder / "model.npz")
        meta = json.loads((folder / "model_meta.json").read_text(encoding="utf-8"))
        self.W, self.b, self.idf = arrays["W"], arrays["b"], arrays["idf"]
        self.index = {w: i for i, w in enumerate(meta["vocabulary"])}
        self.stopwords = set(meta["stopwords"])
        self.labels = meta["labels"]
        self.name = meta["model_name"]

    def known_tokens(self, title):
        # Same steps as Spark: RegexTokenizer -> StopWordsRemover -> CountVectorizer
        tokens = [t for t in TOKEN_SPLIT.split(title.lower()) if len(t) >= 2]
        return [t for t in tokens if t not in self.stopwords and t in self.index]

    def scores(self, title):
        counts = Counter(self.known_tokens(title))
        ids = np.array([self.index[t] for t in counts], dtype=int)
        values = np.array(list(counts.values()), dtype=float) * self.idf[ids]
        return self.W[:, ids] @ values + self.b

    def top_k(self, title, k=5):
        if not self.known_tokens(title):
            return []
        s = self.scores(title)
        p = np.exp(s - s.max())
        p /= p.sum()
        order = np.argsort(-p)[:k]
        return [(self.labels[i], float(p[i])) for i in order]
