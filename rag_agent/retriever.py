"""BM25 keyword retriever, written from scratch (no external dependencies).

BM25 scores a chunk higher when it contains the query's words often (term frequency),
when those words are rare across the collection (inverse document frequency), and
it normalises for chunk length so long chunks don't win just by being long.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

from .ingest import Chunk

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = set(
    "a an and are as at be by can do does for from how i if in is it its of on or "
    "should the this to was what when where which who why will with you your".split()
)


def tokenize(text: str) -> list[str]:
    return [w for w in _TOKEN.findall(text.lower()) if w not in _STOPWORDS]


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.term_freqs = [Counter(tokenize(c.text)) for c in chunks]
        self.lengths = [sum(tf.values()) for tf in self.term_freqs]
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if chunks else 0.0
        doc_freq = Counter()
        for tf in self.term_freqs:
            doc_freq.update(tf.keys())
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in doc_freq.items()}

    def score(self, query_terms: list[str], i: int) -> float:
        tf, length = self.term_freqs[i], self.lengths[i]
        total = 0.0
        for term in query_terms:
            f = tf.get(term, 0)
            if f:
                norm = self.k1 * (1 - self.b + self.b * length / self.avg_len)
                total += self.idf[term] * f * (self.k1 + 1) / (f + norm)
        return total

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        terms = tokenize(query)
        scored = [(self.score(terms, i), i) for i in range(len(self.chunks))]
        scored = [(s, i) for s, i in scored if s > 0]
        scored.sort(reverse=True)
        return [(self.chunks[i], round(s, 3)) for s, i in scored[:k]]

    # --- persistence -------------------------------------------------------
    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps([c.to_dict() for c in self.chunks]), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BM25Index":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([Chunk(**d) for d in data])


def format_hits(hits: list[tuple[Chunk, float]]) -> str:
    """Format search results as text for the LLM, with ids it can cite."""
    if not hits:
        return "No matching passages found."
    return "\n\n".join(f"[{c.id}] (score {s})\n{c.text}" for c, s in hits)
