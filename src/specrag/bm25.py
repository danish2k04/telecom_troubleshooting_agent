"""BM25 keyword search, written from scratch (no library).

BM25 scores a document for a query by looking at each query word:
  - rare words weigh more (idf),
  - repeats help, with diminishing returns (k1),
  - long documents are penalised a little (b).
"""

import math
import re
from collections import Counter

# A term is letters/digits (any alphabet: π, Δ, é), optionally joined by "_" or "-":
# RRC_INACTIVE, NG-RAN, 5G. [^\W_] means "a word character that is not an underscore".
TERM_RE = re.compile(r"[^\W_]+(?:[_-][^\W_]+)*")
JOINERS_RE = re.compile(r"[_-]")


def tokenize(text: str) -> list[str]:
    """Lowercase words. A joined term also yields its parts: 'ng-ran' -> ng-ran, ng, ran."""
    tokens = []
    for term in TERM_RE.findall(text.lower()):
        tokens.append(term)
        parts = JOINERS_RE.split(term)
        if len(parts) > 1:
            tokens.extend(parts)
    return tokens


class BM25:
    def __init__(self, documents: list[list[str]], k1: float = 1.5, b: float = 0.75):
        if not documents:
            raise ValueError("BM25 needs at least one document")
        self.k1 = k1
        self.b = b
        self.term_counts = [Counter(doc) for doc in documents]
        self.lengths = [len(doc) for doc in documents]
        self.avg_length = sum(self.lengths) / len(documents) or 1.0
        n = len(documents)
        doc_freq = Counter(term for counts in self.term_counts for term in counts)
        # +1 inside the log keeps idf positive even for words found in most documents.
        self.idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in doc_freq.items()}

    def scores(self, query: list[str]) -> list[float]:
        """One score per document, in document order. Repeated query words count once."""
        result = []
        for counts, length in zip(self.term_counts, self.lengths, strict=True):
            norm = self.k1 * (1 - self.b + self.b * length / self.avg_length)
            total = 0.0
            for term in set(query):
                tf = counts.get(term, 0)
                if tf:
                    total += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
            result.append(total)
        return result

    def top(self, query: list[str], k: int = 5) -> list[tuple[int, float]]:
        """The k best (document index, score) pairs. Documents with score 0 are left out."""
        ranked = sorted(enumerate(self.scores(query)), key=lambda pair: (-pair[1], pair[0]))
        return [(i, s) for i, s in ranked[:k] if s > 0]
