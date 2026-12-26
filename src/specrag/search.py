"""Hybrid search: BM25 (keywords) + embeddings (meaning), merged with Reciprocal Rank Fusion."""

import hashlib
from dataclasses import dataclass, replace
from pathlib import Path

from specrag.bm25 import BM25, tokenize
from specrag.chunk import Chunk, chunks_path, read_jsonl, search_text
from specrag.embed import (
    EMBEDDING_MODELS,
    MODEL_NAME,
    embed_passages,
    embed_query,
    load_model,
    load_vectors,
    save_vectors,
    too_long_for_model,
    top_k,
)

RRF_K = 60  # the usual constant: a hit at rank r earns 1 / (RRF_K + r)
CANDIDATES = 100  # at least this many hits per method are fetched before they are merged
METHODS = ("hybrid", "bm25", "vector")
# Most words of source text given to the answering model when whole sections are sent. About 3000
# words is roughly 5-6k tokens, which leaves room for the prompt inside the 8192-token window.
WHOLE_SECTION_WORDS = 3000


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Merge several best-first lists of document indexes. Returns (index, score), best first.

    Only ranks are used, because BM25 scores and cosine similarities are on different scales.
    Equal scores are ordered by the best rank the document had in any list, then by index.
    """
    scores: dict[int, float] = {}
    best_rank: dict[int, int] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1 / (k + rank)
            best_rank[doc] = min(best_rank.get(doc, rank), rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], best_rank[pair[0]], pair[0]))


def index_file(data_dir: Path, spec: str, version: str) -> Path:
    """Where the saved vectors live, e.g. data/index/38300-j50.npz."""
    return data_dir / "index" / f"{spec.replace('.', '')}-{version}.npz"


def fingerprint(chunks: list[Chunk]) -> str:
    """A hash of every chunk's id and indexed text: it changes if any text changes."""
    digest = hashlib.sha256()
    for c in chunks:
        digest.update(f"{c.id}\x1f{search_text(c)}\x1e".encode())
    return digest.hexdigest()


def build_index(
    chunks: list[Chunk], model, path: Path, model_name: str = MODEL_NAME
) -> list[str]:
    """Embed every chunk once and save the vectors, so searching never re-embeds them.

    `model_name` is stored in the file, so a search later uses the same model.
    Returns the ids of chunks too long for the model: it silently ignores their end.
    """
    texts = [search_text(c) for c in chunks]
    vectors = embed_passages(model, texts)
    save_vectors(path, [c.id for c in chunks], vectors, model_name, fingerprint(chunks))
    return [chunks[i].id for i in too_long_for_model(model, texts)]


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # meaning depends on the method: RRF sum, BM25 score or cosine similarity


class Searcher:
    def __init__(self, chunks: list[Chunk], vectors, model=None, model_name: str = MODEL_NAME):
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        if model_name not in EMBEDDING_MODELS:
            raise ValueError(f"unknown embedding model {model_name!r}")
        self.chunks = chunks
        self.vectors = vectors
        self.model_name = model_name  # the model that made `vectors`; questions use it too
        self._model = model
        self.bm25 = BM25([tokenize(search_text(c)) for c in chunks])
        self._parts: dict[str, list[Chunk]] = {}  # section -> its parts in order
        for chunk in sorted(chunks, key=lambda c: c.part):
            self._parts.setdefault(chunk.section, []).append(chunk)

    @classmethod
    def load(cls, data_dir: Path, spec: str, version: str, model=None) -> "Searcher":
        chunks_file = chunks_path(data_dir, spec, version)
        vectors_path = index_file(data_dir, spec, version)
        rebuild = f"Run: specrag index {spec} --version {version}"
        if not chunks_file.exists():
            raise ValueError(
                f"No chunks at {chunks_file}. Run: specrag ingest {spec} --version {version}"
            )
        if not vectors_path.exists():
            raise ValueError(f"No index at {vectors_path}. {rebuild}")
        chunks = list(read_jsonl(chunks_file))
        stored = load_vectors(vectors_path)
        if stored.ids != [c.id for c in chunks] or stored.fingerprint != fingerprint(chunks):
            raise ValueError(f"The index {vectors_path} was built from different chunks. {rebuild}")
        if stored.model_name not in EMBEDDING_MODELS:
            raise ValueError(
                f"The index was built with {stored.model_name}, which this code does not know "
                f"({', '.join(EMBEDDING_MODELS)}). {rebuild}"
            )
        return cls(chunks, stored.vectors, model, stored.model_name)

    def _get_model(self):
        if self._model is None:  # slow, so only when a vector search needs it
            self._model = (
                load_model() if self.model_name == MODEL_NAME else load_model(self.model_name)
            )
        return self._model

    def search(
        self, question: str, k: int = 5, method: str = "hybrid", by_section: bool = False
    ) -> list[Hit]:
        """The k best chunks. With by_section, a section appears at most once (its best part)."""
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {method!r}")
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        query = tokenize(question)
        if not query:
            raise ValueError("The question has no searchable words (letters or digits)")
        pool = max(CANDIDATES, k)
        bm25_hits = self.bm25.top(query, pool) if method != "vector" else []
        vector_hits = (
            top_k(
                self.vectors,
                embed_query(self._get_model(), question, EMBEDDING_MODELS[self.model_name]),
                pool,
            )
            if method != "bm25"
            else []
        )
        if method == "bm25":
            ranked = bm25_hits
        elif method == "vector":
            ranked = vector_hits
        else:
            ranked = rrf([[i for i, _ in bm25_hits], [i for i, _ in vector_hits]])
        hits = [Hit(self.chunks[i], score) for i, score in ranked]
        if by_section:
            first_parts: list[Hit] = []
            seen: set[str] = set()
            for hit in hits:
                if hit.chunk.section not in seen:
                    seen.add(hit.chunk.section)
                    first_parts.append(hit)
            hits = first_parts
        return hits[:k]

    def sources(
        self,
        question: str,
        k: int = 5,
        method: str = "hybrid",
        whole_sections: bool = False,
        max_words: int = WHOLE_SECTION_WORDS,
    ) -> list[Hit]:
        """The k sections the answering model is given, best first.

        Normally one best part per section. With whole_sections, a section that was split into
        parts is given with all its parts, as long as the total stays under max_words. Sections
        that no longer fit keep their best part, so this never gives less than the default.
        """
        hits = self.search(question, k=k, method=method, by_section=True)
        if not whole_sections:
            return hits
        room = max_words - sum(len(h.chunk.text.split()) for h in hits)
        result = []
        for hit in hits:
            parts = self._parts[hit.chunk.section]
            extra = sum(len(p.text.split()) for p in parts) - len(hit.chunk.text.split())
            if len(parts) > 1 and extra <= room:
                room -= extra
                whole = replace(hit.chunk, part=1, n_parts=1, text="\n".join(p.text for p in parts))
                hit = Hit(whole, hit.score)
            result.append(hit)
        return result
