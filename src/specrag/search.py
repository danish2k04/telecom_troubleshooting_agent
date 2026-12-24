"""Hybrid search: BM25 (keywords) + embeddings (meaning), merged with Reciprocal Rank Fusion."""

from dataclasses import dataclass
from pathlib import Path

from specrag.bm25 import BM25, tokenize
from specrag.chunk import Chunk, chunks_path, read_jsonl, search_text
from specrag.embed import (
    MODEL_NAME,
    embed_passages,
    embed_query,
    load_model,
    load_vectors,
    save_vectors,
    top_k,
)

RRF_K = 60  # the usual constant: a hit at rank r earns 1 / (RRF_K + r)
CANDIDATES = 50  # how many hits each method contributes before they are merged
METHODS = ("hybrid", "bm25", "vector")


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Merge several best-first lists of document indexes. Returns (index, score), best first.

    Only ranks are used, because BM25 scores and cosine similarities are on different scales.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


def index_file(data_dir: Path, spec: str, version: str) -> Path:
    """Where the saved vectors live, e.g. data/index/38300-j50.npz."""
    return data_dir / "index" / f"{spec.replace('.', '')}-{version}.npz"


def build_index(chunks: list[Chunk], model, path: Path, model_name: str = MODEL_NAME) -> None:
    """Embed every chunk once and save the vectors, so searching never re-embeds them."""
    vectors = embed_passages(model, [search_text(c) for c in chunks])
    save_vectors(path, [c.id for c in chunks], vectors, model_name)


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # meaning depends on the method: RRF sum, BM25 score or cosine similarity


class Searcher:
    def __init__(self, chunks: list[Chunk], vectors, model=None):
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        self.chunks = chunks
        self.vectors = vectors
        self._model = model
        self.bm25 = BM25([tokenize(search_text(c)) for c in chunks])

    @classmethod
    def load(cls, data_dir: Path, spec: str, version: str, model=None) -> "Searcher":
        chunks_file = chunks_path(data_dir, spec, version)
        vectors_path = index_file(data_dir, spec, version)
        if not chunks_file.exists():
            raise ValueError(
                f"No chunks at {chunks_file}. Run: specrag ingest {spec} --version {version}"
            )
        if not vectors_path.exists():
            raise ValueError(
                f"No index at {vectors_path}. Run: specrag index {spec} --version {version}"
            )
        chunks = list(read_jsonl(chunks_file))
        ids, vectors, model_name = load_vectors(vectors_path)
        if ids != [c.id for c in chunks]:
            raise ValueError(
                f"The index {vectors_path} was built from different chunks. "
                f"Run: specrag index {spec} --version {version}"
            )
        if model_name != MODEL_NAME:
            raise ValueError(
                f"The index was built with {model_name}, but this code uses {MODEL_NAME}. "
                f"Run: specrag index {spec} --version {version}"
            )
        return cls(chunks, vectors, model)

    def _get_model(self):
        if self._model is None:
            self._model = load_model()  # slow, so only when a vector search needs it
        return self._model

    def search(self, question: str, k: int = 5, method: str = "hybrid") -> list[Hit]:
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {method!r}")
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        bm25_hits = self.bm25.top(tokenize(question), CANDIDATES) if method != "vector" else []
        vector_hits = (
            top_k(self.vectors, embed_query(self._get_model(), question), CANDIDATES)
            if method != "bm25"
            else []
        )
        if method == "bm25":
            ranked = bm25_hits
        elif method == "vector":
            ranked = vector_hits
        else:
            ranked = rrf([[i for i, _ in bm25_hits], [i for i, _ in vector_hits]])
        return [Hit(self.chunks[i], score) for i, score in ranked[:k]]
