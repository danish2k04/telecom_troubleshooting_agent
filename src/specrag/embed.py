"""Embeddings: turn text into vectors so that similar meaning means similar vectors.

All vectors are normalised to length 1, so cosine similarity is just a dot product.
"""

from pathlib import Path

import numpy as np

MODEL_NAME = "BAAI/bge-small-en-v1.5"
# bge models were trained with this hint in front of *questions* (not in front of passages).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def load_model(name: str = MODEL_NAME):
    """Load the embedding model. Imported here so that importing this file stays fast."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


def embed_passages(model, texts: list[str], batch_size: int = 32) -> np.ndarray:
    """Embed document texts. Returns a float32 array of shape (len(texts), dimensions)."""
    vectors = model.encode(texts, batch_size=batch_size, normalize_embeddings=True)
    return np.asarray(vectors, dtype=np.float32)


def embed_query(model, question: str) -> np.ndarray:
    """Embed one question (with the bge hint). Returns a float32 vector."""
    vector = model.encode(QUERY_PREFIX + question, normalize_embeddings=True)
    return np.asarray(vector, dtype=np.float32)


def top_k(vectors: np.ndarray, query: np.ndarray, k: int = 5) -> list[tuple[int, float]]:
    """The k most similar rows to the query as (row index, cosine similarity), best first."""
    similarities = vectors @ query
    order = np.argsort(-similarities, kind="stable")[:k]
    return [(int(i), float(similarities[i])) for i in order]


def save_vectors(path: Path, ids: list[str], vectors: np.ndarray, model_name: str) -> None:
    """Write vectors + the chunk ids they belong to + the model name, atomically."""
    if len(ids) != len(vectors):
        raise ValueError(f"{len(ids)} ids but {len(vectors)} vectors")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:  # a file object stops numpy from appending ".npz"
        np.savez(f, ids=np.array(ids), vectors=vectors, model=np.array(model_name))
    tmp.replace(path)


def load_vectors(path: Path) -> tuple[list[str], np.ndarray, str]:
    """Read what save_vectors wrote: (ids, vectors, model name)."""
    with np.load(path) as data:
        return [str(i) for i in data["ids"]], data["vectors"], str(data["model"])
