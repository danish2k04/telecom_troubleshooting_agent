"""Embeddings: turn text into vectors so that similar meaning means similar vectors.

All vectors are normalised to length 1, so cosine similarity is just a dot product.
"""

import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MODEL_NAME = "BAAI/bge-small-en-v1.5"
# bge models were trained with this hint in front of *questions* (not in front of passages).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
# The models an index can be built with (`specrag index --embedding-model`), each with the hint
# that model expects in front of questions. The index file records which model made it.
EMBEDDING_MODELS = {
    MODEL_NAME: QUERY_PREFIX,
    "BAAI/bge-base-en-v1.5": QUERY_PREFIX,  # the bigger sibling of the default
    "sentence-transformers/all-MiniLM-L6-v2": "",  # another family: no hint, 256-token limit
}


def load_model(name: str = MODEL_NAME):
    """Load the embedding model. Imported here so that importing this file stays fast."""
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(name)
    except OSError as err:  # e.g. offline on the first run, when the model must be downloaded
        raise ValueError(
            f"Could not load the embedding model {name!r}. The first run downloads it "
            f"(about 90-440 MB), so it needs internet once. Details: {err}"
        ) from err


def embed_passages(model, texts: list[str], batch_size: int = 32) -> np.ndarray:
    """Embed document texts. Returns a float32 array of shape (len(texts), dimensions)."""
    vectors = model.encode(texts, batch_size=batch_size, normalize_embeddings=True)
    return np.asarray(vectors, dtype=np.float32)


def embed_query(model, question: str, prefix: str = QUERY_PREFIX) -> np.ndarray:
    """Embed one question (with the model's hint, bge by default). Returns a float32 vector."""
    vector = model.encode(prefix + question, normalize_embeddings=True)
    return np.asarray(vector, dtype=np.float32)


def too_long_for_model(model, texts: list[str]) -> list[int]:
    """Indexes of the texts longer than the model's input limit (the model silently cuts them).

    Returns an empty list for a model without a tokenizer (such as the fake one in tests).
    """
    tokenizer = getattr(model, "tokenizer", None)
    limit = getattr(model, "max_seq_length", None)
    if tokenizer is None or limit is None:
        return []
    return [i for i, t in enumerate(texts) if len(tokenizer(t)["input_ids"]) > limit]


def top_k(vectors: np.ndarray, query: np.ndarray, k: int = 5) -> list[tuple[int, float]]:
    """The k most similar rows to the query as (row index, cosine similarity), best first."""
    similarities = vectors @ query
    order = np.argsort(-similarities, kind="stable")[:k]
    return [(int(i), float(similarities[i])) for i in order]


@dataclass(frozen=True)
class StoredIndex:
    ids: list[str]  # the chunk ids the vectors belong to, in row order
    vectors: np.ndarray
    model_name: str
    fingerprint: str  # hash of the exact texts that were embedded (detects changed text)


def save_vectors(
    path: Path, ids: list[str], vectors: np.ndarray, model_name: str, fingerprint: str
) -> None:
    """Write vectors + what they belong to, atomically (a crash never leaves half a file)."""
    if len(ids) != len(vectors):
        raise ValueError(f"{len(ids)} ids but {len(vectors)} vectors")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:  # a file object stops numpy from appending ".npz"
        np.savez(
            f,
            ids=np.array(ids),
            vectors=vectors,
            model=np.array(model_name),
            fingerprint=np.array(fingerprint),
        )
    tmp.replace(path)


def load_vectors(path: Path) -> StoredIndex:
    """Read what save_vectors wrote. Raises ValueError if the file is not a valid index."""
    try:
        with np.load(path) as data:
            return StoredIndex(
                [str(i) for i in data["ids"]],
                data["vectors"],
                str(data["model"]),
                str(data["fingerprint"]),
            )
    except (zipfile.BadZipFile, OSError, ValueError, KeyError, EOFError) as err:
        raise ValueError(
            f"{path} is damaged or was written by an older version. "
            f"Rebuild it with `specrag index`. ({type(err).__name__})"
        ) from err
