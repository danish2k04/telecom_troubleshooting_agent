import numpy as np
import pytest

from specrag.chunk import Chunk, search_text
from specrag.embed import (
    QUERY_PREFIX,
    embed_passages,
    embed_query,
    load_vectors,
    save_vectors,
    top_k,
)


class FakeModel:
    """Stands in for the real model: records what it was asked to encode."""

    def __init__(self):
        self.seen: list = []

    def encode(self, texts, **kwargs):
        self.seen.append(texts)
        assert kwargs.get("normalize_embeddings") is True
        if isinstance(texts, str):
            return np.array([1.0, 0.0], dtype=np.float64)
        return np.array([[1.0, 0.0]] * len(texts), dtype=np.float64)


def test_search_text_is_title_then_body():
    chunk = Chunk("id", "38.300", "j50", "6.5", "SDAP Sublayer", "p", 1, 1, "Body text.")
    assert search_text(chunk) == "SDAP Sublayer\nBody text."


def test_passages_get_no_prefix_and_come_back_as_float32():
    model = FakeModel()
    vectors = embed_passages(model, ["a", "b", "c"])
    assert model.seen == [["a", "b", "c"]]
    assert vectors.shape == (3, 2) and vectors.dtype == np.float32


def test_query_gets_the_bge_prefix():
    model = FakeModel()
    vector = embed_query(model, "what is paging?")
    assert model.seen == [QUERY_PREFIX + "what is paging?"]
    assert vector.shape == (2,) and vector.dtype == np.float32


def test_top_k_orders_by_similarity_and_respects_k():
    vectors = np.array([[0.0, 1.0], [1.0, 0.0], [0.8, 0.6]], dtype=np.float32)
    hits = top_k(vectors, np.array([1.0, 0.0], dtype=np.float32), k=2)
    assert [i for i, _ in hits] == [1, 2]
    assert hits[0][1] == pytest.approx(1.0)
    assert hits[1][1] == pytest.approx(0.8)


def test_top_k_with_k_larger_than_the_corpus():
    vectors = np.eye(2, dtype=np.float32)
    assert len(top_k(vectors, vectors[0], k=10)) == 2


def test_top_k_ties_keep_original_order():
    vectors = np.array([[1.0, 0.0]] * 3, dtype=np.float32)
    assert [i for i, _ in top_k(vectors, vectors[0], k=3)] == [0, 1, 2]


def test_save_and_load_round_trip(tmp_path):
    path = tmp_path / "index" / "v.npz"  # parent folder does not exist yet
    vectors = np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32)
    save_vectors(path, ["a#1", "a#2"], vectors, "some/model")
    ids, loaded, model_name = load_vectors(path)
    assert ids == ["a#1", "a#2"]
    assert model_name == "some/model"
    assert loaded.dtype == np.float32 and np.array_equal(loaded, vectors)
    assert not list(path.parent.glob("*.tmp"))  # no leftovers


def test_save_refuses_mismatched_ids_and_vectors(tmp_path):
    with pytest.raises(ValueError, match="2 ids but 1 vectors"):
        save_vectors(tmp_path / "v.npz", ["a", "b"], np.zeros((1, 2), dtype=np.float32), "m")
    assert not (tmp_path / "v.npz").exists()
