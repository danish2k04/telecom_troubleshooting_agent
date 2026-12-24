
import numpy as np
import pytest

from specrag.embed import (
    QUERY_PREFIX,
    embed_passages,
    embed_query,
    load_model,
    load_vectors,
    save_vectors,
    too_long_for_model,
    top_k,
)


class EncodeRecorder:
    """Stands in for the real model: records what it was asked to encode."""

    def __init__(self):
        self.seen: list = []

    def encode(self, texts, **kwargs):
        self.seen.append(texts)
        assert kwargs.get("normalize_embeddings") is True
        if isinstance(texts, str):
            return np.array([1.0, 0.0], dtype=np.float64)
        return np.array([[1.0, 0.0]] * len(texts), dtype=np.float64)


def test_passages_get_no_prefix_and_come_back_as_float32():
    model = EncodeRecorder()
    vectors = embed_passages(model, ["a", "b", "c"])
    assert model.seen == [["a", "b", "c"]]
    assert vectors.shape == (3, 2) and vectors.dtype == np.float32


def test_query_gets_the_bge_prefix():
    model = EncodeRecorder()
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
    save_vectors(path, ["a#1", "a#2"], vectors, "some/model", "abc123")
    stored = load_vectors(path)
    assert stored.ids == ["a#1", "a#2"]
    assert stored.model_name == "some/model"
    assert stored.fingerprint == "abc123"
    assert stored.vectors.dtype == np.float32 and np.array_equal(stored.vectors, vectors)
    assert not list(path.parent.glob("*.tmp"))  # no leftovers


def test_save_refuses_mismatched_ids_and_vectors(tmp_path):
    with pytest.raises(ValueError, match="2 ids but 1 vectors"):
        save_vectors(tmp_path / "v.npz", ["a", "b"], np.zeros((1, 2), dtype=np.float32), "m", "f")
    assert not (tmp_path / "v.npz").exists()


@pytest.mark.parametrize("content", [b"garbage not a zip", b"", b"PK\x03\x04truncated"])
def test_a_damaged_index_file_is_a_clean_error(tmp_path, content):
    path = tmp_path / "v.npz"
    path.write_bytes(content)
    with pytest.raises(ValueError, match="specrag index"):
        load_vectors(path)


def test_an_index_from_an_older_version_without_fingerprint_is_rejected(tmp_path):
    path = tmp_path / "old.npz"
    np.savez(path, ids=np.array(["a"]), vectors=np.zeros((1, 2)), model=np.array("m"))
    with pytest.raises(ValueError, match="older version"):
        load_vectors(path)


def test_too_long_for_model_finds_the_texts_over_the_limit():
    class Model:
        max_seq_length = 3
        tokenizer = staticmethod(lambda text: {"input_ids": text.split()})

    assert too_long_for_model(Model(), ["a b c", "a b c d", "x", "1 2 3 4 5"]) == [1, 3]


def test_too_long_for_model_without_a_tokenizer_reports_nothing():
    assert too_long_for_model(EncodeRecorder(), ["anything"]) == []


def test_load_model_turns_an_offline_failure_into_a_clear_error(monkeypatch):
    import sentence_transformers

    def offline(name):
        raise OSError("couldn't connect")

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", offline)
    with pytest.raises(ValueError, match="needs internet once"):
        load_model()


# ---------- embeddings ----------


def test_embed_passages_passes_batch_size_through():
    class Model:
        def encode(self, texts, **kw):
            self.kw = kw
            return np.zeros((len(texts), 2))

    model = Model()
    embed_passages(model, ["a"])
    assert model.kw["batch_size"] == 32
    embed_passages(model, ["a"], batch_size=7)
    assert model.kw["batch_size"] == 7


def test_top_k_ties_keep_original_order_on_a_large_corpus():
    vectors = np.array([[1.0, 0]] * 3 + [[0, 1.0]] * 2 + [[1.0, 0]] * 50, dtype=np.float32)
    got = [i for i, _ in top_k(vectors, np.array([1.0, 0], dtype=np.float32), k=53)]
    assert got == [0, 1, 2, *range(5, 55)]
