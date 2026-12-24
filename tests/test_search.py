from pathlib import Path

import numpy as np
import pytest

import specrag.cli
import specrag.search
from specrag.chunk import Chunk, chunks_path, write_jsonl
from specrag.cli import main
from specrag.embed import MODEL_NAME, save_vectors
from specrag.search import Searcher, build_index, index_file, rrf

# ---------- RRF ----------


def test_rrf_single_list_keeps_its_order():
    assert [d for d, _ in rrf([[3, 1, 2]])] == [3, 1, 2]


def test_rrf_a_hit_in_both_lists_beats_a_first_place_in_one():
    merged = rrf([[0, 1], [2, 1]])  # doc 1 is second in both lists
    assert merged[0][0] == 1
    scores = dict(merged)
    assert scores[1] == pytest.approx(1 / 62 + 1 / 62)
    assert scores[0] == pytest.approx(1 / 61)


def test_rrf_ties_are_broken_by_document_index():
    assert [d for d, _ in rrf([[5], [2]])] == [2, 5]


def test_rrf_empty_lists():
    assert rrf([]) == [] and rrf([[], []]) == []


# ---------- a tiny corpus with a fake model ----------

TOPICS = ("handover", "paging", "random")  # the fake model's three "meanings"


class FakeModel:
    def __init__(self):
        self.calls = 0

    def encode(self, texts, **kwargs):
        self.calls += 1
        single = isinstance(texts, str)
        rows = []
        for text in [texts] if single else texts:
            v = np.array([text.lower().count(t) for t in TOPICS], dtype=np.float64) + 0.01
            rows.append(v / np.linalg.norm(v))
        return rows[0] if single else np.array(rows)


def make_chunk(n: int, title: str, text: str) -> Chunk:
    return Chunk(f"38.300@j50#{n}", "38.300", "j50", str(n), title, title, 1, 1, text)


CHUNKS = [
    make_chunk(1, "Mobility", "A handover moves the UE to another cell. handover handover"),
    make_chunk(2, "Paging", "The network pages the UE with paging messages. RRC_INACTIVE"),
    make_chunk(3, "Access", "random access preamble. random access response"),
]


@pytest.fixture
def searcher(tmp_path):
    model = FakeModel()
    path = tmp_path / "idx.npz"
    build_index(CHUNKS, model, path)
    ids, vectors = np.load(path)["ids"], np.load(path)["vectors"]
    assert list(ids) == [c.id for c in CHUNKS]
    return Searcher(CHUNKS, vectors, model)


def test_each_method_finds_the_obvious_chunk(searcher):
    for method in ("bm25", "vector", "hybrid"):
        assert searcher.search("paging", k=1, method=method)[0].chunk.section == "2"


def test_bm25_only_returns_chunks_that_contain_a_query_word(searcher):
    hits = searcher.search("handover", method="bm25")
    assert [h.chunk.section for h in hits] == ["1"]


def test_vector_search_ranks_every_chunk(searcher):
    assert len(searcher.search("handover", k=10, method="vector")) == 3


def test_hybrid_uses_both_lists(searcher):
    # "RRC_INACTIVE" only BM25 can match as a word; the fake vectors know nothing about it
    hits = searcher.search("RRC_INACTIVE", k=3, method="hybrid")
    assert hits[0].chunk.section == "2"


def test_bm25_method_never_needs_the_model():
    searcher = Searcher(CHUNKS, np.zeros((3, 3), dtype=np.float32), model=None)
    assert searcher.search("paging", method="bm25")[0].chunk.section == "2"  # no model loaded


def test_bad_arguments_are_rejected(searcher):
    with pytest.raises(ValueError, match="method"):
        searcher.search("x", method="magic")
    with pytest.raises(ValueError, match="at least 1"):
        searcher.search("x", k=0)


def test_searcher_checks_that_chunks_and_vectors_line_up():
    with pytest.raises(ValueError, match="3 chunks but 2 vectors"):
        Searcher(CHUNKS, np.zeros((2, 3), dtype=np.float32))


# ---------- loading from disk ----------


def write_data(data_dir: Path, model_name: str = MODEL_NAME, ids=None):
    write_jsonl(CHUNKS, chunks_path(data_dir, "38.300", "j50"))
    save_vectors(
        index_file(data_dir, "38.300", "j50"),
        ids or [c.id for c in CHUNKS],
        np.zeros((3, 3), dtype=np.float32),
        model_name,
    )


def test_load_round_trip(tmp_path):
    write_data(tmp_path)
    loaded = Searcher.load(tmp_path, "38.300", "j50", model=FakeModel())
    assert [c.id for c in loaded.chunks] == [c.id for c in CHUNKS]


def test_load_without_chunks_says_how_to_fix_it(tmp_path):
    with pytest.raises(ValueError, match="specrag ingest 38.300 --version j50"):
        Searcher.load(tmp_path, "38.300", "j50")


def test_load_without_index_says_how_to_fix_it(tmp_path):
    write_jsonl(CHUNKS, chunks_path(tmp_path, "38.300", "j50"))
    with pytest.raises(ValueError, match="specrag index 38.300 --version j50"):
        Searcher.load(tmp_path, "38.300", "j50")


def test_load_refuses_a_stale_index(tmp_path):
    write_data(tmp_path, ids=["x", "y", "z"])
    with pytest.raises(ValueError, match="different chunks"):
        Searcher.load(tmp_path, "38.300", "j50")


def test_load_refuses_an_index_from_another_model(tmp_path):
    write_data(tmp_path, model_name="some/other-model")
    with pytest.raises(ValueError, match="some/other-model"):
        Searcher.load(tmp_path, "38.300", "j50")


# ---------- command line ----------


def test_cli_index_then_search(tmp_path, monkeypatch, capsys):
    write_jsonl(CHUNKS, chunks_path(tmp_path, "38.300", "j50"))
    fake = FakeModel()
    monkeypatch.setattr(specrag.cli, "load_model", lambda: fake)
    monkeypatch.setattr(specrag.search, "load_model", lambda: fake)
    base = ["--version", "j50", "--data-dir", str(tmp_path)]

    assert main(["index", "38.300", *base]) == 0
    assert "Embedded 3 chunks" in capsys.readouterr().out

    assert main(["search", "38.300", "random access", "-k", "1", *base]) == 0
    out = capsys.readouterr().out
    assert out.startswith("1. [3] Access")
    assert "random access preamble" in out


def test_cli_search_with_nothing_found(tmp_path, capsys):
    write_data(tmp_path)
    argv = ["search", "38.300", "zzzz", "--method", "bm25", "--version", "j50"]
    assert main([*argv, "--data-dir", str(tmp_path)]) == 0
    assert "No results." in capsys.readouterr().out


def test_cli_search_before_ingest_is_a_clean_error(tmp_path, capsys):
    argv = ["search", "38.300", "q", "--version", "j50", "--data-dir", str(tmp_path)]
    assert main(argv) == 1
    assert "specrag ingest" in capsys.readouterr().err


def test_cli_index_before_ingest_is_a_clean_error(tmp_path, capsys):
    assert main(["index", "38.300", "--version", "j50", "--data-dir", str(tmp_path)]) == 1
    assert "specrag ingest" in capsys.readouterr().err
