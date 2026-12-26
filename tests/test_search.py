from dataclasses import replace

import numpy as np
import pytest

import specrag.search
from helpers import CHUNKS, FakeModel, make_chunk, write_data
from specrag.chunk import Chunk, chunks_path, write_jsonl
from specrag.embed import MODEL_NAME, QUERY_PREFIX, load_vectors
from specrag.search import CANDIDATES, Searcher, build_index, fingerprint, index_file, rrf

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


def test_rrf_equal_scores_prefer_the_better_individual_rank_then_the_lower_index():
    # With k=0 all three documents score exactly 1.0: docs 10 and 99 are 1st in one list,
    # doc 3 is 2nd in both (1/2 + 1/2). Doc 3 has the lowest index but never ranked first.
    merged = rrf([[10, 3], [99, 3]], k=0)
    assert [score for _, score in merged] == [1.0, 1.0, 1.0]
    assert [doc for doc, _ in merged] == [10, 99, 3]


def test_rrf_equal_scores_and_ranks_fall_back_to_the_lower_index():
    assert [d for d, _ in rrf([[9, 7], [4, 3]])] == [4, 9, 3, 7]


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


def test_load_refuses_an_index_when_a_chunk_text_changed_but_not_its_id(tmp_path):
    changed = [replace(c, text="COMPLETELY DIFFERENT TEXT " + c.text) for c in CHUNKS]
    write_data(tmp_path, indexed=changed)  # same ids, same count, other text
    with pytest.raises(ValueError, match="different chunks"):
        Searcher.load(tmp_path, "38.300", "j50")


def test_fingerprint_changes_with_text_title_and_id_but_not_with_other_fields():
    base = fingerprint(CHUNKS)
    assert fingerprint(CHUNKS) == base
    assert fingerprint([replace(CHUNKS[0], text="x"), *CHUNKS[1:]]) != base
    assert fingerprint([replace(CHUNKS[0], title="x"), *CHUNKS[1:]]) != base
    assert fingerprint([replace(CHUNKS[0], id="x"), *CHUNKS[1:]]) != base
    assert fingerprint([replace(CHUNKS[0], path="x"), *CHUNKS[1:]]) == base  # path is not indexed


def test_load_refuses_an_index_from_another_model(tmp_path):
    write_data(tmp_path, model_name="some/other-model")
    with pytest.raises(ValueError, match="some/other-model"):
        Searcher.load(tmp_path, "38.300", "j50")


@pytest.mark.parametrize("question", ["", "   ", "???", "- _ -"])
@pytest.mark.parametrize("method", ["bm25", "vector", "hybrid"])
def test_a_question_without_words_is_an_error_for_every_method(searcher, question, method):
    with pytest.raises(ValueError, match="no searchable words"):
        searcher.search(question, method=method)


def test_non_ascii_questions_can_be_searched(searcher):
    searcher.search("π", method="bm25")  # no error: π is a word


def split_section_chunks():
    return [
        Chunk("a:1", "s", "v", "1", "Handover", "Handover", 1, 2, "handover one handover"),
        Chunk("a:2", "s", "v", "1", "Handover", "Handover", 2, 2, "handover two handover"),
        Chunk("b", "s", "v", "2", "Other", "Other", 1, 1, "handover once"),
    ]


def test_by_section_keeps_only_the_best_part_of_each_section():
    searcher = Searcher(split_section_chunks(), np.zeros((3, 2), dtype=np.float32))
    plain = searcher.search("handover", k=3, method="bm25")
    collapsed = searcher.search("handover", k=3, method="bm25", by_section=True)
    assert [h.chunk.id for h in plain] == ["a:1", "a:2", "b"]
    assert [h.chunk.id for h in collapsed] == ["a:1", "b"]


def test_by_section_still_returns_k_sections_when_parts_come_first():
    searcher = Searcher(split_section_chunks(), np.zeros((3, 2), dtype=np.float32))
    assert [h.chunk.section for h in searcher.search("handover", k=2, by_section=True, method="bm25")] == [
        "1",
        "2",
    ]


def part_two_wins_chunks():
    # "handover" is far more frequent in part 2, so the best part of section 1 is the second one
    return [
        Chunk("a:1", "s", "v", "1", "Handover", "Handover", 1, 2, "intro words first part"),
        Chunk("a:2", "s", "v", "1", "Handover", "Handover", 2, 2, "handover handover handover"),
        Chunk("b", "s", "v", "2", "Other", "Other", 1, 1, "handover once"),
    ]


def test_sources_are_the_best_part_of_each_section_by_default():
    searcher = Searcher(part_two_wins_chunks(), np.zeros((3, 2), dtype=np.float32))
    hits = searcher.sources("handover", k=2, method="bm25")
    assert [h.chunk.id for h in hits] == ["a:2", "b"]


def test_whole_sections_gives_every_part_in_order_as_one_source():
    searcher = Searcher(part_two_wins_chunks(), np.zeros((3, 2), dtype=np.float32))
    hits = searcher.sources("handover", k=2, method="bm25", whole_sections=True)
    first = hits[0].chunk
    assert first.text == "intro words first part\nhandover handover handover"
    assert (first.section, first.part, first.n_parts) == ("1", 1, 1)
    assert hits[1].chunk.text == "handover once"  # a section with one part is unchanged


def test_whole_sections_joins_the_parts_in_order_even_if_the_chunks_arrive_scrambled():
    a1, a2, b = part_two_wins_chunks()
    searcher = Searcher([a2, b, a1], np.zeros((3, 2), dtype=np.float32))
    first = searcher.sources("handover", k=2, method="bm25", whole_sections=True)[0].chunk
    assert first.text == "intro words first part\nhandover handover handover"


def test_bge_base_gets_the_same_question_hint_as_the_default(tmp_path):
    model = FakeModel()
    seen = []
    original = model.encode
    model.encode = lambda text, **kw: (seen.append(text), original(text, **kw))[1]
    Searcher(CHUNKS, np.zeros((3, 3), dtype=np.float32), model, "BAAI/bge-base-en-v1.5").search(
        "Paging Q", method="vector"
    )
    assert seen == [QUERY_PREFIX + "Paging Q"]


def test_whole_sections_stays_within_the_word_budget():
    searcher = Searcher(part_two_wins_chunks(), np.zeros((3, 2), dtype=np.float32))
    # best parts: 3 words + 2 words = 5; adding the other part of section 1 costs 4 more
    assert searcher.sources("handover", k=2, method="bm25", whole_sections=True, max_words=9)[
        0
    ].chunk.text.startswith("intro")
    tight = searcher.sources("handover", k=2, method="bm25", whole_sections=True, max_words=8)
    assert [h.chunk.text for h in tight] == ["handover handover handover", "handover once"]


def test_a_section_that_does_not_fit_keeps_its_best_part_while_later_ones_may_expand():
    chunks = [
        Chunk("a:1", "s", "v", "1", "A", "A", 1, 2, "x " * 100 + "handover"),
        Chunk("a:2", "s", "v", "1", "A", "A", 2, 2, "y " * 100),
        Chunk("b:1", "s", "v", "2", "B", "B", 1, 2, "handover handover handover b one"),
        Chunk("b:2", "s", "v", "2", "B", "B", 2, 2, "b two"),
    ]
    searcher = Searcher(chunks, np.zeros((4, 2), dtype=np.float32))
    hits = searcher.sources("handover", k=2, method="bm25", whole_sections=True, max_words=120)
    by_section = {h.chunk.section: h.chunk for h in hits}
    assert by_section["1"].n_parts == 2  # 100 extra words do not fit: still just the best part
    assert by_section["2"].n_parts == 1  # 2 extra words fit: now both parts, merged
    assert by_section["2"].text == "handover handover handover b one\nb two"


def test_k_larger_than_the_candidate_pool_is_honoured():
    many = [make_chunk(n, f"T{n}", "common word") for n in range(CANDIDATES + 30)]
    searcher = Searcher(many, np.zeros((len(many), 2), dtype=np.float32))
    assert len(searcher.search("common", k=CANDIDATES + 20, method="bm25")) == CANDIDATES + 20


@pytest.mark.parametrize("method", ["bm25", "vector", "hybrid"])
def test_k_limits_the_number_of_hits(searcher, method):
    assert len(searcher.search("handover paging random", k=1, method=method)) == 1
    assert len(searcher.search("handover paging random", k=2, method=method)) == 2


def test_vector_method_does_not_run_bm25(searcher, monkeypatch):
    monkeypatch.setattr(searcher.bm25, "top", lambda *a: pytest.fail("bm25 ran"))
    assert searcher.search("paging", method="vector")


def test_hybrid_still_returns_vector_hits_when_bm25_finds_nothing(searcher):
    assert len(searcher.search("zzzz", k=3, method="hybrid")) == 3


def test_search_passes_the_question_unchanged_with_the_prefix(searcher):
    seen = []
    original = searcher._model.encode
    searcher._model.encode = lambda text, **kw: (seen.append(text), original(text, **kw))[1]
    searcher.search("Paging Q", method="vector")
    assert seen == [QUERY_PREFIX + "Paging Q"]


def test_a_model_without_a_hint_gets_the_question_unchanged(tmp_path):
    name = "sentence-transformers/all-MiniLM-L6-v2"
    model = FakeModel()
    seen = []
    original = model.encode
    model.encode = lambda text, **kw: (seen.append(text), original(text, **kw))[1]
    Searcher(CHUNKS, np.zeros((3, 3), dtype=np.float32), model, name).search(
        "Paging Q", method="vector"
    )
    assert seen == ["Paging Q"]


def test_build_index_stores_the_model_name_and_load_uses_it(tmp_path, monkeypatch):
    name = "BAAI/bge-base-en-v1.5"
    write_data(tmp_path, model_name=name)
    loaded = []
    monkeypatch.setattr(
        specrag.search, "load_model", lambda model_name: loaded.append(model_name) or FakeModel()
    )
    searcher = Searcher.load(tmp_path, "38.300", "j50")
    assert searcher.model_name == name
    searcher.search("paging", method="vector")
    assert loaded == [name]  # the question is embedded by the model that made the index


def test_build_index_writes_the_given_model_name(tmp_path):
    path = tmp_path / "i.npz"
    build_index(CHUNKS, FakeModel(), path, "BAAI/bge-base-en-v1.5")
    assert load_vectors(path).model_name == "BAAI/bge-base-en-v1.5"
    build_index(CHUNKS, FakeModel(), path)
    assert load_vectors(path).model_name == MODEL_NAME  # the default


def test_searcher_rejects_an_unknown_embedding_model():
    with pytest.raises(ValueError, match="unknown embedding model"):
        Searcher(CHUNKS, np.zeros((3, 3), dtype=np.float32), None, "nope/model")


def test_title_is_indexed_by_both_methods(tmp_path):
    chunks = [
        Chunk("1", "s", "v", "1", "Other", "Other", 1, 1, "x"),
        Chunk("2", "s", "v", "2", "Handover", "Handover", 1, 1, "x"),
    ]
    build_index(chunks, FakeModel(), tmp_path / "i.npz")
    s = Searcher(chunks, np.load(tmp_path / "i.npz")["vectors"], FakeModel())
    assert s.search("handover", k=1, method="vector")[0].chunk.section == "2"
    assert s.search("handover", k=1, method="bm25")[0].chunk.section == "2"


def test_build_index_reports_chunks_too_long_for_the_model(tmp_path):
    class Short(FakeModel):
        max_seq_length = 3
        tokenizer = staticmethod(lambda text: {"input_ids": text.split()})

    too_long = build_index(CHUNKS, Short(), tmp_path / "i.npz")
    assert too_long == [c.id for c in CHUNKS]  # every test chunk has more than 3 words
    assert build_index(CHUNKS, FakeModel(), tmp_path / "j.npz") == []


def test_index_file_location(tmp_path):
    assert index_file(tmp_path, "38.300", "j50") == tmp_path / "index" / "38300-j50.npz"
