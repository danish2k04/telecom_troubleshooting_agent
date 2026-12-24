
import pytest

from specrag.bm25 import BM25, tokenize


def test_tokenize_lowercases_and_splits_on_punctuation():
    assert tokenize("The UE, in 5G.") == ["the", "ue", "in", "5g"]


def test_joined_terms_keep_the_whole_and_the_parts():
    assert tokenize("RRC_INACTIVE") == ["rrc_inactive", "rrc", "inactive"]
    assert tokenize("NG-RAN") == ["ng-ran", "ng", "ran"]


def test_notation_from_chunks_is_split_sensibly():
    assert tokenize("K_{offset} x^{n}") == ["k", "offset", "x", "n"]


def test_non_ascii_words_are_kept():
    assert tokenize("π Δ Ünicode café") == ["π", "δ", "ünicode", "café"]


def test_tokenize_empty():
    assert tokenize("") == []


DOCS = [tokenize(t) for t in [
    "handover handover handover of the UE",
    "random access of the UE",
    "the paging of the UE in RRC_INACTIVE state",
]]


def test_document_with_the_query_word_ranks_first():
    bm25 = BM25(DOCS)
    assert bm25.top(tokenize("paging"))[0][0] == 2
    assert bm25.top(tokenize("random access"))[0][0] == 1


def test_rare_word_outweighs_common_word():
    bm25 = BM25(DOCS)
    assert bm25.idf["paging"] > bm25.idf["ue"]


def test_repeats_help_but_with_diminishing_returns():
    # same length (10), with 1, 2 and 3 copies of "a"
    bm25 = BM25([["a"] * n + ["x"] * (10 - n) for n in (1, 2, 3)] + [["z"] * 10])
    s = bm25.scores(["a"])
    assert s[0] < s[1] < s[2]
    assert s[1] - s[0] > s[2] - s[1]  # each extra copy adds less


def test_longer_document_is_penalised():
    bm25 = BM25([["a", "x"], ["a"] + ["x"] * 30])
    s = bm25.scores(["a"])
    assert s[0] > s[1]


def test_unknown_words_and_empty_query_score_zero():
    bm25 = BM25(DOCS)
    assert bm25.top(tokenize("zzzz")) == []
    assert bm25.top([]) == []


def test_repeating_a_query_word_does_not_change_scores():
    bm25 = BM25(DOCS)
    assert bm25.scores(["paging"]) == bm25.scores(["paging", "paging"])


def test_top_respects_k_and_breaks_ties_by_index():
    bm25 = BM25([["a"], ["a"], ["a"]])
    assert [i for i, _ in bm25.top(["a"], k=2)] == [0, 1]


def test_empty_corpus_is_an_error():
    with pytest.raises(ValueError):
        BM25([])


# ---------- bm25 numbers ----------


def test_bm25_exact_scores_and_idf():
    bm25 = BM25([["a", "b"], ["a", "c", "c", "c"], ["d"]])
    assert bm25.scores(["a"]) == pytest.approx([0.5022939549, 0.3556784221, 0.0])
    assert bm25.idf["d"] == pytest.approx(0.9808292530)
    assert bm25.idf["a"] == pytest.approx(0.4700036292)


def test_bm25_all_documents_empty_does_not_divide_by_zero():
    assert BM25([[], []]).scores(["a"]) == [0.0, 0.0]
