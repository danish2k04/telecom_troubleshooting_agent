import json
from pathlib import Path

import pytest

from specrag.chunk import Chunk, chunks_path, read_jsonl
from specrag.evaluation import (
    PARAPHRASE_MAX_OVERLAP,
    STYLES,
    Question,
    check_evidence,
    evaluate,
    hit_at_k,
    load_questions,
    overlap,
    recall_at_k,
    reciprocal_rank,
)

RANKED = ["9.2.5", "6.5", "9.2.5", "4.1"]  # the same section may appear twice (two parts)


def test_hit_at_k_depends_on_the_cutoff():
    assert hit_at_k(RANKED, {"6.5"}, 1) == 0.0
    assert hit_at_k(RANKED, {"6.5"}, 2) == 1.0


def test_hit_at_k_with_several_gold_sections_needs_only_one():
    assert hit_at_k(RANKED, {"zz", "4.1"}, 4) == 1.0


def test_recall_counts_the_fraction_of_gold_found():
    assert recall_at_k(RANKED, {"9.2.5", "6.5", "zz", "yy"}, 3) == 0.5
    assert recall_at_k(RANKED, {"9.2.5"}, 1) == 1.0


def test_a_repeated_section_is_counted_once():
    assert recall_at_k(["a", "a", "a"], {"a", "b"}, 3) == 0.5


def test_reciprocal_rank_is_one_over_the_first_gold_position():
    assert reciprocal_rank(RANKED, {"9.2.5"}, 4) == 1.0
    assert reciprocal_rank(RANKED, {"6.5"}, 4) == 0.5
    assert reciprocal_rank(RANKED, {"4.1", "6.5"}, 4) == 0.5  # first of the two wins
    assert reciprocal_rank(RANKED, {"4.1"}, 4) == 0.25


def test_reciprocal_rank_is_zero_when_outside_the_cutoff_or_absent():
    assert reciprocal_rank(RANKED, {"4.1"}, 3) == 0.0
    assert reciprocal_rank(RANKED, {"nope"}, 4) == 0.0
    assert reciprocal_rank([], {"a"}, 5) == 0.0


def test_evaluate_averages_over_questions():
    results = [
        (["a", "b", "c"], {"a"}),  # rank 1
        (["x", "a", "c"], {"a"}),  # rank 2
        (["x", "y", "z"], {"a"}),  # not found
        (["x", "y", "a"], {"a", "q"}),  # rank 3, half the gold
    ]
    scores = evaluate(results, ks=(1, 3))
    assert scores["hit@1"] == pytest.approx(1 / 4)
    assert scores["hit@3"] == pytest.approx(3 / 4)
    assert scores["recall@3"] == pytest.approx((1 + 1 + 0 + 0.5) / 4)
    assert scores["mrr"] == pytest.approx((1 + 0.5 + 0 + 1 / 3) / 4)


def test_bad_input_is_rejected_loudly():
    with pytest.raises(ValueError, match="gold"):
        hit_at_k(["a"], set(), 1)
    with pytest.raises(ValueError, match="k must"):
        recall_at_k(["a"], {"a"}, 0)
    with pytest.raises(ValueError, match="no results"):
        evaluate([])


TESTSET = Path(__file__).parent.parent / "testset" / "38300-j50.jsonl"


REAL_CHUNKS = chunks_path(Path(__file__).parents[1] / "data", "38.300", "j50")


needs_testset = pytest.mark.skipif(not TESTSET.exists(), reason="testset/ not present")


needs_chunks = pytest.mark.skipif(not REAL_CHUNKS.exists(), reason="run `specrag ingest` first")


def line(**overrides) -> str:
    row = {
        "id": "q01",
        "question": "What?",
        "gold_sections": ["1.1"],
        "evidence": "some words",
        "style": "keyword",
    }
    return json.dumps({**row, **overrides})


def write(tmp_path, *lines: str) -> Path:
    path = tmp_path / "t.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_load_valid_line(tmp_path):
    assert load_questions(write(tmp_path, line())) == [
        Question("q01", "What?", ("1.1",), "some words", "keyword")
    ]


def test_blank_lines_are_skipped(tmp_path):
    assert len(load_questions(write(tmp_path, line(), "", line(id="q02")))) == 2


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (line(style="fancy"), "style must be"),
        (line(gold_sections=[]), "non-empty"),
        (line(gold_sections=[""]), "non-empty"),
        (line(question="  "), "must not be empty"),
        (line(evidence=""), "must not be empty"),
        ("{not json", "bad test-set line"),
        (json.dumps({"id": "q1"}), "bad test-set line"),
    ],
)
def test_malformed_lines_name_the_line(tmp_path, bad, message):
    with pytest.raises(ValueError, match=message) as err:
        load_questions(write(tmp_path, line(id="q00"), bad))
    assert "t.jsonl:2" in str(err.value)


def test_duplicate_ids_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="duplicate id q01"):
        load_questions(write(tmp_path, line(), line()))


def test_empty_file_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        load_questions(write(tmp_path, ""))


# ---------- evidence check ----------


def chunk(section: str, text: str, part: int = 1, n_parts: int = 1) -> Chunk:
    return Chunk(f"id{section}{part}", "38.300", "j50", section, "T", "T", part, n_parts, text)


def question(**overrides) -> Question:
    base = dict(id="q1", question="?", gold_sections=("1.1",), evidence="blue cat", style="keyword")
    return Question(**{**base, **overrides})


def test_evidence_found_ignores_whitespace_differences():
    chunks = [chunk("1.1", "the  blue\ncat sat")]
    assert check_evidence([question()], chunks) == []


def test_evidence_may_be_in_any_part_of_a_split_section():
    chunks = [chunk("1.1", "first part", 1, 2), chunk("1.1", "a blue cat here", 2, 2)]
    assert check_evidence([question()], chunks) == []


def test_evidence_in_the_wrong_section_is_reported():
    chunks = [chunk("1.1", "nothing here"), chunk("2.2", "a blue cat")]
    assert "not in ['1.1']" in check_evidence([question()], chunks)[0]


def test_a_quote_that_also_appears_in_another_section_is_ambiguous():
    chunks = [chunk("1.1", "a blue cat"), chunk("2.2", "another blue cat")]
    assert "also appears in ['2.2']" in check_evidence([question()], chunks)[0]


def test_a_quote_in_two_gold_sections_is_fine():
    chunks = [chunk("1.1", "a blue cat"), chunk("2.2", "another blue cat")]
    assert check_evidence([question(gold_sections=("1.1", "2.2"))], chunks) == []


def test_unknown_gold_section_is_reported():
    problems = check_evidence([question(gold_sections=("9.9",))], [chunk("1.1", "blue cat")])
    assert "no chunk for gold section" in problems[0]


def test_evidence_must_not_straddle_two_sections():
    chunks = [chunk("1.1", "a blue"), chunk("1.2", "cat sat")]
    assert check_evidence([question(gold_sections=("1.1", "1.2"))], chunks) != []


# ---------- the real test set ----------


@needs_testset
def test_real_testset_is_well_formed_and_balanced():
    questions = load_questions(TESTSET)
    assert len(questions) == 126
    styles = {s: sum(q.style == s for q in questions) for s in STYLES}
    assert styles["keyword"] >= 50 and styles["paraphrase"] >= 50
    assert len({q.gold_sections[0] for q in questions}) == len(questions)  # one question each
    assert sum(len(q.gold_sections) > 1 for q in questions) >= 5  # some have several answers


@needs_testset
@needs_chunks
def test_every_real_question_is_grounded_in_the_real_chunks():
    chunks = list(read_jsonl(REAL_CHUNKS))
    assert check_evidence(load_questions(TESTSET), chunks) == []


@needs_testset
@needs_chunks
def test_paraphrase_questions_really_avoid_the_spec_words():
    text: dict[str, str] = {}
    for c in read_jsonl(REAL_CHUNKS):
        text[c.section] = text.get(c.section, "") + " " + c.title + " " + c.text
    too_close = [
        (q.id, round(overlap(q.question, " ".join(text[s] for s in q.gold_sections)), 2))
        for q in load_questions(TESTSET)
        if q.style == "paraphrase"
        and overlap(q.question, " ".join(text[s] for s in q.gold_sections)) >= PARAPHRASE_MAX_OVERLAP
    ]
    assert too_close == []


# ---------- metrics ----------


def test_recall_ignores_gold_found_beyond_k():
    assert recall_at_k(["a", "b"], {"a", "b"}, 1) == 0.5


def test_evaluate_default_cutoffs():
    scores = evaluate([(["x"] * 7 + ["a"], {"a"})])
    assert set(scores) == {f"{m}@{k}" for m in ("hit", "recall") for k in (1, 3, 5, 10)} | {"mrr"}
    assert scores["hit@5"] == 0.0 and scores["hit@10"] == 1.0
    assert scores["mrr"] == pytest.approx(1 / 8)


def test_evaluate_without_cutoffs_is_an_error():
    with pytest.raises(ValueError, match="at least one cutoff"):
        evaluate([(["a"], {"a"})], ks=())


def write_line(tmp_path, text: str, encoding="utf-8"):
    path = tmp_path / "t.jsonl"
    path.write_bytes((text + "\n").encode(encoding))
    return path


@pytest.mark.parametrize(
    "overrides",
    [
        {"gold_sections": "9.2.5"},  # a string, not a list: must not become ('9', '.', '2', ...)
        {"gold_sections": 5},
        {"gold_sections": [1]},
        {"gold_sections": [None]},
        {"gold_sections": [["1.1"]]},
        {"question": None},
        {"evidence": ["a"]},
        {"id": ["a"]},
        {"id": 5},
        {"style": None},
    ],
)
def test_wrongly_typed_fields_are_clean_errors_with_the_line_number(tmp_path, overrides):
    with pytest.raises(ValueError, match=r"t\.jsonl:1"):
        load_questions(write_line(tmp_path, line(**overrides)))


def test_a_utf8_bom_is_accepted(tmp_path):
    path = write_line(tmp_path, line(), encoding="utf-8-sig")
    assert load_questions(path)[0].id == "q01"


def test_evidence_whitespace_is_squashed_on_the_quote_too():
    assert check_evidence([question(evidence="blue   cat\n")], [chunk("1.1", "a blue cat")]) == []


def test_evidence_may_continue_from_one_part_into_the_next():
    chunks = [chunk("1.1", "a blue", 1, 2), chunk("1.1", "cat sat", 2, 2)]
    assert check_evidence([question()], chunks) == []


def test_evidence_inside_a_longer_word_does_not_count():
    assert check_evidence([question(evidence="lue cat")], [chunk("1.1", "a blue cat")]) != []
    assert check_evidence([question(evidence="blue ca")], [chunk("1.1", "a blue cat")]) != []
    assert check_evidence([question(evidence="blue cat")], [chunk("1.1", "a ablue cat")]) != []


def test_evidence_that_starts_or_ends_with_punctuation_still_matches():
    chunks = [chunk("1.1", "see (blue cat) now")]
    assert check_evidence([question(evidence="(blue cat)")], chunks) == []


def test_overlap_measures_shared_content_words():
    assert overlap("How does paging work?", "paging works by ...") == 1.0  # plural 's' is cut
    assert overlap("handover", "nothing here") == 0.0
    assert overlap("the of and", "anything") == 0.0  # only stopwords: no content words
