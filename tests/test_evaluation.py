import json
from pathlib import Path

import pytest

from helpers import CHUNKS, FakeModel, FakeOllama
from specrag.answer import LLMError
from specrag.chunk import Chunk, chunks_path, read_jsonl, search_text
from specrag.embed import embed_passages
from specrag.evaluation import (
    PARAPHRASE_MAX_OVERLAP,
    STYLES,
    AnswerRecord,
    Question,
    Result,
    answers_path,
    check_evidence,
    evaluate,
    format_answer_report,
    format_report,
    hit_at_k,
    load_answers,
    load_questions,
    overlap,
    recall_at_k,
    reciprocal_rank,
    run_all,
    run_answers,
    run_method,
    summarize,
)
from specrag.search import Searcher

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


HELDOUT = TESTSET.with_name("heldout-38300-j50.jsonl")
BOTH_SETS = pytest.mark.parametrize("path", [TESTSET, HELDOUT], ids=["main", "heldout"])


@BOTH_SETS
@needs_testset
@needs_chunks
def test_every_real_question_is_grounded_in_the_real_chunks(path):
    chunks = list(read_jsonl(REAL_CHUNKS))
    assert check_evidence(load_questions(path), chunks) == []


@needs_testset
def test_the_held_out_set_shares_no_gold_section_and_no_id_with_the_main_set():
    main, held = load_questions(TESTSET), load_questions(HELDOUT)
    assert len(held) == 40
    assert {s for q in held for s in q.gold_sections}.isdisjoint(
        {s for q in main for s in q.gold_sections}
    )
    assert {q.id for q in held}.isdisjoint({q.id for q in main})


@BOTH_SETS
@needs_testset
@needs_chunks
def test_paraphrase_questions_really_avoid_the_spec_words(path):
    text: dict[str, str] = {}
    for c in read_jsonl(REAL_CHUNKS):
        text[c.section] = text.get(c.section, "") + " " + c.title + " " + c.text
    too_close = [
        (q.id, round(overlap(q.question, " ".join(text[s] for s in q.gold_sections)), 2))
        for q in load_questions(path)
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


# ---------- running the test set against the search methods ----------


def q(id_: str, gold: tuple[str, ...], style: str = "keyword", text: str = "handover") -> Question:
    return Question(id_, text, gold, "evidence", style)


def test_result_rank_is_the_position_of_the_first_gold_section():
    assert Result(q("a", ("2",)), ("1", "2", "3")).rank == 2
    assert Result(q("a", ("3", "2")), ("1", "2", "3")).rank == 2  # the first of several wins
    assert Result(q("a", ("9",)), ("1", "2", "3")).rank is None
    assert Result(q("a", ("1",)), ()).rank is None


@pytest.fixture
def searcher():
    model = FakeModel()
    vectors = embed_passages(model, [search_text(c) for c in CHUNKS])
    return Searcher(CHUNKS, vectors, model)


QUESTIONS = [
    q("q1", ("1",), text="handover"),
    q("q2", ("2",), style="paraphrase", text="paging"),
    q("q3", ("3",), text="random access"),
    q("q4", ("1",), text="zzzz"),  # nothing matches by keyword
]


def test_run_method_returns_distinct_sections_for_every_question(searcher):
    results = run_method(searcher, QUESTIONS, "bm25", depth=3)
    assert [r.question.id for r in results] == ["q1", "q2", "q3", "q4"]
    assert [r.rank for r in results[:3]] == [1, 1, 1]
    assert results[3].ranked == ()  # bm25 finds no word of "zzzz": not found, not an error
    assert all(len(set(r.ranked)) == len(r.ranked) for r in results)


def test_run_method_depth_limits_how_many_sections_come_back(searcher):
    assert len(run_method(searcher, QUESTIONS[:1], "vector", depth=2)[0].ranked) == 2


def test_summarize_matches_the_metric_functions(searcher):
    results = run_method(searcher, QUESTIONS, "bm25", depth=3)
    scores = summarize(results, ks=(1, 3))
    assert scores["hit@1"] == pytest.approx(3 / 4)
    assert scores["mrr"] == pytest.approx(3 / 4)


def make_results():
    ranked = {
        "bm25": [("1", "2"), ("3", "2"), ()],  # ranks: 1, 2, not found
        "hybrid": [("1",), ("2",), ("3",)],  # ranks: 1, 1, 1
    }
    questions = [q("k1", ("1",)), q("p1", ("2",), "paraphrase"), q("p2", ("3",), "paraphrase")]
    return {
        method: [Result(question, r) for question, r in zip(questions, rows, strict=True)]
        for method, rows in ranked.items()
    }


def test_format_report_has_a_table_per_style_with_counts():
    report = format_report(make_results(), ks=(1, 3))
    assert "== all (3 questions) ==" in report
    assert "== keyword (1 questions) ==" in report
    assert "== paraphrase (2 questions) ==" in report
    all_block = report.split("== keyword")[0]
    assert "1/3  33%" in all_block  # bm25 hit@1: only k1
    assert "3/3 100%" in all_block  # hybrid hit@1: all three
    assert "0.500" in all_block  # bm25 MRR: (1/1 + 1/2 + 0) / 3


def test_format_report_lists_the_questions_each_method_missed():
    report = format_report(make_results(), ks=(1, 3))
    assert "  bm25      1  p2" in report
    assert "  hybrid    0  -" in report
    assert "  all       0  -" in report


def test_format_report_names_questions_missed_by_every_method():
    results = {
        "a": [Result(q("x", ("1",)), ()), Result(q("y", ("1",)), ("1",))],
        "b": [Result(q("x", ("1",)), ("2",)), Result(q("y", ("1",)), ("1",))],
    }
    assert "  all       1  x" in format_report(results, ks=(1,))


def test_format_report_skips_a_style_with_no_questions():
    results = {"a": [Result(q("x", ("1",)), ("1",))]}  # only keyword questions
    report = format_report(results, ks=(1,))
    assert "== keyword (1 questions) ==" in report and "== paraphrase" not in report


def test_run_all_uses_the_reporting_order(searcher):
    assert list(run_all(searcher, QUESTIONS, depth=2)) == ["bm25", "vector", "hybrid"]


# ---------- evaluating the model's answers ----------


def record(
    id_="q1",
    gold=("2",),
    retrieved=("1", "2"),
    cited=("2",),
    refused=False,
    style="keyword",
    evidence_in_context=True,
    contradictory=False,
):
    unknown = tuple(s for s in cited if s not in retrieved)
    return AnswerRecord(
        id_, style, "?", gold, "text", retrieved, cited, unknown, refused,
        contradictory, evidence_in_context,
    )  # fmt: skip


def test_the_four_outcomes_of_an_answer():
    assert record(cited=("2",)).outcome == "cited_gold"
    assert record(cited=("1",)).outcome == "cited_other"
    assert record(cited=()).outcome == "uncited"
    assert record(cited=(), refused=True).outcome == "refused"
    assert record(cited=("2",), refused=True).outcome == "refused"  # a refusal wins


def test_gold_retrieved_and_cited_gold_use_any_of_several_gold_sections():
    r = record(gold=("5", "2"), retrieved=("1", "2"), cited=("1", "2"))
    assert r.gold_retrieved and r.cited_gold
    assert not record(gold=("9",), retrieved=("1", "2")).gold_retrieved


def test_answers_path_makes_the_model_name_safe_for_a_file_name(tmp_path):
    path = answers_path(tmp_path, "38.300", "j50", "llama3.1:8b", 5)
    assert path == tmp_path / "answers" / "38300-j50-llama3.1-8b-k5.jsonl"
    assert answers_path(tmp_path, "38.300", "j50", "org/m:latest", 3).name == (
        "38300-j50-org-m-latest-k3.jsonl"
    )


def test_whole_sections_answers_go_to_their_own_file(tmp_path):
    plain = answers_path(tmp_path, "38.300", "j50", "m", 5)
    whole = answers_path(tmp_path, "38.300", "j50", "m", 5, whole_sections=True)
    assert whole.name == "38300-j50-m-k5-whole.jsonl" and whole != plain


@pytest.fixture
def ollama():
    fake = FakeOllama()
    fake.body = json.dumps({"message": {"role": "assistant", "content": "It is so [§2]."}})
    yield fake
    fake.stop()


def test_run_answers_saves_one_record_per_question(searcher, ollama, tmp_path):
    path = tmp_path / "answers" / "a.jsonl"  # the folder does not exist yet
    messages = []
    records = run_answers(searcher, QUESTIONS[:3], path, base_url=ollama.url, progress=messages.append)
    assert [r.id for r in records] == ["q1", "q2", "q3"]
    assert records[1].gold == ("2",) and records[1].cited == ("2",) and records[1].style == "paraphrase"
    assert records[1].retrieved[0] == "2" and records[1].text == "It is so [§2]."
    assert len(path.read_text(encoding="utf-8").splitlines()) == 3
    assert load_answers(path) == records  # saved and loaded identically
    assert messages[0].startswith("1/3 q1:") and len(messages) == 3


def test_run_answers_does_not_ask_again_for_answers_already_saved(searcher, ollama, tmp_path):
    path = tmp_path / "a.jsonl"
    run_answers(searcher, QUESTIONS[:2], path, base_url=ollama.url)
    assert len(ollama.requests) == 2
    run_answers(searcher, QUESTIONS[:3], path, base_url=ollama.url)
    assert len(ollama.requests) == 3  # only q3 was new
    run_answers(searcher, QUESTIONS[:3], path, base_url=ollama.url)
    assert len(ollama.requests) == 3  # nothing new at all


def test_a_failure_part_way_keeps_the_earlier_answers_and_a_rerun_continues(
    searcher, ollama, tmp_path
):
    path = tmp_path / "a.jsonl"
    run_answers(searcher, QUESTIONS[:1], path, base_url=ollama.url)
    ollama.status = 500
    with pytest.raises(LLMError, match="HTTP 500"):
        run_answers(searcher, QUESTIONS, path, base_url=ollama.url)
    assert [r.id for r in load_answers(path)] == ["q1"]  # nothing lost
    ollama.status = 200
    asked_before = len(ollama.requests)
    records = run_answers(searcher, QUESTIONS, path, base_url=ollama.url)
    assert [r.id for r in records] == ["q1", "q2", "q3", "q4"]
    assert len(ollama.requests) - asked_before == 3  # q1 was not repeated


def test_run_answers_passes_model_and_k_to_the_model(searcher, ollama, tmp_path):
    run_answers(searcher, QUESTIONS[:1], tmp_path / "a.jsonl", model="m:7", k=1, base_url=ollama.url)
    _, payload = ollama.requests[0]
    assert payload["model"] == "m:7"
    assert payload["messages"][1]["content"].count("[§") == 1


def test_a_bad_line_in_a_saved_answers_file_names_the_line(tmp_path):
    path = tmp_path / "a.jsonl"
    path.write_text(json.dumps({"id": "q1", "evidence_in_context": True}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"a\.jsonl:1: bad answer line"):
        load_answers(path)


def test_answer_report_separates_retrieval_failures_from_model_failures():
    records = [
        record("a", cited=("2",)),  # gold retrieved, cited it
        record("b", cited=("2",)),
        record("c", cited=("1",)),  # gold retrieved, cited another section
        record("d", cited=(), refused=True),  # gold retrieved, refused
        record("e", retrieved=("1",), cited=(), refused=True, evidence_in_context=False),  # gold missing, refused
        record("f", retrieved=("1",), cited=("1",), style="paraphrase", evidence_in_context=False),  # gold missing, answered
        record("g", cited=("9",), style="paraphrase"),  # cites a section it was not given
        record("h", cited=(), refused=True, evidence_in_context=False),  # wrong part, refused
        record("i", cited=("2",), contradictory=True),  # answered but also says "not found"
    ]
    report = format_answer_report(records, "m:1", 2)
    assert "Answers by m:1 with k=2 sections given (9 questions)" in report
    all_block = report.split("== keyword")[0]

    def numbers(label):
        row = next(x for x in all_block.splitlines() if x.startswith(label))
        return [int(x) for x in row.split()[-5:]]  # n, refused, cited gold, cited other, no cite

    assert numbers("answer text given") == [6, 1, 3, 2, 0]
    assert numbers("right section, wrong part") == [1, 1, 0, 0, 0]
    assert numbers("gold not retrieved") == [2, 1, 0, 1, 0]
    assert "citing a section the model was not given: 1 (g)" in report
    assert "also say it is not in the sources: 1 (i)" in report
    assert "== keyword (7 questions) ==" in report and "== paraphrase (2 questions) ==" in report


def test_context_tells_apart_a_missing_section_from_the_wrong_part_of_the_right_one():
    assert record().context == "answer text given"
    assert record(evidence_in_context=False).context == "right section, wrong part"
    assert record(retrieved=("1",), evidence_in_context=False).context == "gold not retrieved"


def test_answers_saved_by_an_older_version_ask_for_a_rerun(tmp_path):
    path = tmp_path / "old.jsonl"
    old = {"id": "q1", "style": "keyword", "question": "?", "gold": ["1"], "text": "t",
           "retrieved": ["1"], "cited": [], "unknown": [], "refused": True}
    path.write_text(json.dumps(old) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="older version; delete the file"):
        load_answers(path)


def test_run_answers_records_whether_the_reference_sentence_was_given_to_the_model(
    searcher, ollama, tmp_path
):
    good = Question("g", "handover", ("1",), "A handover moves the UE to another cell.", "keyword")
    bad = Question("b", "handover", ("1",), "a sentence that is nowhere in the sections", "keyword")
    records = run_answers(searcher, [good, bad], tmp_path / "a.jsonl", base_url=ollama.url)
    assert [r.evidence_in_context for r in records] == [True, False]
    assert [r.context for r in records] == ["answer text given", "right section, wrong part"]


def test_the_reference_sentence_counts_as_given_when_any_section_has_it_not_just_the_first(
    searcher, ollama, tmp_path
):
    # "handover" ranks section 1 first, but the evidence is in section 3, which is also given
    q = Question("q", "handover", ("3",), "random access preamble.", "keyword")
    records = run_answers(searcher, [q], tmp_path / "a.jsonl", base_url=ollama.url)
    assert records[0].retrieved[0] == "1" and "3" in records[0].retrieved
    assert records[0].evidence_in_context is True


def test_the_paraphrase_cut_is_70_percent_of_the_content_words():
    # test_evaluation's own checks import this constant, so pin its value here
    assert PARAPHRASE_MAX_OVERLAP == 0.7


def test_run_answers_records_a_contradictory_answer(searcher, ollama, tmp_path):
    ollama.body = json.dumps({"message": {"content": "Yes [§2]. NOT FOUND IN THE PROVIDED SECTIONS"}})
    records = run_answers(searcher, QUESTIONS[:1], tmp_path / "a.jsonl", base_url=ollama.url)
    assert records[0].contradictory and not records[0].refused


def test_answer_report_with_no_answers_is_an_error():
    with pytest.raises(ValueError, match="no answers"):
        format_answer_report([], "m", 5)
