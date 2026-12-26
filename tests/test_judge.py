import json

import pytest

from helpers import CHUNKS, FakeModel, FakeOllama
from specrag.chunk import Chunk, search_text
from specrag.embed import embed_passages
from specrag.evaluation import AnswerRecord, Question
from specrag.judge import (
    CORRECTNESS,
    CORRECTNESS_RULES,
    SUPPORT,
    SUPPORT_RULES,
    Judgement,
    Label,
    OverlapScores,
    answer_sha,
    auc,
    check_labels_match,
    cited_source_text,
    correctness_messages,
    format_agreement,
    format_judged_summary,
    format_overlap_report,
    judge_answers,
    judge_path,
    load_judgements,
    load_labels,
    novel_word_share,
    overlap_scores,
    parse_verdict,
    reference_recall,
    strip_citations,
    support_messages,
)
from specrag.search import Searcher

# ---------- reading the judge's reply ----------


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("CORRECT", "CORRECT"),
        ("correct", "CORRECT"),
        ("  Partial.\n", "PARTIAL"),
        ("WRONG - it answers a different question", "WRONG"),
        ("**WRONG**", "WRONG"),
        ("The verdict is PARTIAL.", "PARTIAL"),  # only one allowed word is mentioned
        ("It is neither correct nor wrong", "UNPARSEABLE"),  # two different allowed words
        ("I am not sure", "UNPARSEABLE"),
        ("", "UNPARSEABLE"),
    ],
)
def test_parse_verdict_for_correctness(reply, expected):
    assert parse_verdict(reply, CORRECTNESS) == expected


def test_unsupported_is_not_mistaken_for_supported():
    assert parse_verdict("UNSUPPORTED", SUPPORT) == "UNSUPPORTED"
    assert parse_verdict("SUPPORTED", SUPPORT) == "SUPPORTED"
    assert parse_verdict("Unsupported: claim 2 is missing.", SUPPORT) == "UNSUPPORTED"


def test_the_first_word_wins_even_if_another_allowed_word_follows():
    assert parse_verdict("CORRECT, though some would say WRONG", CORRECTNESS) == "CORRECT"


# ---------- the prompts ----------


def test_citation_tags_are_removed_before_judging():
    assert strip_citations("It is so [§9.2.5].  And [§6.5, §A.1] more\n text") == "It is so . And more text"


def test_the_correctness_prompt_has_question_reference_and_answer_but_no_tags():
    messages = correctness_messages("Why?", "Because X.", "Because X [§1].")
    assert messages[0]["content"] == CORRECTNESS_RULES
    user = messages[1]["content"]
    assert "Question: Why?" in user and "Reference passage: Because X." in user
    assert "Answer: Because X ." in user and "[§" not in user
    assert user.index("Question") < user.index("Reference") < user.index("Answer")


def test_the_support_prompt_has_the_sources_and_the_answer():
    messages = support_messages("[§1] T\ntext", "Claim [§1].")
    assert messages[0]["content"] == SUPPORT_RULES
    assert "Sources:\n\n[§1] T\ntext" in messages[1]["content"]
    assert "Answer: Claim ." in messages[1]["content"]


def test_the_rules_name_every_allowed_verdict():
    assert all(word in CORRECTNESS_RULES for word in CORRECTNESS)
    assert all(word in SUPPORT_RULES for word in SUPPORT)


# ---------- running the judge ----------


def make_record(id_="q1", refused=False, cited=("2",), text="The network pages the UE [§2]."):
    return AnswerRecord(
        id_, "keyword", "paging", ("2",), text, ("2", "1"), cited, (), refused, False, True
    )


QUESTIONS = {
    "q1": Question("q1", "paging", ("2",), "The network pages the UE with paging messages.", "keyword"),
    "q2": Question("q2", "paging", ("2",), "ref two", "keyword"),
    "q3": Question("q3", "paging", ("2",), "ref three", "keyword"),
}


@pytest.fixture
def searcher():
    model = FakeModel()
    return Searcher(CHUNKS, embed_passages(model, [search_text(c) for c in CHUNKS]), model)


@pytest.fixture
def ollama():
    fake = FakeOllama()

    def respond(payload):
        system = payload["messages"][0]["content"]
        return "CORRECT" if "grade answers" in system else "SUPPORTED"

    fake.responder = respond
    yield fake
    fake.stop()


def test_a_normal_answer_gets_both_verdicts_and_a_refusal_gets_none(searcher, ollama, tmp_path):
    records = [make_record("q1"), make_record("q2", refused=True, cited=())]
    path = tmp_path / "j" / "j.jsonl"
    messages = []
    judged = judge_answers(
        records, QUESTIONS, searcher, path, k=2, base_url=ollama.url, progress=messages.append
    )
    assert [(j.id, j.correctness, j.support) for j in judged] == [
        ("q1", "CORRECT", "SUPPORTED"),
        ("q2", "SKIPPED", "SKIPPED"),
    ]
    assert len(ollama.requests) == 2  # two calls for q1, none for the refusal
    assert load_judgements(path) == judged and len(messages) == 2


def test_the_support_judge_sees_the_cited_section_text_and_the_correctness_judge_the_reference(
    searcher, ollama, tmp_path
):
    judge_answers([make_record("q1")], QUESTIONS, searcher, tmp_path / "j.jsonl", k=2,
                  model="judge:1", base_url=ollama.url)  # fmt: skip
    correctness, support = (payload for _, payload in ollama.requests)
    assert correctness["model"] == support["model"] == "judge:1"
    assert "The network pages the UE with paging messages." in correctness["messages"][1]["content"]
    sources = support["messages"][1]["content"]
    assert "[§2] Paging" in sources and "random access" not in sources  # only the cited section


def test_an_answer_that_cites_nothing_is_only_judged_for_correctness(searcher, ollama, tmp_path):
    judged = judge_answers(
        [make_record("q3", cited=(), text="It pages.")], QUESTIONS, searcher,
        tmp_path / "j.jsonl", k=2, base_url=ollama.url,
    )  # fmt: skip
    assert (judged[0].correctness, judged[0].support) == ("CORRECT", "SKIPPED")
    assert len(ollama.requests) == 1


def test_a_cited_section_the_model_was_not_given_cannot_be_checked(searcher, ollama, tmp_path):
    judged = judge_answers(
        [make_record("q1", cited=("99",))], QUESTIONS, searcher, tmp_path / "j.jsonl", k=2,
        base_url=ollama.url,
    )  # fmt: skip
    assert judged[0].support == "SKIPPED"


def test_a_reply_that_is_not_a_verdict_is_recorded_as_unparseable(searcher, ollama, tmp_path):
    ollama.responder = lambda payload: "Hmm, hard to say."
    judged = judge_answers([make_record("q1")], QUESTIONS, searcher, tmp_path / "j.jsonl", k=2,
                           base_url=ollama.url)  # fmt: skip
    assert (judged[0].correctness, judged[0].support) == ("UNPARSEABLE", "UNPARSEABLE")
    assert judged[0].raw_correctness == "Hmm, hard to say."


def test_judging_resumes_and_does_not_repeat_finished_answers(searcher, ollama, tmp_path):
    path = tmp_path / "j.jsonl"
    judge_answers([make_record("q1")], QUESTIONS, searcher, path, k=2, base_url=ollama.url)
    assert len(ollama.requests) == 2
    judge_answers([make_record("q1"), make_record("q2")], QUESTIONS, searcher, path, k=2,
                  base_url=ollama.url)  # fmt: skip
    assert len(ollama.requests) == 4  # only q2 was new
    judge_answers([make_record("q1"), make_record("q2")], QUESTIONS, searcher, path, k=2,
                  base_url=ollama.url)  # fmt: skip
    assert len(ollama.requests) == 4


def test_judge_file_name_names_both_models(tmp_path):
    answers = tmp_path / "answers" / "38300-j50-llama3.1-8b-k5.jsonl"
    path = judge_path(tmp_path, answers, "qwen2.5:7b")
    assert path == tmp_path / "judgements" / "38300-j50-llama3.1-8b-k5--judged-by-qwen2.5-7b.jsonl"


def test_a_bad_judgement_line_names_the_line(tmp_path):
    path = tmp_path / "j.jsonl"
    path.write_text(json.dumps({"id": "q1"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"j\.jsonl:1: bad judgement line"):
        load_judgements(path)


# ---------- human labels ----------


def test_labels_load_and_reject_bad_lines(tmp_path):
    path = tmp_path / "l.jsonl"
    row = {"id": "q1", "correct": "C", "supported": "S", "answer_sha": "abc", "note": "ignored"}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert load_labels(path) == {"q1": Label("q1", "C", "S", "abc")}
    path.write_text(json.dumps({"id": "q1"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"l\.jsonl:1: bad label line"):
        load_labels(path)


def test_labels_for_a_different_answer_are_refused():
    record = make_record("q1", text="old answer")
    good = {"q1": Label("q1", "C", "S", answer_sha("old answer"))}
    check_labels_match([record], good)  # no error
    stale = {"q1": Label("q1", "C", "S", answer_sha("an answer that has since changed"))}
    with pytest.raises(ValueError, match="changed since they were labelled: q1"):
        check_labels_match([record], stale)


def test_answer_sha_depends_on_the_text():
    assert answer_sha("a") == answer_sha("a") != answer_sha("b")
    assert len(answer_sha("a")) == 16


# ---------- agreement and summary ----------


def judgements_and_labels():
    judged = [
        Judgement("a", "CORRECT", "SUPPORTED", "", ""),  # human: C S -> agree, agree
        Judgement("b", "CORRECT", "SUPPORTED", "", ""),  # human: P U -> disagree both
        Judgement("c", "WRONG", "UNSUPPORTED", "", ""),  # human: W U -> agree both
        Judgement("d", "PARTIAL", "UNSUPPORTED", "", ""),  # human: C S -> disagree, false alarm
        Judgement("e", "SKIPPED", "SKIPPED", "", ""),  # human: R - -> not compared
        Judgement("f", "UNPARSEABLE", "SKIPPED", "", ""),  # human: C N -> correctness only
    ]
    labels = {
        j: Label(j, c, s, "x")
        for j, c, s in [("a", "C", "S"), ("b", "P", "U"), ("c", "W", "U"), ("d", "C", "S"),
                        ("e", "R", "-"), ("f", "C", "N")]  # fmt: skip
    }
    return judged, labels


def test_agreement_report_counts_agreements_catches_and_false_alarms():
    judged, labels = judgements_and_labels()
    report = format_agreement(judged, labels, "j:1")
    assert "Judge j:1 compared with the human labels" in report
    assert "Correctness (5 answers that were not refused)" in report
    assert "exact agreement 2/5 (40%)" in report  # a and c
    # "fully correct or not": a (both yes) and c (both no) agree; b, d and f do not
    assert "'fully correct or not' 2/5 (40%)" in report
    assert "Support (4 answers with a citation)" in report
    assert "exact agreement 2/4 (50%)" in report
    assert "unsupported answers caught 1/2" in report  # c caught, b missed
    assert "false alarms on supported answers 1/2" in report  # d


def test_agreement_report_confusion_tables_show_the_right_cells():
    judged, labels = judgements_and_labels()
    lines = format_agreement(judged, labels, "j").splitlines()
    correct_row = next(x for x in lines if x.startswith("CORRECT "))
    # human CORRECT: judge said CORRECT once (a), PARTIAL once (d), UNPARSEABLE once (f)
    assert [int(x) for x in correct_row.split()[1:]] == [1, 1, 0, 1]


def test_agreement_with_no_overlap_between_judgements_and_labels_is_an_error():
    with pytest.raises(ValueError, match="No judged answers have a human label"):
        format_agreement([Judgement("zz", "CORRECT", "SUPPORTED", "", "")], {}, "j")


def test_judged_summary_counts_verdicts_by_style():
    records = [
        make_record("a"),
        make_record("b"),
        AnswerRecord("c", "paraphrase", "?", ("1",), "t", (), (), (), True, False, False),
    ]
    judged = [
        Judgement("a", "CORRECT", "SUPPORTED", "", ""),
        Judgement("b", "WRONG", "UNSUPPORTED", "", ""),
        Judgement("c", "SKIPPED", "SKIPPED", "", ""),
    ]
    report = format_judged_summary(records, judged, "m", "j")
    assert "Answers by m, graded by j" in report
    assert "== all (3 questions) ==" in report
    assert "refused 1  |  correct 1  partial 0  wrong 1  unparseable 0" in report
    assert "supported 1  unsupported 1  unparseable 0" in report
    assert "== keyword (2 questions) ==" in report and "== paraphrase (1 questions) ==" in report


# ---------- word-overlap scores ----------


def test_reference_recall_is_the_share_of_the_reference_words_the_answer_contains():
    reference = "The UE stores the report for 48 hours"
    assert reference_recall(reference, "The UE stores the report for 48 hours [§1].") == 1.0
    # content words (2-letter words and numbers like "ue" and "48" are ignored): store, report, hour
    assert reference_recall(reference, "The report is kept 48 hours") == pytest.approx(2 / 3)
    assert reference_recall(reference, "Something else entirely") == 0.0
    assert reference_recall("the of and", "anything") == 0.0  # no content words to find


def two_part_searcher():
    chunks = [
        Chunk("a:1", "s", "v", "1", "Handover", "Handover", 1, 2, "intro words first part"),
        Chunk("a:2", "s", "v", "1", "Handover", "Handover", 2, 2, "handover handover handover"),
        Chunk("b", "s", "v", "2", "Other", "Other", 1, 1, "handover once"),
    ]
    model = FakeModel()
    return Searcher(chunks, embed_passages(model, [search_text(c) for c in chunks]), model)


def test_cited_source_text_is_the_text_the_answering_model_was_given():
    record = AnswerRecord("q", "keyword", "handover", ("1",), "t", ("1", "2"), ("1",), (), False,
                          False, True)
    searcher = two_part_searcher()
    best_part = cited_source_text(searcher, record, k=2)
    assert best_part in (
        "[§1] Handover\nhandover handover handover",
        "[§1] Handover\nintro words first part",
    )  # one part only: whichever ranks best
    whole = cited_source_text(searcher, record, k=2, whole_sections=True)
    assert whole == "[§1] Handover\nintro words first part\nhandover handover handover"


def test_cited_source_text_skips_sections_the_model_was_not_given():
    record = AnswerRecord("q", "keyword", "handover", ("1",), "t", ("1",), ("1", "99"), (), False,
                          False, True)
    assert cited_source_text(two_part_searcher(), record, k=2).count("[§") == 1


def test_reference_recall_ignores_citation_tags_and_plurals():
    assert reference_recall("paging messages", "Paging message [§2]") == 1.0


def test_novel_word_share_is_the_share_of_answer_words_missing_from_the_sources():
    sources = "The network pages the UE with paging messages"
    assert novel_word_share(sources, "The network pages the UE [§2].") == 0.0
    assert novel_word_share(sources, "The network pages tags cheaply") == pytest.approx(2 / 4)
    assert novel_word_share("", "Anything") is None  # nothing to compare with
    assert novel_word_share(sources, "the of and") is None  # the answer has no content words


def test_auc_measures_how_well_a_score_separates_two_groups():
    assert auc([0.9, 0.8], [0.1, 0.2]) == 1.0  # perfect
    assert auc([0.1, 0.2], [0.9, 0.8]) == 0.0  # perfectly backwards
    assert auc([0.5], [0.5]) == 0.5  # a tie is a coin flip
    assert auc([0.9, 0.1], [0.5]) == 0.5
    with pytest.raises(ValueError, match="at least one positive and one negative"):
        auc([], [0.5])


def test_overlap_scores_skip_refusals_and_use_the_cited_text(searcher):
    records = [make_record("q1"), make_record("q2", refused=True, cited=())]
    scores = overlap_scores(records, QUESTIONS, searcher, k=2)
    assert [s.id for s in scores] == ["q1"]
    # the answer has 2 of the reference's 4 content words (network, page, paging, message)
    assert scores[0].recall == 0.5 and scores[0].novel == 0.0  # and copied from the section


def test_overlap_report_gives_averages_and_aucs_against_the_labels():
    scores = [
        OverlapScores("g1", "keyword", 1.0, 0.0),
        OverlapScores("g2", "keyword", 0.9, 0.0),
        OverlapScores("b1", "paraphrase", 0.2, 0.6),
        OverlapScores("n1", "paraphrase", 0.8, None),
    ]
    labels = {
        "g1": Label("g1", "C", "S", "x"), "g2": Label("g2", "C", "S", "x"),
        "b1": Label("b1", "W", "U", "x"), "n1": Label("n1", "C", "N", "x"),
    }  # fmt: skip
    report = format_overlap_report(scores, labels)
    assert "all           4 answers" in report
    assert "keyword       2 answers | reference found in answer 0.95" in report
    assert "AUC for spotting partial/wrong answers: 1.00 (1 bad vs 3 good" in report
    assert "AUC for spotting unsupported answers:   1.00 (1 unsupported vs 2 supported)" in report


def test_overlap_report_without_labels_only_gives_averages():
    report = format_overlap_report([OverlapScores("a", "keyword", 0.5, 0.1)], {})
    assert "AUC" not in report and "keyword" in report
