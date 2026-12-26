import json
import urllib.error
import urllib.request

import numpy as np
import pytest

from helpers import CHUNKS, FakeModel, FakeOllama
from specrag.answer import (
    CONTEXT_TOKENS,
    DEFAULT_MODEL,
    NOT_FOUND,
    SYSTEM_PROMPT,
    Answer,
    LLMError,
    answer_question,
    build_messages,
    chat,
    check_citations,
    cited_sections,
    format_answer,
    format_sources,
    is_refusal,
    parse_citations,
)
from specrag.chunk import Chunk, search_text
from specrag.embed import embed_passages
from specrag.search import Hit, Searcher


def hit(section: str, title: str, text: str, part: int = 1, n_parts: int = 1) -> Hit:
    chunk = Chunk(f"id{section}", "38.300", "j50", section, title, title, part, n_parts, text)
    return Hit(chunk, 1.0)


HITS = [hit("9.2.5", "Paging", "The UE monitors paging."), hit("6.5", "SDAP Sublayer", "Maps flows.")]


def test_sources_are_labelled_with_the_section_to_cite():
    text = format_sources(HITS)
    assert text.startswith("[§9.2.5] Paging\nThe UE monitors paging.")
    assert "\n\n[§6.5] SDAP Sublayer\nMaps flows." in text


def test_a_part_of_a_long_section_says_which_part_it_is():
    assert "[§9.2.5] Paging (part 2/8)\n" in format_sources([hit("9.2.5", "Paging", "x", 2, 8)])


def test_messages_have_a_system_rule_set_and_one_user_message_with_sources_then_question():
    messages = build_messages("  How does paging work? ", HITS)
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == SYSTEM_PROMPT
    user = messages[1]["content"]
    assert user.index("[§9.2.5]") < user.index("[§6.5]") < user.index("Question:")
    assert user.endswith("Question: How does paging work?")  # whitespace trimmed


def test_the_rules_name_the_citation_format_and_the_exact_refusal_phrase():
    assert "[§9.2.5]" in SYSTEM_PROMPT
    assert f"exactly: {NOT_FOUND}" in SYSTEM_PROMPT


@pytest.mark.parametrize("question", ["", "   \n"])
def test_an_empty_question_is_an_error(question):
    with pytest.raises(ValueError, match="empty"):
        build_messages(question, HITS)


def test_no_sources_is_an_error_instead_of_a_prompt_that_invites_guessing():
    with pytest.raises(ValueError, match="no sources"):
        build_messages("Q?", [])


# ---------- citations ----------


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("It is stored for 48 hours [§15.5.2.8].", ("15.5.2.8",)),
        ("A [§9.2.5] and B [§6.5] and again A [§9.2.5].", ("9.2.5", "6.5")),  # order, no repeats
        ("Both apply [§9.2.5, §6.5].", ("9.2.5", "6.5")),
        ("Both apply [§9.2.5; 6.5].", ("9.2.5", "6.5")),
        ("Both apply [§9.2.5 and §6.5].", ("9.2.5", "6.5")),
        ("Spaced [§ 9.2.5 ].", ("9.2.5",)),
        ("Suffix and annex [§16.3.3a] [§A.1] [§A].", ("16.3.3a", "A.1", "A")),
        ("Adjacent [§9.2.5][§6.5].", ("9.2.5", "6.5")),
    ],
)
def test_cited_sections_finds_every_form_of_citation(answer, expected):
    assert cited_sections(answer) == expected


@pytest.mark.parametrize(
    "answer",
    [
        "See TS 38.331 [12].",  # a spec reference, not a section citation
        "Plain bracket [9.2.5] without the section sign.",
        "A bracket with words [§see above].",
        "A section sign alone § 9.2.5 outside brackets.",
        "Empty [§].",
        "",
    ],
)
def test_things_that_are_not_citations_are_ignored(answer):
    assert cited_sections(answer) == ()


@pytest.mark.parametrize(
    ("answer", "cited"),
    [
        ("Both [§9.2.5 or §6.5].", ("9.2.5", "6.5")),
        ("Both [§9.2.5/§6.5].", ("9.2.5", "6.5")),
        ("A trailing full stop [§9.2.5.].", ("9.2.5",)),
    ],
)
def test_other_ways_of_listing_sections_are_read_too(answer, cited):
    assert parse_citations(answer) == (cited, ())


def test_a_citation_item_that_is_not_a_section_is_reported_not_dropped():
    cited, unparsed = parse_citations("Yes [§9.2.5; see also 6.5] and [§9.2.5 (fig 3)].")
    assert cited == ("9.2.5",)
    assert unparsed == ("see also 6.5", "9.2.5 (fig 3)")
    report = check_citations("Yes [§9.2.5; 99.9 or x].", HITS)
    assert report.unparsed == ("x",) and report.unknown == ("99.9",)
    assert "has citations that could not be read: x" in report.problems


def test_unicode_digits_are_not_section_numbers():
    assert cited_sections("Odd [§٣.٢].") == ()  # Arabic-Indic digits
    assert parse_citations("Odd [§٣.٢].")[1] == ("٣.٢",)


def test_a_refusal_that_still_makes_cited_claims_is_contradictory():
    report = check_citations(f"{NOT_FOUND}\n\nPaging is a mechanism [§9.2.5].", HITS)
    assert report.refused and report.cited == ("9.2.5",) and report.contradictory
    assert "gives an answer but also says the answer is not in the sources" in report.problems
    assert check_citations(NOT_FOUND, HITS).problems == []  # a plain refusal is still fine


def test_a_correct_cited_answer_has_no_problems():
    report = check_citations("Stored 48 hours [§9.2.5].", HITS)
    assert report.cited == ("9.2.5",) and report.unknown == () and not report.refused
    assert report.ok and report.problems == []


def test_a_citation_of_a_section_that_was_not_given_is_reported_as_fabricated():
    report = check_citations("Yes [§9.2.5] and also [§99.9].", HITS)
    assert report.unknown == ("99.9",)
    assert not report.ok
    assert report.problems == ["cites sections it was not given: 99.9"]


def test_an_answer_with_claims_but_no_citation_is_a_problem():
    report = check_citations("The UE stores it for 48 hours.", HITS)
    assert report.problems == ["makes claims but cites no section"]


@pytest.mark.parametrize(
    "answer",
    [NOT_FOUND, NOT_FOUND + ".", NOT_FOUND.lower(), f'  "{NOT_FOUND}"  ', f"**{NOT_FOUND}**"],
)
def test_a_refusal_is_recognised_and_is_not_a_problem(answer):
    report = check_citations(answer, HITS)
    assert report.refused and report.ok


def test_a_refusal_wording_of_the_models_own_is_not_accepted_as_a_refusal():
    assert not is_refusal("The sources do not say.")
    assert check_citations("The sources do not say.", HITS).problems == [
        "makes claims but cites no section"
    ]


def test_a_refusal_that_also_cites_an_unknown_section_still_reports_it():
    report = check_citations(f"{NOT_FOUND} [§99.9]", HITS)
    assert report.refused and report.unknown == ("99.9",) and not report.ok


# ---------- the Ollama client, tested against a fake server ----------


@pytest.fixture
def ollama():
    fake = FakeOllama()
    yield fake
    fake.stop()


MESSAGES = [{"role": "system", "content": "rules"}, {"role": "user", "content": "Q"}]


def test_chat_returns_the_trimmed_reply(ollama):
    assert chat(MESSAGES, base_url=ollama.url) == "An answer [§9.2.5]."


def test_chat_sends_the_model_messages_and_repeatable_settings(ollama):
    chat(MESSAGES, model="some:model", base_url=ollama.url + "/")  # a trailing slash is fine
    path, payload = ollama.requests[0]
    assert path == "/api/chat"
    assert payload["model"] == "some:model" and payload["messages"] == MESSAGES
    assert payload["stream"] is False
    assert payload["options"] == {"temperature": 0, "num_ctx": CONTEXT_TOKENS}


def test_chat_does_not_double_the_slash_when_the_address_ends_with_one(monkeypatch):
    # Not checked against the fake server: Python's http.server rewrites a leading "//" to "/",
    # which would hide the mistake. So look at the address the client builds.
    seen = []

    def refuse(request, timeout):
        seen.append(request.full_url)
        raise urllib.error.URLError("stop here")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    with pytest.raises(LLMError):
        chat(MESSAGES, base_url="http://example.test:11434/")
    assert seen == ["http://example.test:11434/api/chat"]


def test_chat_uses_the_default_model_unless_told_otherwise(ollama):
    chat(MESSAGES, base_url=ollama.url)
    assert ollama.requests[0][1]["model"] == DEFAULT_MODEL


def test_a_missing_model_says_how_to_download_it(ollama):
    ollama.status, ollama.body = 404, json.dumps({"error": "model 'x' not found"})
    with pytest.raises(LLMError, match="ollama pull llama3.1:8b"):
        chat(MESSAGES, base_url=ollama.url)


def test_a_server_error_shows_the_status_and_ollamas_own_explanation(ollama):
    ollama.status, ollama.body = 500, json.dumps({"error": "out of memory"})
    with pytest.raises(LLMError, match="HTTP 500: out of memory"):
        chat(MESSAGES, base_url=ollama.url)


def test_a_server_error_with_a_plain_text_body_still_shows_it(ollama):
    ollama.status, ollama.body = 502, "bad gateway"
    with pytest.raises(LLMError, match="HTTP 502: bad gateway"):
        chat(MESSAGES, base_url=ollama.url)


@pytest.mark.parametrize(
    "body",
    [
        json.dumps({"message": {"role": "assistant", "content": "   "}}),
        json.dumps({"message": {"role": "assistant"}}),
        json.dumps({"message": "not a dict"}),
        json.dumps({"message": {"content": 5}}),
        json.dumps({}),
        json.dumps([1, 2]),
    ],
)
def test_a_reply_without_usable_text_is_an_error(ollama, body):
    ollama.body = body
    with pytest.raises(LLMError, match="empty answer"):
        chat(MESSAGES, base_url=ollama.url)


def test_a_reply_that_is_not_json_is_an_error(ollama):
    ollama.body = "<html>oops</html>"
    with pytest.raises(LLMError, match="not valid JSON"):
        chat(MESSAGES, base_url=ollama.url)


def test_ollama_not_running_says_how_to_install_or_start_it():
    fake = FakeOllama()
    url = fake.url
    fake.stop()  # nothing listens on this port any more
    with pytest.raises(LLMError, match=r"Could not reach Ollama.*ollama\.com/download"):
        chat(MESSAGES, base_url=url)


def test_a_slow_model_times_out_with_a_clear_error(ollama):
    ollama.delay = 1.0
    with pytest.raises(LLMError, match="failed or timed out"):
        chat(MESSAGES, base_url=ollama.url, timeout=0.2)


@pytest.mark.parametrize("url", ["file:///etc/passwd", "localhost:11434", "ftp://x"])
def test_only_http_addresses_are_accepted(url):
    with pytest.raises(ValueError, match="must start with http"):
        chat(MESSAGES, base_url=url)


def test_llm_errors_can_be_caught_like_other_user_errors():
    assert issubclass(LLMError, ValueError)  # the CLI reports ValueError cleanly


# ---------- the whole chain ----------


@pytest.fixture
def searcher():
    model = FakeModel()
    vectors = embed_passages(model, [search_text(c) for c in CHUNKS])
    return Searcher(CHUNKS, vectors, model)


def reply(ollama, text):
    ollama.body = json.dumps({"message": {"role": "assistant", "content": text}})


def test_answer_question_searches_asks_and_checks_the_citations(searcher, ollama):
    reply(ollama, "The network pages the UE [§2].")
    answer = answer_question(searcher, "paging", k=2, base_url=ollama.url)
    assert isinstance(answer, Answer)
    assert answer.text == "The network pages the UE [§2]."
    assert answer.hits[0].chunk.section == "2"
    assert answer.report.cited == ("2",) and answer.report.ok
    assert answer.model == DEFAULT_MODEL


def test_answer_question_passes_whole_sections_on_to_the_search(ollama):
    chunks = [
        Chunk("a:1", "s", "v", "1", "Paging", "Paging", 1, 2, "paging paging paging"),
        Chunk("a:2", "s", "v", "1", "Paging", "Paging", 2, 2, "second half"),
    ]
    searcher = Searcher(chunks, np.zeros((2, 2), dtype=np.float32))
    reply(ollama, "x [§1]")
    answer_question(searcher, "paging", k=1, base_url=ollama.url, method="bm25")
    answer_question(
        searcher, "paging", k=1, base_url=ollama.url, method="bm25", whole_sections=True
    )
    plain, whole = (p["messages"][1]["content"] for _, p in ollama.requests)
    assert "second half" not in plain
    assert "paging paging paging\nsecond half" in whole


def test_the_model_is_given_the_retrieved_sections_and_the_question(searcher, ollama):
    reply(ollama, "x [§2]")
    answer_question(searcher, "paging", k=2, model="m:1", base_url=ollama.url)
    _, payload = ollama.requests[0]
    assert payload["model"] == "m:1"
    user = payload["messages"][1]["content"]
    assert "[§2] Paging" in user and user.endswith("Question: paging")


def test_k_limits_how_many_sections_the_model_sees(searcher, ollama):
    reply(ollama, "x [§2]")
    assert len(answer_question(searcher, "handover paging random", k=1, base_url=ollama.url).hits) == 1


def test_a_fabricated_citation_shows_up_in_the_report(searcher, ollama):
    reply(ollama, "It is so [§99.9].")
    answer = answer_question(searcher, "paging", k=2, base_url=ollama.url)
    assert answer.report.unknown == ("99.9",) and not answer.report.ok


def test_a_refusal_comes_through_as_a_refusal(searcher, ollama):
    reply(ollama, NOT_FOUND)
    assert answer_question(searcher, "paging", base_url=ollama.url).report.refused


def test_a_question_without_words_never_reaches_the_model(searcher, ollama):
    with pytest.raises(ValueError, match="no searchable words"):
        answer_question(searcher, "???", base_url=ollama.url)
    assert ollama.requests == []


def test_model_trouble_propagates_as_an_llm_error(searcher):
    with pytest.raises(LLMError, match="Could not reach Ollama"):
        answer_question(searcher, "paging", base_url="http://127.0.0.1:9")  # nothing listens


def test_format_answer_marks_the_cited_sections(searcher, ollama):
    reply(ollama, "The network pages the UE [§2].")
    text = format_answer(answer_question(searcher, "paging handover", k=2, base_url=ollama.url))
    first, _, rest = text.partition("\n\n")
    assert first == "The network pages the UE [§2]."
    assert "Sections retrieved (* = cited in the answer):" in rest
    assert "  * §2 Paging" in rest
    assert "    §1 Mobility" in rest  # retrieved but not cited: no star


def test_an_answer_that_also_contains_the_refusal_phrase_is_flagged_as_contradictory():
    report = check_citations(f"It works like this [§9.2.5]. {NOT_FOUND}", HITS)
    assert report.contradictory and not report.refused
    assert report.problems == ["gives an answer but also says the answer is not in the sources"]


def test_a_plain_refusal_and_a_plain_answer_are_not_contradictory():
    assert not check_citations(NOT_FOUND, HITS).contradictory
    assert not check_citations("Fine [§9.2.5].", HITS).contradictory
