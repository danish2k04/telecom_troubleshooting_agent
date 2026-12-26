import io
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

import specrag.cli
import specrag.search
from helpers import (
    CHUNKS,
    REAL_DOCX,
    FakeModel,
    FakeOllama,
    build_fixture,
    needs_real_spec,
    write_data,
)
from specrag import cli
from specrag.chunk import Chunk, chunks_path, read_jsonl, search_text, write_jsonl
from specrag.cli import main
from specrag.download import DownloadError
from specrag.embed import MODEL_NAME, embed_passages, load_vectors, save_vectors
from specrag.evaluation import load_answers
from specrag.judge import answer_sha
from specrag.search import Searcher, fingerprint, index_file


@pytest.fixture
def fake_download(tmp_path, monkeypatch):
    """Make the CLI use the synthetic fixture instead of downloading anything."""
    docx_path = build_fixture(tmp_path / "fixture.docx")
    monkeypatch.setattr(cli, "download_spec", lambda spec, version, data_dir: docx_path)


def test_chunks_path_removes_the_dot_from_the_spec_number(tmp_path):
    assert cli.chunks_path(tmp_path, "38.300", "j50") == tmp_path / "chunks" / "38300-j50.jsonl"


def test_ingest_writes_chunks_and_prints_a_summary(tmp_path, fake_download, capsys):
    code = cli.main(["ingest", "99.999", "--version", "a00", "--data-dir", str(tmp_path)])
    assert code == 0
    chunks = list(read_jsonl(tmp_path / "chunks" / "99999-a00.jsonl"))
    assert chunks[0].section == "1"
    assert {c.spec for c in chunks} == {"99.999"}
    assert {c.version for c in chunks} == {"a00"}
    out = capsys.readouterr().out
    assert f"Wrote {len(chunks)} chunks" in out
    assert "sections split in parts: 1" in out  # the fixture's long section 6


def test_max_words_option_changes_the_splitting(tmp_path, fake_download):
    cli.main(["ingest", "99.999", "--version", "a00", "--data-dir", str(tmp_path)])
    default_count = len(list(read_jsonl(tmp_path / "chunks" / "99999-a00.jsonl")))
    cli.main(
        ["ingest", "99.999", "--version", "a00", "--data-dir", str(tmp_path), "--max-words", "70"]
    )
    assert len(list(read_jsonl(tmp_path / "chunks" / "99999-a00.jsonl"))) > default_count


def test_download_error_is_reported_without_traceback(tmp_path, monkeypatch, capsys):
    def fail(spec, version, data_dir):
        raise DownloadError("Server answered HTTP 403")

    monkeypatch.setattr(cli, "download_spec", fail)
    code = cli.main(["ingest", "38.300", "--version", "zz9", "--data-dir", str(tmp_path)])
    assert code == 1
    assert "error: Server answered HTTP 403" in capsys.readouterr().err
    assert not (tmp_path / "chunks").exists()  # nothing half-written


def test_bad_spec_number_is_reported_without_traceback(tmp_path, capsys):
    assert cli.main(["ingest", "38300", "--version", "j50", "--data-dir", str(tmp_path)]) == 1
    assert "Spec number must look like" in capsys.readouterr().err


def test_missing_command_or_version_is_a_usage_error():
    for argv in ([], ["ingest", "38.300"]):
        with pytest.raises(SystemExit) as info:
            cli.main(argv)
        assert info.value.code == 2


@needs_real_spec
def test_ingest_real_spec_end_to_end_from_the_cached_download(tmp_path, capsys):
    (tmp_path / "raw").mkdir()
    shutil.copy(REAL_DOCX.with_suffix(".zip"), tmp_path / "raw")  # no network needed
    assert cli.main(["ingest", "38.300", "--version", "j50", "--data-dir", str(tmp_path)]) == 0
    chunks = list(read_jsonl(tmp_path / "chunks" / "38300-j50.jsonl"))
    assert len(chunks) == 717
    assert len({c.id for c in chunks}) == 717
    assert "Wrote 717 chunks" in capsys.readouterr().out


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


def test_cli_index_with_another_embedding_model_records_it(tmp_path, monkeypatch, capsys):
    write_jsonl(CHUNKS, chunks_path(tmp_path, "38.300", "j50"))
    loaded = []
    monkeypatch.setattr(
        specrag.cli, "load_model", lambda name: loaded.append(name) or FakeModel()
    )
    base = ["--version", "j50", "--data-dir", str(tmp_path)]
    name = "sentence-transformers/all-MiniLM-L6-v2"
    assert main(["index", "38.300", *base, "--embedding-model", name]) == 0
    assert f"with {name}" in capsys.readouterr().out
    assert loaded == [name]
    assert load_vectors(index_file(tmp_path, "38.300", "j50")).model_name == name


def test_cli_index_rejects_an_unknown_embedding_model(tmp_path):
    with pytest.raises(SystemExit) as info:
        main(["index", "38.300", "--version", "j50", "--embedding-model", "nope/model"])
    assert info.value.code == 2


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


# ---------- command line ----------


def make_cli_data(tmp_path):
    chunks = [
        Chunk("c1", "38.300", "j50", "1", "Single", "Single", 1, 1, "handover text"),
        Chunk("c2:2", "38.300", "j50", "2", "Split", "Split", 2, 3, "handover again"),
        Chunk("c3", "38.300", "j50", "3", "Third", "Third", 1, 1, "handover more"),
    ]
    write_jsonl(chunks, chunks_path(tmp_path, "38.300", "j50"))
    save_vectors(
        index_file(tmp_path, "38.300", "j50"),
        [c.id for c in chunks],
        np.zeros((3, 2), dtype=np.float32),
        MODEL_NAME,
        fingerprint(chunks),
    )


def search_argv(tmp_path, *extra):
    return ["search", "38.300", "handover", "--version", "j50", "--data-dir", str(tmp_path), *extra]


def test_snippet_boundaries_and_flattening():
    assert cli.snippet("a" * 200) == "a" * 200
    assert cli.snippet("a" * 201) == "a" * 199 + "…"
    assert cli.snippet("a\n\n  b\tc") == "a b c"
    assert len(cli.snippet("word " * 300)) == 200
    assert cli.snippet("abcdef", limit=4) == "abc…"


def test_parser_defaults():
    args = cli.build_parser().parse_args(["search", "38.300", "q", "--version", "j50"])
    assert (args.k, args.method) == (5, "hybrid")


def test_cli_search_output_format_k_and_part_label(tmp_path, capsys):
    make_cli_data(tmp_path)
    assert cli.main(search_argv(tmp_path, "--method", "bm25", "-k", "2")) == 0
    heads = [x for x in capsys.readouterr().out.splitlines() if re.match(r"\d+\. ", x)]
    assert len(heads) == 2  # -k is honoured
    assert all(re.fullmatch(r"\d\. \[\d\] \w+( \(part 2/3\))?  score \d\.\d{3}", h) for h in heads)
    assert not any("(part" in h for h in heads if "[2]" not in h)  # only split sections get it
    assert cli.main(search_argv(tmp_path, "--method", "bm25", "-k", "3")) == 0
    assert "[2] Split (part 2/3)" in capsys.readouterr().out


def test_cli_search_works_when_stdout_cannot_be_reconfigured(tmp_path, monkeypatch):
    make_cli_data(tmp_path)
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    assert cli.main(search_argv(tmp_path, "--method", "bm25")) == 0


def test_cli_search_question_without_words_is_a_clean_error(tmp_path, capsys):
    make_cli_data(tmp_path)
    argv = ["search", "38.300", "???", "--version", "j50", "--data-dir", str(tmp_path)]
    assert cli.main([*argv, "--method", "bm25"]) == 1
    assert "no searchable words" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["search", "index"])
@pytest.mark.parametrize(
    ("spec", "version"),
    [("../../x", "j50"), ("abc", "j50"), ("38300", "j50"), ("38.300", "../x"), ("38.300", "J50")],
)
def test_cli_rejects_malformed_spec_and_version_before_touching_files(
    tmp_path, capsys, command, spec, version
):
    argv = [command, spec, "--version", version, "--data-dir", str(tmp_path)]
    if command == "search":
        argv.insert(2, "question")
    assert cli.main(argv) == 1
    err = capsys.readouterr().err
    assert "must look like" in err or "lowercase" in err
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("value", ["0", "-5", "49", "ten"])
def test_cli_rejects_silly_max_words(value):
    argv = ["ingest", "38.300", "--version", "j50", "--max-words", value]
    with pytest.raises(SystemExit) as exit_info:
        cli.build_parser().parse_args(argv)
    assert exit_info.value.code == 2


def test_cli_accepts_max_words_at_the_minimum():
    argv = ["ingest", "38.300", "--version", "j50", "--max-words", str(cli.MIN_MAX_WORDS)]
    assert cli.build_parser().parse_args(argv).max_words == cli.MIN_MAX_WORDS


def test_cli_index_warns_about_chunks_the_model_would_cut(tmp_path, monkeypatch, capsys):
    class Short(FakeModel):
        max_seq_length = 3
        tokenizer = staticmethod(lambda text: {"input_ids": text.split()})

    write_jsonl(CHUNKS, chunks_path(tmp_path, "38.300", "j50"))
    monkeypatch.setattr(cli, "load_model", Short)
    argv = ["index", "38.300", "--version", "j50", "--data-dir", str(tmp_path)]
    assert cli.main(argv) == 0
    err = capsys.readouterr().err
    assert "warning: 3 chunks" in err and CHUNKS[0].id in err


def test_cli_search_reports_a_damaged_index_cleanly(tmp_path, capsys):
    make_cli_data(tmp_path)
    index_file(tmp_path, "38.300", "j50").write_bytes(b"garbage")
    assert cli.main(search_argv(tmp_path)) == 1
    assert "damaged" in capsys.readouterr().err


def test_a_stale_index_with_changed_text_is_refused_through_the_cli(tmp_path, capsys):
    write_data(tmp_path)
    changed = [Chunk(*[*list(c.__dict__.values())[:-1], "other text"]) for c in CHUNKS]
    write_jsonl(changed, chunks_path(tmp_path, "38.300", "j50"))  # same ids, new text
    assert cli.main(search_argv(tmp_path, "--method", "bm25")) == 1
    assert "different chunks" in capsys.readouterr().err


# ---------- eval ----------


def write_eval_files(tmp_path, evidence_of_q3="random access preamble."):
    write_data(tmp_path)
    rows = [
        ("q1", "handover", "1", "A handover moves the UE to another cell.", "keyword"),
        ("q2", "paging", "2", "The network pages the UE with paging messages.", "keyword"),
        ("q3", "random access", "3", evidence_of_q3, "paraphrase"),
    ]
    path = tmp_path / "testset.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for id_, question, gold, evidence, style in rows:
            row = {"id": id_, "question": question, "gold_sections": [gold],
                   "evidence": evidence, "style": style}
            f.write(json.dumps(row) + "\n")
    return path


def eval_argv(tmp_path, testset):
    return ["eval", "38.300", "--version", "j50", "--data-dir", str(tmp_path), "--testset", str(testset)]


def test_cli_eval_prints_the_settings_and_a_table_for_every_method(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(specrag.search, "load_model", FakeModel)
    assert main(eval_argv(tmp_path, write_eval_files(tmp_path))) == 0
    out = capsys.readouterr().out
    assert "3 questions" in out and "RRF_K 60" in out and "candidates 100" in out
    assert "== all (3 questions) ==" in out and "== paraphrase (1 questions) ==" in out
    for method in ("bm25", "vector", "hybrid"):
        assert f"\n{method}" in out
    assert "not in the top 10 sections" in out


def test_cli_eval_names_the_embedding_model_the_index_was_built_with(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(specrag.search, "load_model", lambda name: FakeModel())
    path = write_eval_files(tmp_path)
    write_data(tmp_path, model_name="BAAI/bge-base-en-v1.5")
    assert main(eval_argv(tmp_path, path)) == 0
    assert "model BAAI/bge-base-en-v1.5" in capsys.readouterr().out


def test_cli_latency_times_searches_and_answers(tmp_path, monkeypatch, capsys, ollama):
    monkeypatch.setattr(specrag.search, "load_model", FakeModel)
    say(ollama, "The network pages the UE [§2].")
    argv = [*eval_argv(tmp_path, write_eval_files(tmp_path))]
    argv[0] = "latency"
    code = main([*argv, "--searches", "3", "--answers", "2", "--ollama-url", ollama.url])
    assert code == 0
    out = capsys.readouterr().out
    assert "embedding model" in out and "first search" in out
    for row in ("search (bm25)", "search (vector)", "search (hybrid)", "answer (llama3.1:8b)"):
        assert row in out
    assert len(ollama.requests) == 3  # one warm-up plus the two timed answers


def test_cli_latency_can_skip_the_answers(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(specrag.search, "load_model", FakeModel)
    argv = [*eval_argv(tmp_path, write_eval_files(tmp_path))]
    argv[0] = "latency"
    assert main([*argv, "--searches", "2", "--answers", "0"]) == 0
    out = capsys.readouterr().out
    assert "search (hybrid)" in out and "answer" not in out


def test_cli_latency_rejects_zero_searches(tmp_path, capsys):
    argv = [*eval_argv(tmp_path, write_eval_files(tmp_path))]
    argv[0] = "latency"
    assert main([*argv, "--searches", "0"]) == 1
    assert "--searches" in capsys.readouterr().err


def write_rows(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for id_, question, gold, evidence, style in rows:
            row = {"id": id_, "question": question, "gold_sections": [gold],
                   "evidence": evidence, "style": style}
            f.write(json.dumps(row) + "\n")
    return path


def write_two_part_data(tmp_path):
    """Section 1 has two parts; the whole section is only given with --whole-sections."""
    chunks = [
        Chunk("a:1", "38.300", "j50", "1", "Handover", "Handover", 1, 2, "intro words first part"),
        Chunk("a:2", "38.300", "j50", "1", "Handover", "Handover", 2, 2, "handover handover handover"),
        Chunk("b", "38.300", "j50", "2", "Other", "Other", 1, 1, "handover once"),
    ]
    write_jsonl(chunks, chunks_path(tmp_path, "38.300", "j50"))
    vectors = embed_passages(FakeModel(), [search_text(c) for c in chunks])
    save_vectors(
        index_file(tmp_path, "38.300", "j50"), [c.id for c in chunks], vectors, MODEL_NAME,
        fingerprint(chunks),
    )


def test_cli_ask_whole_sections_sends_every_part_of_a_section(tmp_path, monkeypatch, ollama):
    monkeypatch.setattr(specrag.search, "load_model", FakeModel)
    write_two_part_data(tmp_path)
    say(ollama, "Fine [§1].")
    argv = ask_argv(tmp_path, ollama.url, "handover")
    assert main(argv) == 0
    prompt = ollama.requests[-1][1]["messages"][1]["content"]
    assert ("intro words first part" in prompt) != ("handover handover handover" in prompt)  # one part
    assert main([*argv, "--whole-sections"]) == 0
    prompt = ollama.requests[-1][1]["messages"][1]["content"]
    assert "intro words first part" in prompt and "handover handover handover" in prompt


def test_cli_eval_answers_whole_sections_saves_to_its_own_file(tmp_path, monkeypatch, ollama):
    monkeypatch.setattr(specrag.search, "load_model", FakeModel)
    write_two_part_data(tmp_path)
    say(ollama, "Fine [§1].")
    testset = write_rows(
        tmp_path / "t.jsonl", [("q1", "handover", "1", "handover handover handover", "keyword")]
    )
    argv = ["eval-answers", "38.300", "--version", "j50", "--data-dir", str(tmp_path),
            "--testset", str(testset), "--ollama-url", ollama.url]
    assert main(argv) == 0 and main([*argv, "--whole-sections"]) == 0
    answers = tmp_path / "answers"
    assert (answers / "38300-j50-llama3.1-8b-k5.jsonl").exists()
    assert (answers / "38300-j50-llama3.1-8b-k5-whole.jsonl").exists()
    plain, whole = (ollama.requests[0][1], ollama.requests[1][1])
    parts = ("intro words first part", "handover handover handover")
    assert sum(p in plain["messages"][1]["content"] for p in parts) == 1  # one part of section 1
    assert all(p in whole["messages"][1]["content"] for p in parts)  # both parts


def test_cli_latency_times_the_questions_and_calls_it_should(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(specrag.search, "load_model", FakeModel)
    write_data(tmp_path)
    questions = ["handover one", "paging two", "random access three", "handover four",
                 "paging five", "random access six"]
    evidence = ["A handover moves the UE to another cell.",
                "The network pages the UE with paging messages.", "random access preamble."]
    path = write_rows(
        tmp_path / "six.jsonl",
        [(f"q{i + 1}", q, str(i % 3 + 1), evidence[i % 3], "keyword") for i, q in enumerate(questions)],
    )
    searched, asked = [], []
    original = Searcher.search

    def recording_search(self, question, k=5, method="hybrid", by_section=False):
        searched.append((question, by_section))
        return original(self, question, k=k, method=method, by_section=by_section)

    monkeypatch.setattr(Searcher, "search", recording_search)
    monkeypatch.setattr(cli, "answer_question", lambda searcher, q, **kw: asked.append(q))
    argv = ["latency", "38.300", "--version", "j50", "--data-dir", str(tmp_path), "--testset",
            str(path), "--searches", "3", "--answers", "2"]
    assert main(argv) == 0
    # spread out over the whole test set (questions 1, 3 and 5), not just the first three
    timed = ["handover one", "random access three", "paging five"]
    assert searched[0] == (questions[0], True)  # the warm-up is the first of them
    assert [q for q, _ in searched[1:4]] == timed  # bm25 round
    assert len(searched) == 1 + 3 * 3 and all(by_section for _, by_section in searched)
    assert asked == [questions[0], questions[0], questions[3]]  # warm-up, then questions 1 and 4
    assert "answer (llama3.1:8b)" in capsys.readouterr().out


def test_commands_use_the_data_folder_of_the_current_directory_by_default(
    tmp_path, monkeypatch, capsys
):
    write_data(tmp_path / "data")
    monkeypatch.chdir(tmp_path)
    assert main(["search", "38.300", "paging", "--version", "j50", "--method", "bm25"]) == 0
    assert "Paging" in capsys.readouterr().out


def test_cli_eval_shows_at_most_five_problems_but_counts_them_all(tmp_path, capsys):
    write_data(tmp_path)
    testset = write_rows(
        tmp_path / "bad.jsonl",
        [(f"b{i}", "handover", "1", "a sentence found nowhere", "keyword") for i in range(7)],
    )
    assert main(eval_argv(tmp_path, testset)) == 1
    err = capsys.readouterr().err
    assert "does not match these chunks (7)" in err
    assert err.count("the evidence quote is not in") == 5


def test_cli_eval_without_a_test_set_file_is_a_clean_error(tmp_path, capsys):
    write_data(tmp_path)
    assert main(eval_argv(tmp_path, tmp_path / "missing.jsonl")) == 1
    assert "No test set" in capsys.readouterr().err


def test_cli_eval_refuses_a_test_set_that_does_not_match_the_chunks(tmp_path, capsys):
    path = write_eval_files(tmp_path, evidence_of_q3="a sentence the spec never says")
    assert main(eval_argv(tmp_path, path)) == 1
    err = capsys.readouterr().err
    assert "does not match these chunks (1)" in err and "q3" in err


def test_cli_eval_before_index_is_a_clean_error(tmp_path, capsys):
    path = write_eval_files(tmp_path)
    (tmp_path / "index" / "38300-j50.npz").unlink()
    assert main(eval_argv(tmp_path, path)) == 1
    assert "specrag index" in capsys.readouterr().err


# ---------- ask ----------


@pytest.fixture
def ollama():
    fake = FakeOllama()
    yield fake
    fake.stop()


def ask_argv(tmp_path, url, question="paging"):
    return ["ask", "38.300", question, "--version", "j50", "--data-dir", str(tmp_path),
            "--ollama-url", url]


def say(ollama, text):
    ollama.body = json.dumps({"message": {"role": "assistant", "content": text}})


def test_cli_ask_prints_the_answer_and_the_retrieved_sections(tmp_path, monkeypatch, capsys, ollama):
    monkeypatch.setattr(specrag.search, "load_model", FakeModel)
    write_data(tmp_path)
    say(ollama, "The network pages the UE [§2].")
    assert main(ask_argv(tmp_path, ollama.url)) == 0
    captured = capsys.readouterr()
    assert captured.out.startswith("The network pages the UE [§2].")
    assert "* §2 Paging" in captured.out
    assert captured.err == ""  # a good answer produces no warnings


def test_cli_ask_warns_on_stderr_about_a_fabricated_citation(tmp_path, monkeypatch, capsys, ollama):
    monkeypatch.setattr(specrag.search, "load_model", FakeModel)
    write_data(tmp_path)
    say(ollama, "It is so [§99.9].")
    assert main(ask_argv(tmp_path, ollama.url)) == 0  # still shown, but flagged
    assert "warning: the answer cites sections it was not given: 99.9" in capsys.readouterr().err


def test_cli_ask_warns_when_the_answer_cites_nothing(tmp_path, monkeypatch, capsys, ollama):
    monkeypatch.setattr(specrag.search, "load_model", FakeModel)
    write_data(tmp_path)
    say(ollama, "Paging exists.")
    assert main(ask_argv(tmp_path, ollama.url)) == 0
    assert "makes claims but cites no section" in capsys.readouterr().err


def test_cli_ask_passes_model_and_k_to_the_model(tmp_path, monkeypatch, capsys, ollama):
    monkeypatch.setattr(specrag.search, "load_model", FakeModel)
    write_data(tmp_path)
    say(ollama, "x [§2]")
    argv = [*ask_argv(tmp_path, ollama.url, "handover paging random"), "--model", "m:2", "-k", "1"]
    assert main(argv) == 0
    _, payload = ollama.requests[0]
    assert payload["model"] == "m:2"
    assert payload["messages"][1]["content"].count("[§") == 1  # one source section only


def test_cli_ask_with_ollama_down_is_a_clean_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(specrag.search, "load_model", FakeModel)
    write_data(tmp_path)
    assert main(ask_argv(tmp_path, "http://127.0.0.1:9")) == 1
    assert "Could not reach Ollama" in capsys.readouterr().err


def test_cli_ask_before_index_is_a_clean_error(tmp_path, capsys, ollama):
    assert main(ask_argv(tmp_path, ollama.url)) == 1
    assert "specrag ingest" in capsys.readouterr().err
    assert ollama.requests == []


# ---------- eval-answers ----------


def test_cli_eval_answers_runs_the_questions_saves_them_and_reports(
    tmp_path, monkeypatch, capsys, ollama
):
    monkeypatch.setattr(specrag.search, "load_model", FakeModel)
    testset = write_eval_files(tmp_path)
    say(ollama, "It is so [§2].")
    argv = [
        "eval-answers", "38.300", "--version", "j50", "--data-dir", str(tmp_path),
        "--testset", str(testset), "--ollama-url", ollama.url, "--model", "m:1", "-k", "2",
    ]
    assert main(argv) == 0
    captured = capsys.readouterr()
    saved = tmp_path / "answers" / "38300-j50-m-1-k2.jsonl"
    assert len(saved.read_text(encoding="utf-8").splitlines()) == 3
    assert f"Answers are saved in {saved}" in captured.out
    assert "Answers by m:1 with k=2 sections given (3 questions)" in captured.out
    assert "answer text given" in captured.out and "gold not retrieved" in captured.out
    assert "1/3 q1:" in captured.err  # progress goes to stderr, the report to stdout
    assert len(ollama.requests) == 3
    assert main(argv) == 0  # a second run asks nothing new
    assert len(ollama.requests) == 3


def test_cli_eval_answers_limit_only_asks_the_first_questions(tmp_path, monkeypatch, capsys, ollama):
    monkeypatch.setattr(specrag.search, "load_model", FakeModel)
    testset = write_eval_files(tmp_path)
    say(ollama, "x [§1]")
    argv = [
        "eval-answers", "38.300", "--version", "j50", "--data-dir", str(tmp_path),
        "--testset", str(testset), "--ollama-url", ollama.url, "--limit", "1",
    ]
    assert main(argv) == 0
    assert len(ollama.requests) == 1
    assert "(1 questions)" in capsys.readouterr().out


def test_cli_eval_answers_with_ollama_down_is_a_clean_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(specrag.search, "load_model", FakeModel)
    testset = write_eval_files(tmp_path)
    argv = [
        "eval-answers", "38.300", "--version", "j50", "--data-dir", str(tmp_path),
        "--testset", str(testset), "--ollama-url", "http://127.0.0.1:9",
    ]
    assert main(argv) == 1
    assert "Could not reach Ollama" in capsys.readouterr().err


# ---------- judge ----------


def answer_and_judge_server(ollama):
    """One fake server for both models: the answerer cites section 2, the judge says yes."""

    def respond(payload):
        if payload["model"] == "judge:1":
            system = payload["messages"][0]["content"]
            return "CORRECT" if "grade answers" in system else "SUPPORTED"
        return "It is so [§2]."

    ollama.responder = respond


def judge_argv(tmp_path, testset, url, *extra):
    return ["judge", "38.300", "--version", "j50", "--data-dir", str(tmp_path),
            "--testset", str(testset), "--ollama-url", url, "--judge-model", "judge:1", *extra]  # fmt: skip


def make_answers(tmp_path, testset, ollama):
    answer_and_judge_server(ollama)
    argv = ["eval-answers", "38.300", "--version", "j50", "--data-dir", str(tmp_path),
            "--testset", str(testset), "--ollama-url", ollama.url]  # fmt: skip
    assert main(argv) == 0


def test_cli_judge_grades_the_saved_answers_and_summarises(tmp_path, monkeypatch, capsys, ollama):
    monkeypatch.setattr(specrag.search, "load_model", FakeModel)
    testset = write_eval_files(tmp_path)
    make_answers(tmp_path, testset, ollama)
    capsys.readouterr()
    no_labels = tmp_path / "no-such-labels.jsonl"
    assert main(judge_argv(tmp_path, testset, ollama.url, "--labels", str(no_labels))) == 0
    out = capsys.readouterr().out
    assert "Answers by llama3.1:8b, graded by judge:1" in out
    assert "== all (3 questions) ==" in out
    assert "compared with the human labels" not in out  # no labels file: no comparison
    judged_file = next((tmp_path / "judgements").glob("*--judged-by-judge-1.jsonl"))
    assert len(judged_file.read_text(encoding="utf-8").splitlines()) == 3


def test_cli_judge_ignores_saved_answers_for_questions_not_in_the_test_set(
    tmp_path, monkeypatch, capsys, ollama
):
    monkeypatch.setattr(specrag.search, "load_model", FakeModel)
    testset = write_eval_files(tmp_path)
    make_answers(tmp_path, testset, ollama)
    answers_file = next((tmp_path / "answers").glob("*.jsonl"))
    stray = json.loads(answers_file.read_text(encoding="utf-8").splitlines()[0])
    stray["id"] = "q99"  # an answer to a question that is no longer in the test set
    with answers_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(stray) + "\n")
    capsys.readouterr()
    no_labels = tmp_path / "no-such-labels.jsonl"
    assert main(judge_argv(tmp_path, testset, ollama.url, "--labels", str(no_labels))) == 0
    judged_file = next((tmp_path / "judgements").glob("*--judged-by-judge-1.jsonl"))
    assert len(judged_file.read_text(encoding="utf-8").splitlines()) == 3  # not 4


def test_cli_judge_compares_with_human_labels_when_they_exist(
    tmp_path, monkeypatch, capsys, ollama
):
    monkeypatch.setattr(specrag.search, "load_model", FakeModel)
    testset = write_eval_files(tmp_path)
    make_answers(tmp_path, testset, ollama)
    capsys.readouterr()
    answers = load_answers(next((tmp_path / "answers").glob("*.jsonl")))
    labels = tmp_path / "labels.jsonl"
    with labels.open("w", encoding="utf-8") as f:
        for r in answers:
            row = {"id": r.id, "correct": "C", "supported": "S", "answer_sha": answer_sha(r.text)}
            f.write(json.dumps(row) + "\n")
    assert main(judge_argv(tmp_path, testset, ollama.url, "--labels", str(labels))) == 0
    out = capsys.readouterr().out
    assert "Judge judge:1 compared with the human labels" in out
    assert "exact agreement 3/3 (100%)" in out


def test_cli_judge_refuses_labels_written_for_other_answers(tmp_path, monkeypatch, capsys, ollama):
    monkeypatch.setattr(specrag.search, "load_model", FakeModel)
    testset = write_eval_files(tmp_path)
    make_answers(tmp_path, testset, ollama)
    labels = tmp_path / "labels.jsonl"
    labels.write_text(
        json.dumps({"id": "q1", "correct": "C", "supported": "S", "answer_sha": "stale"}) + "\n",
        encoding="utf-8",
    )
    capsys.readouterr()
    assert main(judge_argv(tmp_path, testset, ollama.url, "--labels", str(labels))) == 1
    assert "changed since they were labelled" in capsys.readouterr().err


def test_cli_judge_before_any_answers_says_what_to_run_first(tmp_path, capsys, ollama):
    testset = write_eval_files(tmp_path)
    assert main(judge_argv(tmp_path, testset, ollama.url)) == 1
    assert "Run first: specrag eval-answers" in capsys.readouterr().err
    assert ollama.requests == []


def test_default_labels_file_sits_next_to_the_test_set():
    args = cli.build_parser().parse_args(["judge", "38.300", "--version", "j50"])
    assert cli.default_labels_path(args) == Path("testset") / "labels-38300-j50-llama3.1-8b-k5.jsonl"
