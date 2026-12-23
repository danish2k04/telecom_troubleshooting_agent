import shutil

import pytest

from fixture_docx import build_fixture
from realspec import REAL_DOCX, needs_real_spec
from specrag import cli
from specrag.chunk import read_jsonl
from specrag.download import DownloadError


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
