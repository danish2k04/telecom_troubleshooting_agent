"""Tests added after the adversarial review: boundaries, loud failures, and fixes for real defects."""

import io
import re
import urllib.error
import zipfile

import docx
import pytest
from lxml import etree

from fixture_docx import _add_missing_styles
from realspec import REAL_DOCX, needs_real_spec
from specrag import download
from specrag.chunk import Chunk, make_id, read_jsonl, write_jsonl
from specrag.download import DownloadError, download_spec, extract_docx
from specrag.parse import (
    MIN_TAIL_WORDS,
    VML,
    M,
    W,
    paragraph_text,
    parse_docx,
    parse_heading,
    sections_to_chunks,
    split_lines,
    table_lines,
)

NS = f'xmlns:w="{W[1:-1]}" xmlns:m="{M[1:-1]}" xmlns:v="{VML[1:-1]}"'


def words(n: int) -> str:
    return " ".join(["w"] * n)


def para(inner: str):
    return etree.fromstring(f"<w:p {NS}>{inner}</w:p>")


def table(*rows: list[str]):
    """A raw <w:tbl>. A cell text may hold several paragraphs separated by '|'."""

    def cell(text: str) -> str:
        return "<w:tc>" + "".join(f"<w:p><w:r><w:t>{t}</w:t></w:r></w:p>" for t in text.split("|")) + "</w:tc>"

    body = "".join("<w:tr>" + "".join(cell(c) for c in row) + "</w:tr>" for row in rows)
    return etree.fromstring(f"<w:tbl {NS}>{body}</w:tbl>")


def build_doc(tmp_path, items):
    """A small .docx from (style, text) pairs."""
    document = docx.Document()
    _add_missing_styles(document)
    for style, text in items:
        document.add_paragraph(text, style=style)
    path = tmp_path / "doc.docx"
    document.save(str(path))
    return path


# ---------- parse_heading ----------


def test_parse_heading_strips_and_collapses_whitespace():
    assert parse_heading("  4.3\tTitle  ") == ("4.3", "Title")
    assert parse_heading("4.3\tA   B") == ("4.3", "A B")
    assert parse_heading("Annex A (informative):\nQoS   Handling  in RAN") == (
        "A",
        "QoS Handling in RAN",
    )


@pytest.mark.parametrize("text", ["4.3 Title", "A\t", "Annex A (informative):", "", "\t"])
def test_parse_heading_rejects_shapes_that_are_not_headings(text):
    assert parse_heading(text) is None


# ---------- splitting boundaries ----------


def test_part_of_exactly_the_limit_is_allowed_and_one_more_word_splits():
    assert split_lines([words(100), words(100)], max_words=200) == [[words(100), words(100)]]
    assert len(split_lines([words(100), words(101)], max_words=200)) == 2


def test_tail_of_exactly_the_minimum_is_kept_but_one_less_is_merged():
    keep = split_lines([words(280), words(MIN_TAIL_WORDS)], max_words=300)
    assert [len(p) for p in keep] == [1, 1]
    merge = split_lines([words(280), words(MIN_TAIL_WORDS - 1)], max_words=300)
    assert [len(p) for p in merge] == [2]


def test_lead_in_line_stays_with_the_line_after_it():
    lines = [words(250), "The UE shall select as follows:", words(100)]
    parts = split_lines(lines, max_words=300)
    assert [p[0] for p in parts][1] == "The UE shall select as follows:"
    assert parts[0] == [words(250)]


def test_note_stays_with_the_line_before_it():
    lines = [words(250), words(100), "NOTE 2: refers to the line above"]
    parts = split_lines(lines, max_words=300)
    assert parts[-1] == [words(100), "NOTE 2: refers to the line above"]


# ---------- walker: what is skipped, kept or refused ----------


def test_toc_styled_paragraph_inside_the_body_is_skipped(tmp_path):
    path = build_doc(
        tmp_path,
        [("Heading 1", "1\tScope"), ("Normal", "Real text."), ("toc 1", "1\tScope\t5")],
    )
    assert parse_docx(path)[0].lines == ["Real text."]


def test_breadcrumb_skips_missing_ancestors_without_error(tmp_path):
    path = build_doc(tmp_path, [("Heading 1", "5\tTop"), ("Heading 3", "5.1.1\tDeep"), ("Normal", "t")])
    assert parse_docx(path)[1].path == "5 Top > 5.1.1 Deep"
    path = build_doc(tmp_path, [("Heading 3", "5.1.1\tDeep"), ("Normal", "t")])
    assert parse_docx(path)[0].path == "5.1.1 Deep"


def test_unnumbered_heading_before_the_first_section_is_dropped_with_its_text(tmp_path):
    path = build_doc(
        tmp_path,
        [("Heading 1", "Foreword"), ("Normal", "boilerplate"), ("Heading 1", "1\tScope"), ("Normal", "x")],
    )
    sections = parse_docx(path)
    assert [(s.number, s.lines) for s in sections] == [("1", ["x"])]


@pytest.mark.parametrize("bad", ["Unnumbered", "1.2 NoTab Title", ""])
def test_unreadable_heading_inside_the_body_is_an_error_not_silent_loss(tmp_path, bad):
    path = build_doc(
        tmp_path, [("Heading 1", "1\tScope"), ("Normal", "a"), ("Heading 2", bad), ("Normal", "b")]
    )
    with pytest.raises(ValueError, match="readable section number"):
        parse_docx(path)


def test_nested_bullets_are_indented_by_level(tmp_path):
    path = build_doc(
        tmp_path,
        [("Heading 1", "7\tRRC"), ("B1", "-\tIDLE:"), ("B2", "-\tPLMN;"), ("B3", "-\tdeep;")],
    )
    assert parse_docx(path)[0].lines == ["-\tIDLE:", "  -\tPLMN;", "    -\tdeep;"]


# ---------- tables ----------


def test_empty_merged_note_row_adds_no_line():
    assert table_lines(table(["A", "B"], ["1", "2"], [""])) == ["A: 1; B: 2"]


def test_row_with_more_cells_than_the_header_does_not_crash():
    assert table_lines(table(["A"], ["1", "2"])) == ["A: 1"]


def test_stray_dash_paragraph_after_a_note_is_dropped_but_a_dash_value_stays():
    tbl = table(["CAPC", "5QI"], ["4", "-"], ["NOTE: lower is higher|-"])
    assert table_lines(tbl) == ["CAPC: 4; 5QI: -", "NOTE: lower is higher"]


def test_unsupported_table_shapes_fail_loudly():
    nested = etree.fromstring(
        f"<w:tbl {NS}><w:tr><w:tc><w:tbl><w:tr><w:tc><w:p/></w:tc></w:tr></w:tbl><w:p/></w:tc></w:tr></w:tbl>"
    )
    with pytest.raises(ValueError, match="Nested"):
        table_lines(nested)
    vmerge = etree.fromstring(
        f'<w:tbl {NS}><w:tr><w:tc><w:tcPr><w:vMerge w:val="restart"/></w:tcPr><w:p/></w:tc></w:tr></w:tbl>'
    )
    with pytest.raises(ValueError, match="Vertically"):
        table_lines(vmerge)
    spanned = etree.fromstring(
        f'<w:tbl {NS}><w:tr><w:tc><w:tcPr><w:gridSpan w:val="2"/></w:tcPr><w:p/></w:tc><w:tc><w:p/></w:tc></w:tr></w:tbl>'
    )
    with pytest.raises(ValueError, match="merged cell"):
        table_lines(spanned)


# ---------- paragraph text: equations stored as pictures, subscript spacing ----------

EQUATION_SOURCE = (
    '<?xml version="1.0"?><w:wordDocument xmlns:w="urn:x" xmlns:m="' + M[1:-1] + '"><aml:annotation>'
    "<m:oMathPara><m:oMath><m:sSub><m:e><m:r><m:t>K</m:t></m:r></m:e>"
    "<m:sub><m:r><m:t>offset</m:t></m:r></m:sub></m:sSub></m:oMath></m:oMathPara>"
    "</aml:annotation></w:wordDocument>"  # undeclared 'aml:' prefix, like the real spec
)


def test_equation_stored_as_a_vml_picture_is_read():
    p = para("<w:r><w:t>offset </w:t></w:r><w:r><w:pict><v:shape/></w:pict></w:r><w:r><w:t>:</w:t></w:r>")
    p.find(f".//{VML}shape").set("equationxml", EQUATION_SOURCE)
    assert paragraph_text(p) == "offset K_{offset}:"


def test_unreadable_equation_picture_leaves_a_visible_marker():
    p = para("<w:r><w:pict><v:shape/></w:pict></w:r>")
    p.find(f".//{VML}shape").set("equationxml", "this is not xml at all")
    assert paragraph_text(p) == "[equation]"


def test_picture_without_equation_source_adds_nothing():
    assert paragraph_text(para("<w:r><w:pict><v:shape/></w:pict></w:r>")) == ""


def test_trailing_space_stays_outside_the_subscript_braces():
    p = para(
        '<w:r><w:rPr><w:vertAlign w:val="subscript"/></w:rPr><w:t xml:space="preserve">TA,offset </w:t></w:r>'
    )
    assert paragraph_text(p) == "_{TA,offset} "


# ---------- download ----------


def zip_bytes(*names: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name in names:
            zf.writestr(name, b"fake docx bytes")
    return buf.getvalue()


def test_zip_with_two_docx_files_is_rejected(tmp_path):
    zip_path = tmp_path / "x.zip"
    zip_path.write_bytes(zip_bytes("a.docx", "b.docx"))
    with pytest.raises(ValueError, match="exactly one"):
        extract_docx(zip_path, tmp_path)


def test_docx_extension_is_matched_in_any_case(tmp_path):
    zip_path = tmp_path / "x.zip"
    zip_path.write_bytes(zip_bytes("38300-j50.DOCX"))
    assert extract_docx(zip_path, tmp_path).name == "38300-j50.DOCX"


def test_timeout_becomes_a_readable_error(tmp_path, monkeypatch):
    def timeout(*args, **kwargs):
        raise TimeoutError("timed out")

    monkeypatch.setattr(download.urllib.request, "urlopen", timeout)
    with pytest.raises(DownloadError, match="Could not download"):
        download_spec("38.300", "j50", data_dir=tmp_path)


def test_cached_zip_is_used_without_downloading(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "38300-j50.zip").write_bytes(zip_bytes("38300-j50.docx"))

    def must_not_be_called(*args, **kwargs):
        raise AssertionError("downloaded although a cached zip exists")

    monkeypatch.setattr(download.urllib.request, "urlopen", must_not_be_called)
    assert download_spec("38.300", "j50", data_dir=tmp_path).name == "38300-j50.docx"


def test_corrupt_cached_zip_is_deleted_and_downloaded_again(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "38300-j50.zip").write_bytes(b"<html>not a zip</html>")
    monkeypatch.setattr(
        download.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(zip_bytes("38300-j50.docx"))
    )
    assert download_spec("38.300", "j50", data_dir=tmp_path).read_bytes() == b"fake docx bytes"


def test_fresh_download_that_is_not_a_zip_is_an_error_and_leaves_no_file(tmp_path, monkeypatch):
    monkeypatch.setattr(
        download.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"<html>blocked</html>")
    )
    with pytest.raises(DownloadError, match="valid zip"):
        download_spec("38.300", "j50", data_dir=tmp_path)
    assert not (tmp_path / "raw" / "38300-j50.zip").exists()


def test_http_error_keeps_its_cause(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise urllib.error.HTTPError("http://x", 403, "Forbidden", {}, None)

    monkeypatch.setattr(download.urllib.request, "urlopen", refuse)
    with pytest.raises(DownloadError) as info:
        download_spec("38.300", "zz9", data_dir=tmp_path)
    assert isinstance(info.value.__cause__, urllib.error.HTTPError)


# ---------- chunk file ----------

CHUNK = Chunk("38.300@j50#1", "38.300", "j50", "1", "Scope", "1 Scope", 1, 1, "pi π")


def test_non_ascii_text_is_written_as_characters_not_escapes(tmp_path):
    path = tmp_path / "c.jsonl"
    write_jsonl([CHUNK], path)
    raw = path.read_text(encoding="utf-8")
    assert "π" in raw
    assert "\\u03c0" not in raw


def test_bad_line_error_keeps_its_cause(tmp_path):
    path = tmp_path / "c.jsonl"
    path.write_text("not json\n", encoding="utf-8")
    with pytest.raises(ValueError) as info:
        list(read_jsonl(path))
    assert info.value.__cause__ is not None


@pytest.mark.parametrize(("part", "n_parts"), [(0, 1), (2, 1), (9, 3), (1, 0)])
def test_make_id_rejects_impossible_part_numbers(part, n_parts):
    with pytest.raises(ValueError):
        make_id("38.300", "j50", "1", part, n_parts)


# ---------- real-spec regressions for the defects the audit found ----------


@pytest.fixture(scope="module")
def real_whole():
    return {c.section: c for c in sections_to_chunks(parse_docx(REAL_DOCX), "38.300", "j50", 10**9)}


@pytest.fixture(scope="module")
def real_split():
    return sections_to_chunks(parse_docx(REAL_DOCX), "38.300", "j50")


@needs_real_spec
def test_real_picture_equations_in_16_19_2_1_are_read(real_whole):
    text = real_whole["16.19.2.1"].text
    assert "cell-specific offset K_{offset}:" in text
    assert "-\tK_{offset} is a configured scheduling offset" in text
    assert "The scheduling offset K_{offset} is used" in text


@needs_real_spec
def test_real_nested_bullets_keep_their_level(real_whole):
    lines = real_whole["7.2"].text.splitlines()
    assert "-\tRRC_IDLE:" in lines
    assert "  -\tPLMN selection;" in lines


@needs_real_spec
def test_real_note_row_has_no_stray_dash(real_whole):
    assert "NOTE: lower CAPC value means higher priority" in real_whole["5.6.2"].text.splitlines()


@needs_real_spec
def test_real_parts_never_start_with_a_note_or_follow_a_lead_in_colon(real_split):
    for chunk in real_split:
        if chunk.part > 1:
            assert not chunk.text.lstrip().startswith("NOTE"), chunk.id
        if chunk.part < chunk.n_parts:
            assert not chunk.text.rstrip().endswith(":"), chunk.id


@needs_real_spec
def test_real_chunks_have_no_double_spaces_or_empty_markup(real_split):
    for chunk in real_split:
        assert "  " not in re.sub(r"(?m)^ +", "", chunk.text), chunk.id  # indentation is allowed
        assert "[symbol" not in chunk.text and "[equation]" not in chunk.text, chunk.id
        assert "{}" not in chunk.text and " }" not in chunk.text, chunk.id
