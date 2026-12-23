"""Regression tests for the two defects found when all 717 chunks were read."""

import docx
from lxml import etree

from realspec import REAL_DOCX, needs_real_spec
from specrag.parse import M, W, paragraph_text, parse_docx, sections_to_chunks, split_lines

NS = f'xmlns:w="{W[1:-1]}" xmlns:m="{M[1:-1]}"'


def words(n: int) -> str:
    return " ".join(["w"] * n)


def para(inner: str):
    return etree.fromstring(f"<w:p {NS}>{inner}</w:p>")


def run(text: str, align: str | None = None) -> str:
    props = f'<w:rPr><w:vertAlign w:val="{align}"/></w:rPr>' if align else ""
    return f"<w:r>{props}<w:t>{text}</w:t></w:r>"


# ---------- adjacent sub/superscript runs are merged ----------


def test_adjacent_subscript_runs_become_one_subscript():
    # the real table G-1 cell: "T" then two separate subscript runs "RRC-" and "target"
    p = para(run("T") + run("RRC-", "subscript") + run("target", "subscript"))
    assert paragraph_text(p) == "T_{RRC-target}"


def test_subscripts_separated_by_plain_text_stay_separate():
    p = para(run("a", "subscript") + run("x") + run("b", "subscript"))
    assert paragraph_text(p) == "_{a}x_{b}"


def test_a_superscript_next_to_a_subscript_is_not_merged():
    p = para(run("N") + run("1", "superscript") + run("2", "subscript"))
    assert paragraph_text(p) == "N^{1}_{2}"


def test_a_subscripted_space_between_two_subscripts_keeps_them_apart():
    p = para(run("a", "subscript") + run(" ", "subscript") + run("b", "subscript"))
    assert paragraph_text(p) == "_{a} _{b}"


# ---------- bold mini-headings stay with the text they introduce ----------


def test_mini_heading_stays_with_the_next_line():
    lines = [words(250), "Detection mechanism", words(100)]
    assert split_lines(lines, max_words=300, keep_with_next={1}) == [
        [words(250)],
        ["Detection mechanism", words(100)],
    ]


def test_without_the_rule_the_heading_would_be_stranded_at_the_end_of_a_part():
    lines = [words(250), "Detection mechanism", words(100)]
    assert split_lines(lines, max_words=300)[0][-1] == "Detection mechanism"


def make_doc(tmp_path):
    document = docx.Document()
    document.add_paragraph("1\tScope", style="Heading 1")
    document.add_paragraph("Intro text.")
    document.add_paragraph().add_run("Detection mechanism").bold = True  # mini-heading
    document.add_paragraph("Body under the mini-heading.")
    document.add_paragraph().add_run("Short but not bold")  # plain: not a heading
    paragraph = document.add_paragraph()
    paragraph.add_run("Bold but far too long to be a heading " + words(20)).bold = True
    mixed = document.add_paragraph()
    mixed.add_run("Bold start ").bold = True
    mixed.add_run("then plain text")  # not entirely bold
    path = tmp_path / "doc.docx"
    document.save(str(path))
    return path


def test_only_short_entirely_bold_normal_paragraphs_are_mini_headings(tmp_path):
    section = parse_docx(make_doc(tmp_path))[0]
    assert section.lines[1] == "Detection mechanism"
    assert section.keep_with_next == {1}


# ---------- on the real spec ----------


@needs_real_spec
def test_real_spec_has_18_mini_headings_and_none_ends_a_part():
    sections = parse_docx(REAL_DOCX)
    assert sum(len(s.keep_with_next) for s in sections) == 18
    headings = {s.lines[i] for s in sections for i in s.keep_with_next}
    for chunk in sections_to_chunks(sections, "38.300", "j50"):
        assert chunk.text.rstrip().split("\n")[-1] not in headings, chunk.id


@needs_real_spec
def test_real_table_cell_with_split_subscript_reads_as_one_subscript():
    sections = {s.number: s for s in parse_docx(REAL_DOCX)}
    text = "\n".join(sections["G"].lines)
    assert "T_{RRC-target}" in text
    assert "_{RRC-}_{target}" not in text
