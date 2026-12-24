import re

import docx
import pytest
from docx import Document
from lxml import etree

from helpers import REAL_DOCX, _add_missing_styles, build_fixture, needs_real_spec
from specrag.chunk import make_id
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

# ---------- parse_heading: every input is a real heading from TS 38.300 j50 ----------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1\tScope", ("1", "Scope")),
        ("4.3.1.1\tNG User Plane", ("4.3.1.1", "NG User Plane")),
        ("A.1\tPDU Session Establishment", ("A.1", "PDU Session Establishment")),
        # 3GPP inserts later clauses with a letter suffix
        ("16.3.3a\tSlice-based cell reselection", ("16.3.3a", "Slice-based cell reselection")),
        (
            "16.10.6.5A\tReception of MBS Broadcast data",
            ("16.10.6.5A", "Reception of MBS Broadcast data"),
        ),
        # annex headings: the title is on the second line
        ("Annex A (informative):\nQoS Handling in RAN", ("A", "QoS Handling in RAN")),
        (
            "Annex F (normative):\nUse and structure of the I-RNTI",
            ("F", "Use and structure of the I-RNTI"),
        ),
    ],
)
def test_parse_heading(text, expected):
    assert parse_heading(text) == expected


def test_unnumbered_heading_returns_none():
    assert parse_heading("Foreword") is None


def test_text_tab_and_line_break():
    p = para("<w:r><w:t>a</w:t><w:tab/><w:t>b</w:t><w:br/><w:t>c</w:t></w:r>")
    assert paragraph_text(p) == "a\tb\nc"


def test_page_break_adds_nothing():
    p = para('<w:r><w:t>a</w:t><w:br w:type="page"/><w:t>b</w:t></w:r>')
    assert paragraph_text(p) == "ab"


def test_nbsp_becomes_space_and_no_break_hyphen_becomes_hyphen():
    p = para("<w:r><w:t>TR 21.905 non</w:t><w:noBreakHyphen/><w:t>specific</w:t></w:r>")
    assert paragraph_text(p) == "TR 21.905 non-specific"


def test_known_symbol_is_converted():
    p = para('<w:r><w:sym w:font="Symbol" w:char="F044"/></w:r><w:r><w:t>f</w:t></w:r>')
    assert paragraph_text(p) == "Δf"


def test_unknown_symbol_stays_visible_as_marker():
    p = para('<w:r><w:sym w:font="Wingdings" w:char="F0FC"/></w:r>')
    assert paragraph_text(p) == "[symbol Wingdings F0FC]"


def test_figure_and_object_runs_add_no_text():
    p = para("<w:r><w:object/></w:r><w:r><w:drawing/></w:r><w:r><w:t>x</w:t></w:r>")
    assert paragraph_text(p) == "x"


def test_superscript_and_subscript_runs_are_marked():
    p = para(
        "<w:r><w:t>2</w:t></w:r>"
        '<w:r><w:rPr><w:vertAlign w:val="superscript"/></w:rPr><w:t>n</w:t></w:r>'
        '<w:r><w:rPr><w:vertAlign w:val="subscript"/></w:rPr><w:t>x</w:t></w:r>'
    )
    assert paragraph_text(p) == "2^{n}_{x}"


def test_subscripted_space_is_not_marked():
    p = para(
        '<w:r><w:t>a</w:t></w:r><w:r><w:rPr><w:vertAlign w:val="subscript"/></w:rPr>'
        '<w:t xml:space="preserve"> </w:t></w:r><w:r><w:t>b</w:t></w:r>'
    )
    assert paragraph_text(p) == "a b"


def test_equation_with_subscript_is_kept_in_place():
    p = para(
        "<w:r><w:t>offsets </w:t></w:r>"
        "<m:oMath><m:sSub><m:sSubPr/><m:e><m:r><m:t>K</m:t></m:r></m:e>"
        "<m:sub><m:r><m:t>offset</m:t></m:r></m:sub></m:sSub></m:oMath>"
        "<w:r><w:t> and more</w:t></w:r>"
    )
    assert paragraph_text(p) == "offsets K_{offset} and more"


def test_equation_with_sub_and_superscript():
    p = para(
        "<m:oMath><m:sSubSup><m:sSubSupPr/><m:e><m:r><m:t>N</m:t></m:r></m:e>"
        "<m:sub><m:r><m:t>RB</m:t></m:r></m:sub>"
        "<m:sup><m:r><m:t>R2D</m:t></m:r></m:sup></m:sSubSup></m:oMath>"
    )
    assert paragraph_text(p) == "N_{RB}^{R2D}"


def test_runs_inside_a_hyperlink_are_read():
    p = para("<w:hyperlink><w:r><w:t>link</w:t></w:r></w:hyperlink>")
    assert paragraph_text(p) == "link"


# ---------- paragraph_text on real paragraphs of TS 38.300 j50 ----------


@pytest.fixture(scope="module")
def real_paragraphs():
    import docx

    return docx.Document(str(REAL_DOCX)).paragraphs


@needs_real_spec
def test_real_equation_text_is_kept(real_paragraphs):
    assert paragraph_text(real_paragraphs[4535]._p).endswith("two offsets K_{offset} and K_{mac}:")
    # python-docx alone returns "-\t is a configured ..." here: the equation text was lost
    assert paragraph_text(real_paragraphs[4536]._p).startswith(
        "-\tCommon TA is a configured timing offset"
    )


@needs_real_spec
def test_real_equation_with_super_and_subscripts(real_paragraphs):
    text = paragraph_text(real_paragraphs[5027]._p)
    assert "Δf=15∙10^{3} Hz" in text  # "∙" is the bullet operator used as a dot
    assert "N_{RB}^{R2D}" in text


@needs_real_spec
def test_real_symbol_and_superscript(real_paragraphs):
    text = paragraph_text(real_paragraphs[1461]._p)
    assert "sub-carrier spacing Δf = 2^{µ} × 15 kHz" in text


@needs_real_spec
def test_real_nbsp_and_no_break_hyphen(real_paragraphs):
    raw = real_paragraphs[749].text  # python-docx text still has the non-breaking space
    assert "TR 21.905" in raw
    cleaned = paragraph_text(real_paragraphs[749]._p)
    assert "TR 21.905 [1]" in cleaned
    assert " " not in cleaned
    assert "non-specific" in paragraph_text(real_paragraphs[672]._p)


@needs_real_spec
def test_real_figure_paragraph_is_empty_and_annex_heading_has_newline(real_paragraphs):
    assert paragraph_text(real_paragraphs[1151]._p) == ""
    assert paragraph_text(real_paragraphs[5566]._p) == "Annex H (informative):\nChange history"


@pytest.fixture(scope="module")
def sections(tmp_path_factory):
    return parse_docx(build_fixture(tmp_path_factory.mktemp("fx") / "fixture.docx"))


@pytest.fixture(scope="module")
def chunks(sections):
    return sections_to_chunks(sections, "99.999", "a00")


def by_section(items):
    return {item.number if hasattr(item, "number") else item.section: item for item in items}


# ---------- on the synthetic fixture (always runs) ----------


def test_sections_in_order_without_cover_toc_foreword_or_change_history(sections):
    assert [s.number for s in sections] == [
        "1", "2", "3", "3.1", "3.1.1", "3.1.1.1", "3.1.1.1.1", "3.2a",
        "4", "5", "6", "7", "A", "A.1", "A.2", "B",
    ]  # fmt: skip


def test_nothing_from_skipped_regions_leaks_into_text(chunks):
    everything = "\n".join(c.text for c in chunks)
    assert "Foreword body" not in everything  # unnumbered Foreword
    assert "TS 99.999" not in everything  # cover page
    assert "Trailing paragraph" not in everything  # after the change history
    assert "Change history" not in everything
    assert "\t5" not in everything  # no table-of-contents line like "1<TAB>Scope<TAB>5"


def test_empty_parents_are_dropped_as_chunks_but_stay_as_sections(sections, chunks):
    assert {"3", "3.1", "A"} <= {s.number for s in sections}
    assert {"3", "3.1", "A"}.isdisjoint({c.section for c in chunks})


def test_path_lists_ancestors_including_dropped_empty_ones(chunks):
    got = by_section(chunks)
    assert got["3.1.1"].path == "3 Empty Parent > 3.1 Also Empty > 3.1.1 Depth Three"
    assert got["3.1.1.1.1"].path.count(" > ") == 4  # five levels


def test_path_skips_a_missing_ancestor_number(chunks):
    # 3.2a has no 3.2 in the fixture; its path still contains section 3
    assert by_section(chunks)["3.2a"].path == "3 Empty Parent > 3.2a Letter Suffix"


def test_annex_heading_gives_letter_and_title_and_subsections_nest_under_it(chunks):
    got = by_section(chunks)
    assert got["A.1"].path == "Annex A QoS Handling > A.1 Flow One"
    assert got["B"].title == "Profiles"  # the title after the line break
    assert got["B"].path == "Annex B Profiles"


def test_empty_body_paragraph_adds_nothing(chunks):
    assert by_section(chunks)["2"].text == "[1]\tFirst reference."


def test_all_body_styles_are_kept(chunks):
    got = by_section(chunks)
    assert got["3.1.1"].text.splitlines() == [
        "Text at depth three.", "-\tbullet one;", "  -\tnested bullet;", "    1\tthird level;",
    ]  # fmt: skip  (B2 is indented by 2 spaces, B3 by 4)
    assert "NOTE:\tA note paragraph." in got["3.1.1.1"].text
    assert got["3.1.1.1.1"].text.splitlines() == [
        "Text at depth five.", "Where:", "Equation-world text.",
    ]  # fmt: skip


def test_equation_text_is_part_of_the_paragraph(chunks):
    assert by_section(chunks)["5"].text.splitlines() == [
        "Offset Koffset is configured.",
        "-\tCommon TA is a configured timing offset.",
    ]


def test_chunk_ids_are_unique_and_follow_make_id(chunks):
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids))
    assert all(
        c.id == make_id("99.999", "a00", c.section, c.part, c.n_parts) for c in chunks
    )


def test_last_chunk_is_the_last_annex_before_change_history(chunks):
    assert chunks[-1].section == "B"
    assert "H" not in {c.section for c in chunks}


def test_duplicate_section_number_is_an_error(tmp_path):
    doc = Document()
    doc.add_paragraph("1\tFirst", style="Heading 1")
    doc.add_paragraph("1\tFirst again", style="Heading 1")
    path = tmp_path / "dup.docx"
    doc.save(str(path))
    with pytest.raises(ValueError, match="appears twice"):
        parse_docx(path)


# ---------- golden checks on the real TS 38.300 j50 (skipped without data/) ----------


@pytest.fixture(scope="module")
def real_sections():
    return parse_docx(REAL_DOCX)


@pytest.fixture(scope="module")
def real_chunks(real_sections):
    return sections_to_chunks(real_sections, "38.300", "j50")


@pytest.fixture(scope="module")
def real_whole(real_sections):
    """One chunk per section: nothing is split."""
    return sections_to_chunks(real_sections, "38.300", "j50", max_words=10**9)


@needs_real_spec
def test_real_counts_match_the_independent_oracle(real_sections, real_whole):
    # 617 headings in the table of contents, minus Foreword and the Change history annex;
    # 134 of the remaining ones are parents with no text of their own.
    assert len(real_sections) == 615
    assert sum(1 for s in real_sections if not s.lines) == 134
    assert len(real_whole) == 481


@needs_real_spec
def test_real_first_and_last_chunk(real_chunks):
    assert real_chunks[0].section == "1"
    assert real_chunks[0].text.startswith(
        "The present document provides an overview and overall description of the NG-RAN"
    )
    assert real_chunks[-1].section == "G"
    assert "H" not in {c.section for c in real_chunks}


@needs_real_spec
def test_real_ids_unique_and_no_foreword_or_toc_text(real_chunks):
    assert len({c.id for c in real_chunks}) == len(real_chunks)
    everything = "\n".join(c.text for c in real_chunks)
    assert "Version x.y.z" not in everything  # the Foreword
    assert "RAN2 97bis" not in everything  # the change history table


@needs_real_spec
def test_real_path_and_annex_subsection(real_chunks):
    got = by_section(real_chunks)
    assert "4.3 Network Interfaces > 4.3.1 NG Interface" in got["4.3.1.1"].path
    assert got["A.1"].path.startswith("Annex A QoS Handling in RAN > A.1")
    assert "A" not in got  # the annex heading itself has no text of its own


# ---------- tables ----------


def make_table(*rows: list[str]):
    """A raw <w:tbl>; a row with one entry becomes one cell (like a merged NOTE row)."""

    def cell(text: str) -> str:
        paragraphs = "".join(f"<w:p><w:r><w:t>{t}</w:t></w:r></w:p>" for t in text.split("|"))
        return f"<w:tc>{paragraphs}</w:tc>"

    body = "".join("<w:tr>" + "".join(cell(c) for c in row) + "</w:tr>" for row in rows)
    return etree.fromstring(f"<w:tbl {NS}>{body}</w:tbl>")


def test_table_rows_become_header_value_lines():
    tbl = make_table(["CAPC", "5QI"], ["1", "1, 3, 5"], ["4", "-"])
    assert table_lines(tbl) == ["CAPC: 1; 5QI: 1, 3, 5", "CAPC: 4; 5QI: -"]


def test_empty_header_cell_is_labelled_by_column_number():
    tbl = make_table(["", "CP"], ["0", "Normal"])
    assert table_lines(tbl) == ["column 1: 0; CP: Normal"]


def test_single_merged_cell_row_is_kept_as_plain_text_once():
    tbl = make_table(["A", "B", "C"], ["1", "2", "3"], ["NOTE: about the table"])
    assert table_lines(tbl) == ["A: 1; B: 2; C: 3", "NOTE: about the table"]


def test_cell_paragraphs_are_joined_and_empty_cells_left_out():
    tbl = make_table(["A", "B"], ["20 bits|(~1 million values)", ""])
    assert table_lines(tbl) == ["A: 20 bits (~1 million values)"]


def test_table_with_only_a_header_gives_no_lines():
    assert table_lines(make_table(["A", "B"])) == []


def test_fixture_tables_appear_in_place_between_their_caption_and_the_next_text(chunks):
    assert by_section(chunks)["4"].text.splitlines() == [
        "Table 4-1: Image header example",
        "column 1: 0; column 2: 15; CP: Normal; Supported: Yes",
        "column 1: 1; column 2: 30; CP: Normal, Extended; Supported: No",
        "NOTE: merged note row spanning all columns",
        "Table 4-2: Plain header",
        "CAPC: 1; 5QI: 1, 3, 5",
        "CAPC: 2; 5QI: -",
        "Figure 4-1: A figure caption",
    ]


def test_annex_table_and_change_history_table(chunks):
    assert by_section(chunks)["B"].text.splitlines() == [
        "Annex B body with a table.",
        "Table B-1: profiles",
        "Profile ID: 1; Bits: 20 bits (~1 million)",
        "Profile ID: 2; Bits: 16 bits",
    ]  # the change-history table after it is not included


@needs_real_spec
def test_real_tables_are_in_their_sections(real_whole):
    got = by_section(real_whole)
    assert "column 1: 0; column 2: 15; CP: Normal; Supported for data: Yes" in got["5.1"].text
    assert "CAPC: 2; 5QI: 2, 7, 71" in got["5.6.2"].text
    assert got["5.6.2"].text.count("lower CAPC value means higher priority") == 1
    assert got["16.3.2.1"].text.count("The set of default AMFs is configured") == 1
    assert "Profile ID: 2; UE specific reference: 20 bits (~1 million values)" in got["C"].text


# ---------- splitting long sections ----------


def test_short_sections_are_not_split():
    assert split_lines(["a b c", "d e"], max_words=10) == [["a b c", "d e"]]


def test_lines_are_packed_up_to_the_limit_and_never_cut():
    lines = [f"{k} " + "w " * 99 for k in range(5)]  # five lines of 100 words each
    parts = split_lines(lines, max_words=250)
    assert [len(p) for p in parts] == [2, 2, 1]
    assert [line for part in parts for line in part] == lines  # nothing lost, same order


def test_one_oversize_line_stays_whole_in_its_own_part():
    long_line = " ".join(["x"] * 400)
    parts = split_lines(["intro " * 60, long_line, "outro " * 60], max_words=300)
    assert [long_line] in parts


def test_tiny_last_part_is_merged_into_the_previous_one():
    lines = ["w " * 280, "w " * 280, "tail words only"]
    assert [len(p) for p in split_lines(lines, max_words=300)] == [1, 2]


def test_fixture_long_section_is_split_with_shared_section_and_path(chunks):
    parts = [c for c in chunks if c.section == "6"]
    assert [(c.part, c.n_parts) for c in parts] == [(1, 2), (2, 2)]
    assert [c.id for c in parts] == ["99.999@a00#6:1", "99.999@a00#6:2"]
    assert len({c.path for c in parts}) == 1
    # every paragraph is whole and in order: P0..P7 across the two parts
    texts = "\n".join(c.text for c in parts).splitlines()
    assert [line.split()[0] for line in texts] == [f"P{k}" for k in range(8)]


def test_fixture_single_oversize_paragraph_is_kept_as_one_chunk(chunks):
    huge = [c for c in chunks if c.section == "7"]
    assert len(huge) == 1
    assert len(huge[0].text.split()) == 350


@needs_real_spec
def test_real_splitting_loses_no_text_and_keeps_ids_unique(real_chunks, real_whole):
    words = lambda cs: sum(len(c.text.split()) for c in cs)  # noqa: E731
    assert words(real_chunks) == words(real_whole)
    assert len({c.id for c in real_chunks}) == len(real_chunks)
    assert len(real_chunks) == 717  # 481 sections, about 110 of them split into 2 to 10 parts


@needs_real_spec
def test_real_parts_stay_near_the_size_limit(real_chunks):
    sizes = [len(c.text.split()) for c in real_chunks]
    assert max(sizes) < 400  # 300-word limit plus a merged tail of under 50 words


@needs_real_spec
def test_real_definitions_clause_is_split_between_entries(real_chunks):
    parts = [c for c in real_chunks if c.section == "3.2"]
    assert len(parts) == 10
    assert parts[0].text.startswith("For the purposes of the present document")
    assert parts[1].text.startswith("Air to Ground network:")  # a new part starts at an entry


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


# ---------- real-spec regressions for the defects the audit found ----------


@pytest.fixture(scope="module")
def real_by_section():
    return {c.section: c for c in sections_to_chunks(parse_docx(REAL_DOCX), "38.300", "j50", 10**9)}


@pytest.fixture(scope="module")
def real_split():
    return sections_to_chunks(parse_docx(REAL_DOCX), "38.300", "j50")


@needs_real_spec
def test_real_picture_equations_in_16_19_2_1_are_read(real_by_section):
    text = real_by_section["16.19.2.1"].text
    assert "cell-specific offset K_{offset}:" in text
    assert "-\tK_{offset} is a configured scheduling offset" in text
    assert "The scheduling offset K_{offset} is used" in text


@needs_real_spec
def test_real_nested_bullets_keep_their_level(real_by_section):
    lines = real_by_section["7.2"].text.splitlines()
    assert "-\tRRC_IDLE:" in lines
    assert "  -\tPLMN selection;" in lines


@needs_real_spec
def test_real_note_row_has_no_stray_dash(real_by_section):
    assert "NOTE: lower CAPC value means higher priority" in real_by_section["5.6.2"].text.splitlines()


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
