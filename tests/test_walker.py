from pathlib import Path

import pytest
from docx import Document
from lxml import etree

from fixture_docx import build_fixture
from specrag.chunk import make_id
from specrag.parse import W, parse_docx, sections_to_chunks, split_lines, table_lines

REAL_DOCX = Path(__file__).parents[1] / "data" / "raw" / "38300-j50.docx"
needs_real_spec = pytest.mark.skipif(not REAL_DOCX.exists(), reason="spec not downloaded")
NS = f'xmlns:w="{W[1:-1]}"'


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
        "Text at depth three.", "-\tbullet one;", "-\tnested bullet;", "1\tthird level;",
    ]  # fmt: skip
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
    assert len(real_chunks) == 714  # 481 sections, 110 of them split into 2 to 10 parts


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
