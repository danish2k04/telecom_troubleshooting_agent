from pathlib import Path

import pytest
from docx import Document

from fixture_docx import build_fixture
from specrag.chunk import make_id
from specrag.parse import parse_docx, sections_to_chunks

REAL_DOCX = Path(__file__).parents[1] / "data" / "raw" / "38300-j50.docx"
needs_real_spec = pytest.mark.skipif(not REAL_DOCX.exists(), reason="spec not downloaded")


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
    assert all(c.id == make_id("99.999", "a00", c.section) for c in chunks)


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


@needs_real_spec
def test_real_counts_match_the_independent_oracle(real_sections, real_chunks):
    # 617 headings in the table of contents, minus Foreword and the Change history annex;
    # 134 of the remaining ones are parents with no text of their own.
    assert len(real_sections) == 615
    assert sum(1 for s in real_sections if not s.lines) == 134
    assert len(real_chunks) == 481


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
