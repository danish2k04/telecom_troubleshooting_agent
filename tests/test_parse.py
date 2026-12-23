from pathlib import Path

import pytest
from lxml import etree

from specrag.parse import M, W, paragraph_text, parse_heading

REAL_DOCX = Path(__file__).parents[1] / "data" / "raw" / "38300-j50.docx"
needs_real_spec = pytest.mark.skipif(not REAL_DOCX.exists(), reason="spec not downloaded")
NS = f'xmlns:w="{W[1:-1]}" xmlns:m="{M[1:-1]}"'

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


# ---------- paragraph_text on small synthetic XML (always runs) ----------


def para(inner: str):
    return etree.fromstring(f"<w:p {NS}>{inner}</w:p>")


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
