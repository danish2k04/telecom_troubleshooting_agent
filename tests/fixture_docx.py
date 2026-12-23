"""Build a SMALL synthetic 3GPP-style .docx that exercises every tricky parser case.

It lets the parser tests run without the real spec (which is git-ignored, so CI has none).
Style names are the REAL ones from 38300-j50.docx (toc 1..8, Heading 1..8, B1..B3, NO, EX, EW,
FP, TH, TF). Section numbers and texts are synthetic and say so; they are not spec content.
"""

from pathlib import Path

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
EXTRA_STYLES = [
    "toc 1", "toc 2", "toc 3", "toc 8", "B1", "B2", "B3", "NO", "EX", "EW", "FP", "TH", "TF",
]  # fmt: skip
LONG_PARA = ("word " * 59).strip() + "."  # 60 words


def _add_missing_styles(doc):
    for name in EXTRA_STYLES:
        if name not in [s.name for s in doc.styles]:
            doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH).base_style = doc.styles["Normal"]


def _math_para(doc, style, before, math_text, after):
    """Paragraph: run(before), <m:oMath>math</m:oMath>, run(after). python-docx's own
    paragraph.text drops the equation (verified on the real spec, paragraph 4536)."""
    p = doc.add_paragraph(style=style)
    if before:
        p.add_run(before)
    p._p.append(
        parse_xml(f'<m:oMath xmlns:m="{M_NS}"><m:r><m:t>{math_text}</m:t></m:r></m:oMath>')
    )
    if after:
        p.add_run(after)
    return p


def _set_cell(cell, text, drawing=False):
    cell.text = text
    if drawing:  # image-like header: a run holding a stub w:drawing and no text
        run = cell.paragraphs[0].add_run()
        run._r.append(parse_xml(f"<w:drawing {nsdecls('w')}/>"))


def _table(doc, rows, header_drawing_cols=(), note=None):
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            _set_cell(table.cell(r, c), value, drawing=(r == 0 and c in header_drawing_cols))
    if note:  # a NOTE row: one cell merged across all columns (gridSpan)
        merged = table.add_row().cells[0].merge(table.rows[-1].cells[-1])
        merged.text = note
    return table


def _annex_heading(doc, letter, kind, title):
    """'Annex A (informative):<line break>Title' in style Heading 8, like the real spec."""
    heading = doc.add_paragraph(style="Heading 8")
    heading.add_run(f"Annex {letter} ({kind}):").add_break()
    heading.add_run(title)


def build_fixture(path) -> Path:
    doc = Document()
    _add_missing_styles(doc)
    add = doc.add_paragraph

    # Cover and table of contents: everything before the first numbered heading
    add("3GPP TS 99.999 V0.0.0 (synthetic)")
    for text, style in [
        ("Foreword\t3", "toc 1"),
        ("1\tScope\t5", "toc 1"),
        ("1.1\tSub\t5", "toc 2"),
        ("3\tEmpty parent\t6", "toc 1"),
        ("Annex A (informative): QoS\t30", "toc 8"),
        ("Annex H (informative): Change history\t31", "toc 8"),
    ]:
        add(text, style=style)
    add("Foreword", style="Heading 1")  # unnumbered: must be skipped
    add("Foreword body that must NOT become a chunk.")

    # Plain sections, an empty body paragraph, and a chain of empty parents
    add("1\tScope", style="Heading 1")
    add("The present document provides a synthetic overview.")
    add("2\tReferences", style="Heading 1")
    add("[1]\tFirst reference.", style="B1")
    add("", style="B2")
    add("3\tEmpty Parent", style="Heading 1")
    add("3.1\tAlso Empty", style="Heading 2")
    add("3.1.1\tDepth Three", style="Heading 3")
    add("Text at depth three.")
    add("-\tbullet one;", style="B1")
    add("-\tnested bullet;", style="B2")
    add("1\tthird level;", style="B3")
    add("3.1.1.1\tDepth Four", style="Heading 4")
    add("Text at depth four.")
    add("NOTE:\tA note paragraph.", style="NO")
    add("3.1.1.1.1\tDepth Five", style="Heading 5")
    add("Text at depth five.", style="EX")
    add("Where:", style="FP")
    add("Equation-world text.", style="EW")
    add("3.2a\tLetter Suffix", style="Heading 2")  # no 3.2 exists: the path skips it
    add("Suffix section text.")

    # Tables
    add("4\tTables", style="Heading 1")
    add("Table 4-1: Image header example", style="TH")
    _table(
        doc,
        [
            ["", "", "CP", "Supported"],
            ["0", "15", "Normal", "Yes"],
            ["1", "30", "Normal, Extended", "No"],
        ],
        header_drawing_cols=(0, 1),
        note="NOTE:\tmerged note row spanning all columns",
    )
    add("")
    add("Table 4-2: Plain header", style="TH")
    _table(doc, [["CAPC", "5QI"], ["1", "1, 3, 5"], ["2", "-"]])
    add("", style="TH")  # empty figure placeholder paragraph
    add("Figure 4-1: A figure caption", style="TF")

    # Equations
    add("5\tMath", style="Heading 1")
    _math_para(doc, "Normal", "Offset ", "Koffset", " is configured.")
    _math_para(doc, "B1", "-\t", "Common TA", " is a configured timing offset.")

    # A long section (8 x 60 = 480 words) and one over-long single paragraph
    add("6\tLong Section", style="Heading 1")
    for k in range(8):
        add(f"P{k} {LONG_PARA}")
    add("7\tHuge Single Paragraph", style="Heading 1")
    add(" ".join(["lorem"] * 350))

    # Annexes: Heading 8 for the annex, Heading 1 for its subsections
    _annex_heading(doc, "A", "informative", "QoS Handling")
    add("A.1\tFlow One", style="Heading 1")
    add("Annex subsection text.")
    add("A.2\tFlow Two", style="Heading 1")
    add("Second annex subsection.", style="B1")
    _annex_heading(doc, "B", "normative", "Profiles")
    add("Annex B body with a table.")
    add("Table B-1: profiles", style="TH")
    _table(doc, [["Profile ID", "Bits"], ["1", "20 bits\n(~1 million)"], ["2", "16 bits"]])
    add("")

    # Change history: the parser must stop here
    _annex_heading(doc, "H", "informative", "Change history")
    table = doc.add_table(rows=1, cols=4)
    table.cell(0, 0).merge(table.cell(0, 3)).text = "Change history"
    add("Trailing paragraph after change history.")

    doc.save(str(path))
    return Path(path)
