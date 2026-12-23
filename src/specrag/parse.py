"""Turn a 3GPP .docx specification into Chunks."""

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import docx

from specrag.chunk import Chunk, make_id, parent_section

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"  # Word XML namespace
M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"  # equation namespace

# Symbol-font characters (<w:sym>) that python-docx drops. Verified in the spec: F044 is the
# capital Delta in "Δf" (clause 5.1). Add entries here only after checking the real document.
SYMBOLS = {("Symbol", "F044"): "Δ"}
# Elements that only wrap runs; we look inside them.
RUN_WRAPPERS = {W + "hyperlink", W + "ins", W + "smartTag"}

# "4.3.1.1<TAB>NG User Plane", "A.1<TAB>PDU Session Establishment", "16.3.3a<TAB>Slice-based ..."
# Parts after the first are digits with an optional letter suffix (3GPP inserts clauses as 16.3.3a).
NUMBERED_RE = re.compile(r"^(?P<number>(?:\d+|[A-Z])(?:\.\d+[a-zA-Z]?)*)\t(?P<title>.+)$")
# "Annex A (informative):<NEWLINE>QoS Handling in RAN"
ANNEX_RE = re.compile(r"^Annex (?P<letter>[A-Z])\s+\((?:informative|normative)\):\s*(?P<title>.+)$")


def parse_heading(text: str) -> tuple[str, str] | None:
    """Split heading text into (section number, title); None if it has no number.

    Annex headings become ("A", title), so that "A.1" has the parent "A" like "4.3" has "4".
    Titles are whitespace-normalised.
    """
    text = text.strip()
    if match := NUMBERED_RE.match(text):
        return match["number"], " ".join(match["title"].split())
    if match := ANNEX_RE.match(text):
        return match["letter"], " ".join(match["title"].split())
    return None


def paragraph_text(p) -> str:
    """Plain text of a paragraph XML element (<w:p>), including what python-docx drops.

    Unlike `docx.Paragraph.text` this keeps equations (as readable text such as K_{offset})
    and symbol characters. Figures and embedded objects contain no text and add nothing.
    Works on any <w:p>, so it also serves paragraphs inside table cells.
    """
    return "".join(_inline_text(p)).replace("\xa0", " ")  # non-breaking space -> space


def _inline_text(parent) -> Iterator[str]:
    for child in parent:
        if child.tag == W + "r":
            text = "".join(_run_text(child))
            # Superscript/subscript formatting carries meaning (2^µ is not 2µ), so keep it
            # visible. Whitespace-only runs are skipped: the spec has subscripted spaces.
            align = child.find(f"{W}rPr/{W}vertAlign")
            mark = {"superscript": "^", "subscript": "_"}.get(
                align.get(W + "val") if align is not None else None
            )
            yield f"{mark}{{{text}}}" if mark and text.strip() else text
        elif child.tag == M + "oMath":
            yield _math_text(child)
        elif child.tag == M + "oMathPara":  # a display equation wraps one or more <m:oMath>
            for math in child.iter(M + "oMath"):
                yield _math_text(math)
        elif child.tag in RUN_WRAPPERS:
            yield from _inline_text(child)


def _run_text(run) -> Iterator[str]:
    for item in run:
        if item.tag == W + "t":
            yield item.text or ""
        elif item.tag == W + "tab":
            yield "\t"
        elif item.tag == W + "br":
            # A page break is layout, not content. A line break splits a line (annex headings).
            yield "" if item.get(W + "type") == "page" else "\n"
        elif item.tag == W + "noBreakHyphen":
            yield "-"
        elif item.tag == W + "sym":
            font, char = item.get(W + "font"), item.get(W + "char")
            # Never lose a character silently: unknown symbols stay visible as a marker.
            yield SYMBOLS.get((font, char), f"[symbol {font} {char}]")


def _math_text(el) -> str:
    """Linearise an equation: text in order, subscripts as _{..}, superscripts as ^{..}."""
    if el.tag == M + "t":
        return el.text or ""
    if el.tag in (M + "sSub", M + "sSup", M + "sSubSup"):
        parts = {child.tag: _math_text(child) for child in el}
        out = parts.get(M + "e", "")
        if M + "sub" in parts:
            out += "_{" + parts[M + "sub"] + "}"
        if M + "sup" in parts:
            out += "^{" + parts[M + "sup"] + "}"
        return out
    # Any other equation element: join its children, skipping property elements (...Pr).
    return "".join(
        _math_text(child)
        for child in el
        if isinstance(child.tag, str) and not child.tag.endswith("Pr")
    )


# ---------------------------------------------------------------------------------------------
# Walking the document: paragraphs -> sections -> chunks
# ---------------------------------------------------------------------------------------------

STOP_TITLE = "Change history"  # the last annex; it is one huge table and is left out


@dataclass
class Section:
    """One numbered heading and the text lines that follow it, before the next heading."""

    number: str
    title: str
    path: str  # breadcrumb of ancestors, e.g. "4 Overall ... > 4.3 Network Interfaces"
    lines: list[str] = field(default_factory=list)


def _label(number: str, title: str) -> str:
    # Annex "A" is shown as "Annex A ..." so the breadcrumb reads naturally.
    return f"Annex {number} {title}" if number.isalpha() else f"{number} {title}"


def _cell_text(tc) -> str:
    """Text of a table cell: its paragraphs on one line, whitespace collapsed."""
    return " ".join(" ".join(paragraph_text(p) for p in tc.findall(W + "p")).split())


def table_lines(tbl) -> list[str]:
    """Render a table as text lines: the first row is the header, each other row one line.

    A data row becomes "Header: value; Header: value" so every line names its columns.
    - A header cell with no text (an image in the spec) is labelled "column N".
    - A row holding a single cell merged across the table (a NOTE row) is kept as plain text.
    - Empty cells are left out. Merged cells are read from the XML, so they appear only once.
    """
    rows = [row.findall(W + "tc") for row in tbl.findall(W + "tr")]
    if not rows:
        return []
    headers = [_cell_text(tc) or f"column {i}" for i, tc in enumerate(rows[0], start=1)]
    lines = []
    for cells in rows[1:]:
        texts = [_cell_text(tc) for tc in cells]
        if len(cells) == 1 and len(headers) > 1:  # spanning row such as "NOTE: ..."
            if texts[0]:
                lines.append(texts[0])
            continue
        pairs = [f"{h}: {t}" for h, t in zip(headers, texts, strict=False) if t]
        if pairs:
            lines.append("; ".join(pairs))
    return lines


def _style_name(p, style_names: dict[str, str]) -> str:
    style = p.find(f"{W}pPr/{W}pStyle")
    return style_names.get(style.get(W + "val"), "Normal") if style is not None else "Normal"


def parse_docx(path: Path) -> list[Section]:
    """Split the spec into Sections, in document order (empty parent sections included).

    Skipped on purpose: everything before the first numbered heading (cover, table of
    contents, unnumbered Foreword), and everything from the "Change history" annex on.
    """
    document = docx.Document(str(path))
    style_names = {s.style_id: s.name for s in document.styles}
    sections: list[Section] = []
    by_number: dict[str, Section] = {}
    current: Section | None = None

    for el in document.element.body.iterchildren():
        if el.tag == W + "tbl":
            if current is not None:
                current.lines.extend(table_lines(el))
            continue
        if el.tag != W + "p":
            continue  # bookmarks and the final section-properties element
        style = _style_name(el, style_names)
        text = paragraph_text(el).strip()

        if style.startswith("Heading"):
            heading = parse_heading(text)
            if heading is None:  # e.g. "Foreword": no number, so no section
                current = None
                continue
            number, title = heading
            if title == STOP_TITLE:
                break
            if number in by_number:
                raise ValueError(f"Section number {number!r} appears twice")
            ancestors = []
            parent = parent_section(number)
            while parent is not None:  # walk up; skip any ancestor number the spec lacks
                if parent in by_number:
                    ancestors.append(_label(parent, by_number[parent].title))
                parent = parent_section(parent)
            path = " > ".join([*reversed(ancestors), _label(number, title)])
            current = Section(number, title, path)
            sections.append(current)
            by_number[number] = current
        elif current is not None and not style.startswith("toc") and text:
            current.lines.append(text)

    return sections


MAX_WORDS = 300  # target size of a chunk; search models read only ~256-512 tokens
MIN_TAIL_WORDS = 50  # a shorter last piece is merged into the piece before it


def _words(line: str) -> int:
    return len(line.split())


def split_lines(lines: list[str], max_words: int = MAX_WORDS) -> list[list[str]]:
    """Group lines into parts of at most max_words words, never cutting inside a line.

    A single line longer than max_words stays whole in a part of its own. A last part with
    fewer than MIN_TAIL_WORDS words is merged into the part before it.
    """
    parts: list[list[str]] = []
    size = 0
    for line in lines:
        n = _words(line)
        if parts and size + n <= max_words:
            parts[-1].append(line)
            size += n
        else:
            parts.append([line])
            size = n
    if len(parts) > 1 and sum(_words(line) for line in parts[-1]) < MIN_TAIL_WORDS:
        parts[-2].extend(parts.pop())
    return parts


def sections_to_chunks(
    sections: list[Section], spec: str, version: str, max_words: int = MAX_WORDS
) -> list[Chunk]:
    """Turn sections into chunks. Empty sections are dropped (they stay in `path`);
    long sections are split into several chunks that all keep the section number."""
    chunks = []
    for s in sections:
        parts = split_lines(s.lines, max_words)
        for n, part in enumerate(parts, start=1):
            chunks.append(
                Chunk(
                    id=make_id(spec, version, s.number, n, len(parts)),
                    spec=spec,
                    version=version,
                    section=s.number,
                    title=s.title,
                    path=s.path,
                    part=n,
                    n_parts=len(parts),
                    text="\n".join(part),
                )
            )
    return chunks
