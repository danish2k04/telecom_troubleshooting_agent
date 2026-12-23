"""Turn a 3GPP .docx specification into Chunks."""

import re
from collections.abc import Iterator
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from pathlib import Path

import docx
from lxml import etree

from specrag.chunk import Chunk, make_id, parent_section

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"  # Word XML namespace
VML = "{urn:schemas-microsoft-com:vml}"  # old-style pictures (some equations are stored so)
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
    merged: list[tuple[str | None, str]] = []
    for mark, text in _pieces(parent):
        if mark and merged and merged[-1][0] == mark:
            # Word often splits one subscript over several runs ("RRC-" + "target"): rejoin it
            merged[-1] = (mark, merged[-1][1] + text)
        else:
            merged.append((mark, text))
    for mark, text in merged:
        if mark:
            # keep surrounding spaces outside the braces: "N_{TA,offset} " not "N_{TA,offset }"
            core = text.strip()
            start = text.index(core)
            yield f"{text[:start]}{mark}{{{core}}}{text[start + len(core):]}"
        else:
            yield text


def _pieces(parent) -> Iterator[tuple[str | None, str]]:
    """Pieces of a paragraph in order, as (mark, text); mark is '^', '_' or None."""
    for child in parent:
        if child.tag == W + "r":
            text = "".join(_run_text(child))
            # Superscript/subscript formatting carries meaning (2^µ is not 2µ), so keep it
            # visible. Whitespace-only runs are skipped: the spec has subscripted spaces.
            align = child.find(f"{W}rPr/{W}vertAlign")
            mark = {"superscript": "^", "subscript": "_"}.get(
                align.get(W + "val") if align is not None else None
            )
            yield (mark if text.strip() else None), text
        elif child.tag == M + "oMath":
            yield None, _math_text(child)
        elif child.tag == M + "oMathPara":  # a display equation wraps one or more <m:oMath>
            for math in child.iter(M + "oMath"):
                yield None, _math_text(math)
        elif child.tag in RUN_WRAPPERS:
            yield from _pieces(child)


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
        elif item.tag == W + "pict":
            yield from _picture_equations(item)


def _picture_equations(pict) -> Iterator[str]:
    """Equations stored as old-style VML pictures carry their source in an `equationxml`
    attribute (a small embedded Word-2003 XML document). Read it, so the symbol is not lost.
    Pictures without equation source add nothing, like any other figure."""
    for shape in pict.iter(VML + "shape"):
        source = shape.get("equationxml")
        if source is None:
            continue
        # recover=True: the embedded document uses namespace prefixes a strict parser rejects
        root = etree.fromstring(source.encode("utf-8"), etree.XMLParser(recover=True))
        maths = [] if root is None else [_math_text(m) for m in root.iter(M + "oMath")]
        # Never lose an equation silently: if nothing could be read, leave a visible marker.
        yield "".join(maths) if any(maths) else "[equation]"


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
LIST_INDENT = {"B2": "  ", "B3": "    "}  # bullet levels B1 > B2 > B3 become indentation


@dataclass
class Section:
    """One numbered heading and the text lines that follow it, before the next heading."""

    number: str
    title: str
    path: str  # breadcrumb of ancestors, e.g. "4 Overall ... > 4.3 Network Interfaces"
    lines: list[str] = field(default_factory=list)
    # Indexes of lines that are bold mini-headings: they must stay with the line after them
    keep_with_next: set[int] = field(default_factory=set)


def _label(number: str, title: str) -> str:
    # Annex "A" is shown as "Annex A ..." so the breadcrumb reads naturally.
    return f"Annex {number} {title}" if number.isalpha() else f"{number} {title}"


def _cell_text(tc) -> str:
    """Text of a table cell: its paragraphs on one line, whitespace collapsed.

    In a cell with several paragraphs, a paragraph that is only "-" is dropped: the spec has
    a stray one after a NOTE (5.6.2). A cell that is just "-" is a real value and stays.
    """
    texts = [" ".join(paragraph_text(p).split()) for p in tc.findall(W + "p")]
    texts = [t for t in texts if t]
    if len(texts) > 1:
        texts = [t for t in texts if t != "-"]
    return " ".join(texts)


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
    # Shapes this code does not handle must fail loudly, never lose or shift text silently.
    for cells in rows:
        for tc in cells:
            if tc.find(W + "tbl") is not None:
                raise ValueError("Nested tables are not supported")
            if tc.find(f"{W}tcPr/{W}vMerge") is not None:
                raise ValueError("Vertically merged table cells are not supported")
            if len(cells) > 1 and tc.find(f"{W}tcPr/{W}gridSpan") is not None:
                raise ValueError("A merged cell inside a multi-cell table row is not supported")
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


MINI_HEADING_MAX_WORDS = 15


def _is_mini_heading(p, text: str) -> bool:
    """A short, entirely bold paragraph: the spec's way of writing an unnumbered sub-heading
    (e.g. "Detection mechanism") without using a heading style. The spec has 18 of them."""
    if not text or len(text.split()) > MINI_HEADING_MAX_WORDS:
        return False
    runs = [r for r in p.findall(W + "r") if "".join(_run_text(r)).strip()]

    def bold(run) -> bool:
        b = run.find(f"{W}rPr/{W}b")
        return b is not None and b.get(W + "val") not in ("0", "false")

    return bool(runs) and all(bold(r) for r in runs)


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
            if heading is None:
                if sections:  # inside the body, a heading we cannot read would lose its text
                    raise ValueError(f"Heading without a readable section number: {text!r}")
                current = None  # before the first section: the unnumbered Foreword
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
            # Indent nested bullets: B2 under B1 is the only thing telling "RRC_IDLE: PLMN
            # selection" and "RRC_INACTIVE: PLMN selection" apart.
            if style == "Normal" and _is_mini_heading(el, text):
                current.keep_with_next.add(len(current.lines))
            current.lines.append(LIST_INDENT.get(style, "") + text)

    return sections


MAX_WORDS = 300  # target size of a chunk; search models read only ~256-512 tokens
MIN_TAIL_WORDS = 50  # a shorter last piece is merged into the piece before it


def _words(line: str) -> int:
    return len(line.split())


def _blocks(lines: list[str], keep_with_next: AbstractSet[int] = frozenset()) -> list[list[str]]:
    """Group lines that must stay together: a lead-in ending in ':' or a bold mini-heading
    goes with what follows it, and a NOTE goes with the line it comments on. A split never
    separates a block."""
    blocks: list[list[str]] = []
    for i, line in enumerate(lines):
        follows_lead_in = i > 0 and (lines[i - 1].endswith(":") or (i - 1) in keep_with_next)
        is_note = line.lstrip().startswith("NOTE")
        if blocks and (follows_lead_in or is_note):
            blocks[-1].append(line)
        else:
            blocks.append([line])
    return blocks


def split_lines(
    lines: list[str],
    max_words: int = MAX_WORDS,
    keep_with_next: AbstractSet[int] = frozenset(),
) -> list[list[str]]:
    """Group lines into parts of at most max_words words, never cutting inside a line.

    Blocks (see _blocks) are kept whole. A single block longer than max_words stays whole in
    a part of its own. A last part with fewer than MIN_TAIL_WORDS words is merged into the
    part before it.
    """
    parts: list[list[str]] = []
    size = 0
    for block in _blocks(lines, keep_with_next):
        n = sum(_words(line) for line in block)
        if parts and size + n <= max_words:
            parts[-1].extend(block)
            size += n
        else:
            parts.append(list(block))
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
        parts = split_lines(s.lines, max_words, s.keep_with_next)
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
