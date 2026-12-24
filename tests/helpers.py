"""Shared test helpers: a synthetic spec .docx, the real-spec switch and a fake embedding model."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

from specrag.chunk import Chunk, chunks_path, write_jsonl
from specrag.embed import MODEL_NAME, save_vectors
from specrag.search import fingerprint, index_file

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


REAL_DOCX = Path(__file__).parents[1] / "data" / "raw" / "38300-j50.docx"


needs_real_spec = pytest.mark.skipif(not REAL_DOCX.exists(), reason="spec not downloaded")


# ---------- a tiny corpus with a fake model ----------

TOPICS = ("handover", "paging", "random")  # the fake model's three "meanings"


class FakeModel:
    def __init__(self):
        self.calls = 0

    def encode(self, texts, **kwargs):
        self.calls += 1
        single = isinstance(texts, str)
        rows = []
        for text in [texts] if single else texts:
            v = np.array([text.lower().count(t) for t in TOPICS], dtype=np.float64) + 0.01
            rows.append(v / np.linalg.norm(v))
        return rows[0] if single else np.array(rows)


def make_chunk(n: int, title: str, text: str) -> Chunk:
    return Chunk(f"38.300@j50#{n}", "38.300", "j50", str(n), title, title, 1, 1, text)


CHUNKS = [
    make_chunk(1, "Mobility", "A handover moves the UE to another cell. handover handover"),
    make_chunk(2, "Paging", "The network pages the UE with paging messages. RRC_INACTIVE"),
    make_chunk(3, "Access", "random access preamble. random access response"),
]


# ---------- loading from disk ----------


def write_data(data_dir: Path, model_name: str = MODEL_NAME, ids=None, indexed=CHUNKS):
    """Write chunks, plus an index built from `indexed` (the same chunks unless told otherwise)."""
    write_jsonl(CHUNKS, chunks_path(data_dir, "38.300", "j50"))
    save_vectors(
        index_file(data_dir, "38.300", "j50"),
        ids or [c.id for c in indexed],
        np.zeros((len(indexed), 3), dtype=np.float32),
        model_name,
        fingerprint(indexed),
    )


class FakeOllama:
    """A tiny local web server that answers like Ollama (or misbehaves on purpose)."""

    def __init__(self):
        self.status = 200
        self.body = json.dumps({"message": {"role": "assistant", "content": "  An answer [§9.2.5]. "}})
        self.delay = 0.0
        self.responder = None  # optional: a function (request payload) -> reply text
        self.requests = []  # (path, parsed JSON body)
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                size = int(self.headers["Content-Length"])
                payload = json.loads(self.rfile.read(size))
                fake.requests.append((self.path, payload))
                time.sleep(fake.delay)
                body = fake.body
                if fake.responder is not None:
                    reply = {"message": {"role": "assistant", "content": fake.responder(payload)}}
                    body = json.dumps(reply)
                self.send_response(fake.status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body.encode("utf-8"))

            def log_message(self, *args):  # keep the test output quiet
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def stop(self):
        self.server.shutdown()
        self.server.server_close()
