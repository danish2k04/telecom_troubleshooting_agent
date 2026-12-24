# specrag

Citation-grounded question answering over 3GPP specifications (starting with TS 38.300, v j50 / Release 19).

## Status

| Step | What | Status |
|------|------|--------|
| 1 | Ingest: download spec, parse sections + tables, save chunks | Done |
| 2 | Search: embeddings + BM25, hybrid | Done (not yet measured; that is step 3) |
| 3 | Test set + retrieval metrics | Not started |
| 4 | LLM answers with citations | Not started |
| 5 | Answer evaluation | Not started |
| 6 | Experiments | Not started |
| 7 | API, UI, Docker, CI | Not started |
| 8 | README and demo | Not started |

## Quick start

```
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\specrag ingest 38.300 --version j50    # writes data/chunks/38300-j50.jsonl
.venv\Scripts\specrag index 38.300 --version j50     # embeds the chunks (once, ~30 s on CPU)
.venv\Scripts\specrag search 38.300 "how is paging done in RRC_INACTIVE?" --version j50
.venv\Scripts\pytest -q
.venv\Scripts\ruff check .
```

`search` takes `--method bm25|vector|hybrid` (default hybrid) and `-k N`.

`ingest` downloads the spec from the public 3GPP archive (cached in `data/raw/`), splits it into
chunks and writes one JSON object per line. `data/` is git-ignored. Tests that need the real spec
skip themselves when it is absent.

## What a chunk is (step 1)

One chunk is one section of the spec, or one part of it when the section is long (about 300 words
per part, split between paragraphs, never inside one). Fields: `id`, `spec`, `version`, `section`
(the clause to cite, e.g. `4.3.1.1`, or `A.1` for annexes), `title`, `path` (breadcrumb of parent
titles), `part`, `n_parts`, `text`.

For TS 38.300 j50 this gives 717 chunks from 615 sections. 134 of those sections are only headings
(their text is in their subsections), so they have no chunk of their own and appear only in the
`path` of their children.

### Text notation

- Tables become one line per row: `Header: value; Header: value`. A header that is an image in the
  spec is labelled `column N`. The text of an image is never guessed.
- `x^{n}` is a superscript and `x_{n}` a subscript. Equations are written the same way, for example
  `K_{offset}`.
- Nested bullets are indented by two spaces per level.
- Figures are images and contain no text. Only their captions appear.

### Left out on purpose

The cover page, table of contents and unnumbered Foreword; the "Change history" annex (one table
of 618 rows); figures (images). The parser raises an error instead of silently dropping text if it
meets a heading or table shape it does not understand.

## How search works (step 2)

- **BM25** (`bm25.py`, written from scratch): keyword scoring. Good for exact terms such as
  `RRC_INACTIVE`. The tokenizer keeps `ng-ran` whole and also as `ng` and `ran`.
- **Embeddings** (`embed.py`): `BAAI/bge-small-en-v1.5` via sentence-transformers, 384 numbers per
  chunk, compared by cosine similarity. Good for paraphrases.
- **Hybrid** (`search.py`): the top 50 of each, merged with Reciprocal Rank Fusion
  (`1 / (60 + rank)` per list, summed).
- The saved vectors remember which chunks and which model they came from. Search refuses to run
  on a stale index instead of silently returning wrong text.

### Known limitations

- The embedding model reads at most 512 tokens. 12 of the 717 chunks are longer, so their last
  part is not reflected in their vector. Lowering `--max-words` is a candidate experiment.
- Which method is best is not measured yet (step 3).

### Known limitation (chunking)

A long section is cut between paragraphs, which can fall in the middle of a list. A part may then
start with list items whose introducing sentence is in the previous part. The `path` field
gives the section context. Overlapping parts is a candidate experiment for step 6.
