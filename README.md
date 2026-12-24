# specrag

Citation-grounded question answering over 3GPP specifications (starting with TS 38.300, v j50 / Release 19).

## Status

| Step | What | Status |
|------|------|--------|
| 1 | Ingest: download spec, parse sections + tables, save chunks | Done |
| 2 | Search: embeddings + BM25, hybrid | Done |
| 3 | Test set + retrieval metrics | Done |
| 4 | LLM answers with citations | Done |
| 5 | Answer evaluation | Done |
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
.venv\Scripts\specrag ask 38.300 "How long does the UE keep a Successful PSCell report?" --version j50
.venv\Scripts\specrag eval 38.300 --version j50      # hit@k and MRR for each search method
.venv\Scripts\specrag eval-answers 38.300 --version j50   # asks the model every test question
.venv\Scripts\specrag judge 38.300 --version j50     # grades the saved answers (needs qwen2.5:7b)
.venv\Scripts\pytest -q
.venv\Scripts\ruff check .
```

`search` takes `--method bm25|vector|hybrid` (default hybrid) and `-k N`.

`ingest` downloads the spec from the public 3GPP archive (cached in `data/raw/`), splits it into
chunks and writes one JSON object per line. `data/` is git-ignored. Tests that need the real spec
skip themselves when it is absent.

## Step 1: what a chunk is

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

## Step 2: how search works

- **BM25** (`bm25.py`, written from scratch): keyword scoring. Good for exact terms such as
  `RRC_INACTIVE`. The tokenizer keeps `ng-ran` whole and also as `ng` and `ran`.
- **Embeddings** (`embed.py`): `BAAI/bge-small-en-v1.5` via sentence-transformers, 384 numbers per
  chunk, compared by cosine similarity. Good for paraphrases.
- **Hybrid** (`search.py`): the top 100 of each, merged with Reciprocal Rank Fusion
  (`1 / (60 + rank)` per list, summed).
- The saved vectors remember which chunks (ids and text) and which model they came from. Search
  refuses to run on a stale index instead of silently returning wrong text.

## Step 3: how well does search find the answer?

`specrag eval 38.300 --version j50` runs the 126 questions in `testset/38300-j50.jsonl` through each
method. Each question has the section(s) that answer it and a quote from that section, and a test
checks that every quote really is in the spec and in no other section. 74 questions use the spec's
own words (`keyword`), 52 are everyday-language paraphrases (`paraphrase`, sharing under 70% of
their content words with the answer). A section counts once, however many parts it was split into.

| Method | hit@1 | hit@5 | hit@10 | MRR@10 | paraphrase hit@10 |
|--------|-------|-------|--------|--------|-------------------|
| BM25 | 83/126 | 105/126 | 110/126 | 0.734 | 37/52 |
| Embeddings | 83/126 | 110/126 | 114/126 | 0.743 | 40/52 |
| Hybrid (RRF) | 85/126 | 109/126 | 116/126 | 0.766 | 43/52 |

hit@k = the right section is among the top k results. Settings: model `bge-small-en-v1.5`,
RRF constant 60, 100 candidates per method.

How to read it: on keyword questions BM25 is already near-perfect (73/74 at hit@3). The methods
differ on paraphrases, where hybrid finds the most (43/52 vs 37/52 for BM25 at hit@10). Even so,
no gap is statistically significant: on the questions only one method found, hybrid beat BM25 at
hit@10 by 7 to 1 (sign test p = 0.07), and every other pair is closer. BM25 and embeddings each
find about 15 questions the other misses at hit@1, which is why combining them is worth trying.
6 questions are missed by every method (q05, q23, q34, q103, q116, q124).

## Step 4: answers with citations

`specrag ask` retrieves the 5 best sections (hybrid search, one best part per section), gives them to a
local model through [Ollama](https://ollama.com) and prints the answer. The model is told to use only
those sources, to cite each claim as `[§9.2.5]`, and to reply `NOT FOUND IN THE PROVIDED SECTIONS`
when the sources do not contain the answer. Setup: install Ollama, then `ollama pull llama3.1:8b`.
Decoding is deterministic (`temperature 0`) and the context window is set explicitly to 8192 tokens,
because Ollama otherwise cuts off long prompts silently.

The `§` in the citation format avoids a clash with the spec's own reference brackets (`TS 38.331 [12]`).
After the answer, the retrieved sections are listed and the cited ones are starred. Warnings go to
stderr when the answer cites a section it was not given, or makes claims without citing anything.

What the citation check does and does not do: it compares the sections cited with the sections the
model was given. It cannot tell whether a cited section really supports the claim next to it.

## Step 5: how good are the answers?

`specrag eval-answers` asks `llama3.1:8b` all 126 test questions (5 sections each) and saves every
answer. A second run produced word-for-word identical answers on this machine.

**Where answers come from.** The report splits each question by whether the answer text was in what
the model was given:

| Given to the model | n | refused | cited the right section | cited only others |
|---|---|---|---|---|
| answer text present | 101 | 2 | **97** | 1 (+1 with no citation) |
| right section, wrong half of it | 8 | 4 | 3 | 1 |
| right section not retrieved | 17 | 12 | 0 | 5 |

The model never cited a section it was not given (0 of 126). Four of the six refusals despite a
retrieved section were correct behaviour: the long section's relevant half had not been sent. Section-level
hit@k from step 3 therefore overstates how often the answer text reaches the model.

**Hand labels.** I read all 126 answers against the reference sentence and the cited text
(`testset/labels-38300-j50-llama3.1-8b-k5.jsonl`): 97 correct, 6 partial, 4 wrong, 19 refused; 8
answers are not supported by the section they cite. "Cited the right section" is a generous measure:
100 answers pass it, but only 92 of those are fully correct and supported. Five of the eight
unsupported answers pass it, for example one that says "one tag" and cites a handover section that
never mentions tags.

**Automatic judges, measured against those labels** (`specrag judge`):

| Judge | Finds bad answers | Cost of that |
|---|---|---|
| `qwen2.5:7b` as correctness judge | 9 of 10 partial/wrong | calls 30 of 97 correct answers partial |
| `qwen2.5:7b` as support judge | 3 of 8 unsupported | 8 false alarms on 98 supported answers |
| word overlap: reference found in the answer | AUC 0.85 | no model, repeatable |
| word overlap: answer words not in its sources | AUC 0.80 | no model, repeatable |

When the LLM judge says "correct" it is right 64 times out of 65, but it is too strict to be used as
the grade, and "always supported" would agree with the labels 92% of the time, so its support verdicts
are not trusted. Only 10 answers are partial or wrong and 8 unsupported, so every number in this table
rests on very few examples. The hand labels are the reference; the overlap scores are the automatic
signal to compare configurations with, and a change that moves answers should be re-labelled by hand.

## Known limitations

- The embedding model reads at most 512 tokens. 12 of the 717 chunks are longer, so their last
  part is not reflected in their vector. `specrag index` lists them. Lowering `--max-words` is a
  candidate experiment.
- A long section is cut between paragraphs, which can fall in the middle of a list. A part may then
  start with list items whose introducing sentence is in the previous part. The `path` field gives
  the section context. Overlapping parts is a candidate experiment for step 6.
