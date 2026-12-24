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
| 6 | Experiments + adversarial review | Done (nothing beat the baseline; held-out set added) |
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
.venv\Scripts\specrag eval-answers 38.300 --version j50 --whole-sections   # experiment A (below)
.venv\Scripts\specrag eval 38.300 --version j50 --testset testset\heldout-38300-j50.jsonl   # 40 fresh questions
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

## Step 6: experiments

Rules: change one thing, keep everything else, compare with the step-5 baseline (hybrid search, k=5,
one best part per section, `llama3.1:8b`, 126 questions, hand labels 97 correct / 6 partial / 4 wrong
/ 19 refused). The problems were found by reading this same test set, so gains are likely a little
optimistic. Differences of a few questions are noise at n=126.

### A: give the model every part of a long section (`--whole-sections`)

Why: in 8 questions the right section was retrieved but the model was sent the wrong half of it.
How: a retrieved section that was split into parts is sent with all its parts, as long as all
sources together stay under 3000 words (the 8192-token window is not exceeded; sections that do not
fit keep their best part). Same retrieved sections for all 126 questions; only the text changed.

| | Baseline | Whole sections |
|---|---|---|
| answer text was in the prompt | 101 | 107 |
| right section, wrong half sent | 8 | 2 |
| hand-labelled correct / partial / wrong / refused | 97 / 6 / 4 / 19 | 98 / 8 / 6 / 14 |

Result: it does what it was built for (q42, q63, q101 were refused before and are now answered
correctly), but it is **not a clear improvement overall**. 56 of 126 answers changed in wording, and
the model reacted to the longer prompts in other ways: it refused less (q07 is also now answered, and
correctly), and 3 of the questions it
no longer refused are now answered wrongly (q26, q44, q80); q84 went from correct to wrong; q37
and q88 lost the key detail; q46 now cites a section that does not contain its sentence; q102's
citation format broke. I re-read all 56 changed answers against the reference sentences; support
(does the cited text say it) was only re-checked for the ones named here. Verdict: not adopted;
`--whole-sections` stays as an option. A smaller variant (expand only the top-ranked section) was
not tried.

### B: smaller chunks (`ingest --max-words 200` and `150`, default 300)

Why: 12 chunks were longer than the embedding model's 512-token limit. Each size got its own data
folder and was re-indexed; only search was measured (the answer model was not re-run, because
search did not improve).

| Max words | chunks | over the model limit | hybrid hit@1 | hit@5 | hit@10 | MRR@10 |
|---|---|---|---|---|---|---|
| 300 (baseline) | 717 | 12 | 85 | 109 | 116 | 0.766 |
| 200 | 934 | 1 | 86 | 112 | 115 | 0.766 |
| 150 | 1134 | 1 | 87 | 110 | 114 | 0.770 |

Result: no measurable effect at n=126. Between two sizes, 1 to 7 questions flip in or out of the top
k (7 at most, at hit@1 for 200 vs 150) and the sign test never gets below p = 0.25. Fixing the
over-limit chunks did not help, so that cut-off was probably not what was hurting search, though
this test set is too small to rule out a small effect. Answer quality was not measured for B. Not
adopted.

### C: how many sections to give the model (`-k` 3, 5, 8)

Same questions, same everything else; every answer was compared with the baseline and every answer
whose outcome changed was re-read against the reference sentence (answers whose wording changed
but whose outcome did not were only scanned for lost detail).

| Setting | correct | partial | wrong | refused | bad among answered |
|---|---|---|---|---|---|
| k=3 | 92 | 7 | 7 | 20 | 14/106 = 13% |
| **k=5 (baseline)** | 97 | 6 | 4 | 19 | 10/107 = 9% |
| k=8 | 97 | 10 | 8 | 11 | 18/115 = 16% |
| A: whole sections, k=5 | 98 | 8 | 6 | 14 | 14/112 = 13% |

"Bad among answered" = (partial + wrong) / (correct + partial + wrong). It is only a rough guide:
refusing more shrinks both the top and the bottom of the ratio, and it counts a partial answer the
same as a wrong one. Against k=5 the differences are not significant (exact Fisher test: k=3
p = 0.40, k=8 p = 0.22, A p = 0.52).

What the answers show. At k=8 the model refuses 8 fewer questions. It gets 4 of them right (q07,
q44, q118, q112; q07 cites a section it was not given), but 5 answers become wrong (q18, q23, q26,
q70, q80), q36 becomes partial, q37 loses its key detail, and q102 and q113 turn into refusals
(q124, wrong before, also becomes a refusal). So wrong goes from 4 to 8 and correct stays at 97.
Four answers both answer and say "not found" (baseline: 2). At k=3 the model loses q120 because the
right section is no longer in the top 3, but q18 and q84 become wrong and q117 a refusal even though
the right section was given, and q113 turns into a refusal; so some of the loss is the model, not
retrieval. Reading: giving the model more text mainly moves it from refusing to answering, and part
of what it then answers is wrong. Whether that is worse depends on how much a wrong answer costs
compared with a refusal; for a spec assistant I would count it as worse, but that is a judgement,
not a measurement. k=5 stays the default because nothing else was shown to be better.

### What step 6 shows so far

No setting could be told apart from the baseline at n=126. The only visible pattern is that the
model's behaviour (answer vs refuse) changes whenever it is given more text: it answers more, and
some of those new answers are wrong. Not tried: RRF constant and candidate pool (search only),
prompt wording, overlapping parts, other answer models.

### Adversarial review and a held-out test set

Four independent reviewers (separate Claude agents, read-only on the project) attacked step 6: one
audited the write-up, one looked for search improvements, one for prompt improvements, one wrote
40 fresh questions. I checked their claims against the data before using them.

**Held-out questions** (`testset/heldout-38300-j50.jsonl`, run with `specrag eval ... --testset`).
40 questions (20 keyword, 20 paraphrase) on sections none of the 126 main questions use, nothing
tuned on them. Tests check every quote against the spec and that no section is shared. They were
written to be hard, so part of the gap below is difficulty and not only overfitting.

| Hybrid search | main set (126) | held-out (40) |
|---|---|---|
| hit@1 / hit@5 / hit@10 | 85 / 109 / 116 (67% / 87% / 92%) | 24 / 30 / 33 (60% / 75% / 82%) |
| MRR@10 | 0.766 | 0.678 |
| keyword hit@10 | 73/74 | 20/20 |
| paraphrase hit@10 | 43/52 (83%) | 13/20 (65%) |

Keyword questions are solved; paraphrases are the weakness, and the main set probably flatters us.
With the answer text in the prompt, the model got 27 of 30 held-out questions right (hand-labelled;
2 partial, 1 refused although the text was there); 10 of 40 never got the answer text (main set: 25
of 126). Search is the weaker half.

**Search improvements tried by the reviewer** (ten variants, one change each, 126 questions, exact
sign tests): ancestor titles in the BM25 or embedded text, repeated title, BM25 `k1`/`b`, RRF
constant 20, query stopword removal, plural stemming, removing the embedding query prefix. None
was significant on any of hit@1, 5, 10. The best, plural stemming plus stopword removal (a
combination picked after seeing results), reached p = 0.062 at hit@5 and its gain sat in one half
of an even/odd split. I re-ran it on the held-out questions: hit@1 24 → 22, MRR 0.678 → 0.648,
so it **did not generalise and was not adopted**. Removing the query prefix hurt (hit@10 116 → 112),
so the prefix stays. The reviewer found the main cause of misses to be vocabulary mismatch
("phone" and "base station" in the question, "UE" and "gNB" in the spec), which tweaks to BM25 cannot
fix; a synonym glossary or a reranker might, but a glossary built from these questions would be
overfit and no reranker model was available offline.

**Prompt changes tried by the reviewer** (four variants, one change each, same retrieval, hand-
checked): require a verbatim quote (`quote`), cite the heading above the text, "answer only what is
asked", and "never mix an answer and the refusal phrase". Each moved 2 to 5 of 126 answers, within
noise. `quote` gave fewer wrong answers (94 correct / 6 partial / 2 wrong / 24 refused) but also
3 fewer correct and 5 more refusals. On the 40 held-out questions it did not win either: current
prompt 27 / 2 / 1 / 10, `quote` 26 / 2 / 1 / 11 (it lost one answer it refused although the text was
present). Looser prompts ("answer only what is asked") made the model refuse less and answer wrongly
more, matching experiment C. **No prompt change was adopted.**

**Problems found in the main test set** (verified; the set was not changed, because editing it would
invalidate every earlier number): q35 asks for the preamble lengths but its evidence only gives the
count; q09's evidence is one item of a six-item list; q70 lists section 3.2 as a second answer though
only 4.1 contains the sentence; q84 and q88 list several sections where each quote matches only one,
which makes hit@k easier; q101, q93 and q92 have gold sections of 2000+ words, so "right section" is
a weak test for them. Treat the main-set numbers as slightly generous.

**Result of the review:** no change to the search or the prompt was shown to help, and the written
claims were corrected where the reviewer found them wrong. What improved is the evaluation: there
is now a held-out set, and the results above say which numbers to trust. Next ideas, not tried:
a reranker, a glossary built independently of the test questions, and answer-model comparisons.

## Known limitations

- The embedding model reads at most 512 tokens. 12 of the 717 chunks are longer, so their last
  part is not reflected in their vector. `specrag index` lists them. Lowering `--max-words` fixes
  this (experiment B) but did not change the search scores.
- A long section is cut between paragraphs, which can fall in the middle of a list. A part may then
  start with list items whose introducing sentence is in the previous part. The `path` field gives
  the section context. Overlapping parts was not tried.
- The model tends to refuse less, and sometimes answer wrongly, when it is given more text
  (experiments A and C), but the differences are not statistically significant.
- The main test set has a few flawed questions (listed under "Adversarial review") and was used to
  find these problems, so its numbers are optimistic, and with 126 questions a
  difference of a few answers is noise. Hand labels are one person's judgement, made knowing which
  answers were variants.
