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
| 6 | Experiments + adversarial review | Done (nothing beat the baseline, including two other embedding models; held-out set added) |
| 7 | API, web page, Docker, CI | Done; the Docker image was built and run locally and CI passes on GitHub; speed measured (see Step 7) |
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
.venv\Scripts\specrag latency 38.300 --version j50   # seconds per search and per answer (needs Ollama)
.venv\Scripts\specrag index 38.300 --version j50 --embedding-model BAAI/bge-base-en-v1.5 --data-dir data\exp-bge-base   # experiment D (copy data\chunks there first)
.venv\Scripts\pytest -q
.venv\Scripts\ruff check .
```

Run these from the project folder. `ask`, `eval-answers`, `judge` and `latency` (with answers) need
Ollama running and the models pulled (`ollama pull llama3.1:8b`; `qwen2.5:7b` for `judge`), see Step 4.
Commands that load the embedding model print a harmless "unauthenticated requests to the HF Hub"
warning, and `index` prints a note about chunks over the model's token limit (see Known limitations).
The last `index` line is experiment D and writes to its own folder, not to `data/`.

`search` takes `--method bm25|vector|hybrid` (default hybrid) and `-k N`. `serve` starts the HTTP
API (Step 7; `pip install -e ".[api]"` first, which `.[dev]` already includes).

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
  chunk, compared by cosine similarity. Good for paraphrases. (Two other models were compared in
  Step 6, experiment D; the default stayed.)
- **Hybrid** (`search.py`): the top 100 of each, merged with Reciprocal Rank Fusion
  (`1 / (60 + rank)` per list, summed).
- The saved vectors remember which chunks (ids and text) and which model they came from. Search
  refuses to run on a stale index instead of silently returning wrong text.

## Step 3: how well does search find the answer?

`specrag eval 38.300 --version j50` runs the 126 questions in `testset/38300-j50.jsonl` through each
method. Each question has the section(s) that answer it and a quote from that section, and a test
checks that every quote really is in the spec and in no other section. 74 questions are labelled
`keyword` and 52 `paraphrase`. The split is by word overlap, not by who would ask the question: a
question is a paraphrase when it shares under 70% of its content words with the gold section, and
that 70% cut was chosen after looking at the first 99 questions. All questions were written by
reading the gold passage, so the keyword scores are an upper bound that mostly tests word
matching; the paraphrase scores are the more honest retrieval figure. A section counts once,
however many parts it was split into.

| Method | hit@1 | hit@5 | hit@10 | MRR@10 | paraphrase hit@10 |
|--------|-------|-------|--------|--------|-------------------|
| BM25 | 83/126 | 105/126 | 110/126 | 0.734 | 37/52 |
| Embeddings | 83/126 | 110/126 | 114/126 | 0.743 | 40/52 |
| Hybrid (RRF) | 85/126 | 109/126 | 116/126 | 0.766 | 43/52 |

hit@k = the right section is among the top k results. Settings: model `bge-small-en-v1.5`,
RRF constant 60, 100 candidates per method.

How to read it: on keyword questions BM25 is already near-perfect (73/74 at hit@3). The methods
differ on paraphrases, where hybrid finds the most (43/52 vs 37/52 for BM25 at hit@10). Only one
comparison between methods reaches p < 0.05: hybrid beat BM25 at hit@3 by 9 questions to 1 (exact
sign test on the questions where they differ, p = 0.02, not adjusted for the many comparisons made).
At hit@10 the same comparison is 7 to 1 (p = 0.07), and every other pair of methods and cutoffs has
p of 0.22 or more. So hybrid is at least as good as either part and never clearly worse, but it is
not proven better. BM25 and embeddings each find about 15 questions the other misses at hit@1,
which is why combining them is worth trying. 6 questions are missed by every method (q05, q23,
q34, q103, q116, q124).

How precise are these numbers? With 126 questions, hybrid hit@5 is 87% with a 95% interval (Wilson)
of 79% to 91%, hit@10 is 92% (86% to 96%), and paraphrase hit@10 is 83% (70% to 91%). A difference
of a few questions between two settings is inside that noise, and "not significant" in this README
means "cannot tell", not "equal".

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
hit@k from step 3 therefore overstates how often the answer text reaches the model. (The table
counts 18 refusals; the labels below count 19, because the model answered q60 and also wrote the
refusal phrase, and the label calls that a refusal.)

**Labels.** Claude (the AI assistant that helped build this project) read all 126 answers against
the reference sentence and the cited text and wrote the labels
(`testset/labels-38300-j50-llama3.1-8b-k5.jsonl`): 97 correct, 6 partial, 4 wrong, 19 refused; 8
answers are not supported by the section they cite. This is one labeller, not blind (it knew which
run each answer came from), and nobody else has re-labelled them. A few labels are debatable, for
example q113 is "correct" although its cited section never mentions the fact (the model was right
by luck; its label says so). Only these k=5
labels are saved as a file. The experiments below (A, C and the held-out answers) were labelled the
same way, but those labels were not saved, so those tables cannot be re-checked from this
repository. "Cited the right section" is a generous measure:
100 answers pass it, but only 92 of those are fully correct and supported. Five of the eight
unsupported answers pass it, for example one that says "one tag" and cites a handover section that
never mentions tags.

**Automatic judges, measured against those labels** (`specrag judge`):

| Judge | Finds bad answers | Cost of that |
|---|---|---|
| `qwen2.5:7b` as correctness judge | 9 of 10 partial/wrong | calls 33 of 97 correct answers not correct (30 partial, 3 wrong) |
| `qwen2.5:7b` as support judge | 3 of 8 unsupported | 8 false alarms on 98 supported answers |
| word overlap: reference found in the answer | AUC 0.85 | no model, repeatable |
| word overlap: answer words not in its sources | AUC 0.80 | no model, repeatable |

When the LLM judge says "correct" it is right 64 times out of 65, but it is too strict to be used as
the grade, and "always supported" would agree with the labels 92% of the time, so its support verdicts
are not trusted. Only 10 answers are partial or wrong and 8 unsupported, so every number in this table
rests on very few examples. The overlap score also compares the answer with the same reference
sentence the labeller used, and 51 of the 97 correct answers contain that sentence word for word,
so treat it as "consistent with the labels", not as a validated metric. The labels are the reference; the overlap scores are the
automatic signal to compare configurations with, and a change that moves answers should be
re-labelled.

## Step 6: experiments

Rules: change one thing, keep everything else, compare with the step-5 baseline (hybrid search, k=5,
one best part per section, `llama3.1:8b`, 126 questions, labels 97 correct / 6 partial / 4 wrong
/ 19 refused). The problems were found by reading this same test set, so gains are likely a little
optimistic. Differences of a few questions are noise at n=126, and a study this size can only
detect large differences: "no significant difference" below means "cannot tell".

### A: give the model every part of a long section (`--whole-sections`)

Why: in 8 questions the right section was retrieved but the model was sent the wrong half of it.
How: a retrieved section that was split into parts is sent with all its parts, as long as all
sources together stay under 3000 words (the 8192-token window is not exceeded; sections that do not
fit keep their best part). Same retrieved sections for all 126 questions; only the text changed.

| | Baseline | Whole sections |
|---|---|---|
| answer text was in the prompt | 101 | 107 |
| right section, wrong half sent | 8 | 2 |
| labelled correct / partial / wrong / refused | 97 / 6 / 4 / 19 | 98 / 8 / 6 / 14 |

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
p = 0.40, k=8 p = 0.22, A p = 0.52). That test treats the three runs as different groups of
questions, but they are the same 126 questions, so a paired test would be the right one. I could not
redo it that way because the labels for these runs were not saved. The 95% intervals for "bad among
answered" overlap heavily (k=5: 5% to 16%, k=8: 10% to 23%), so "the model answers wrongly more
often with more text" is a suggestion, not a finding.

What the answers show. At k=8 the model refuses 8 fewer questions. It gets 4 of them right (q07,
q44, q118, q112; q07 cites a section it was not given), but 5 answers become wrong (q18, q23, q26,
q70, q80), q36 becomes partial, q37 loses its key detail, and q102 and q113 turn into refusals
(q124, wrong before, also becomes a refusal). So wrong goes from 4 to 8 and correct stays at 97.
Four answers both answer and say "not found" (baseline: 2). At k=3 the model loses q120 and q113
because the right section is no longer in the top 3, but q18 and q84 become wrong and q117 a refusal
even though the right section was given; so some of the loss is the model, not retrieval. Reading: giving the model more text mainly moves it from refusing to answering, and part
of what it then answers is wrong. Whether that is worse depends on how much a wrong answer costs
compared with a refusal; for a spec assistant I would count it as worse, but that is a judgement,
not a measurement. k=5 stays the default because nothing else was shown to be better.

### D: another embedding model (`index --embedding-model`)

Same 717 chunks, same questions, only the model that makes the vectors changes. Each model has its
own data folder (`data/exp-bge-base`, `data/exp-minilm`) and the index file records which model made
it, so `search` and `eval` use the right one by themselves. I picked the two models before looking
at any result:

- `BAAI/bge-base-en-v1.5`: the bigger sibling of the default (768 numbers per chunk instead of 384,
  same 512-token limit, same question hint). Indexing took about 3 minutes on the CPU.
- `sentence-transformers/all-MiniLM-L6-v2`: a different, smaller family, no question hint, and a
  limit of **256 tokens**. 399 of the 717 chunks are longer than that, so for most chunks the model
  never sees the end (the default model has 12 chunks over its own 512-token limit). Indexing took
  30 seconds.

Hit counts out of 126 (main set) and 40 (held-out set), at hit@1 / hit@5 / hit@10:

| Search | Embedding model | main set | MRR@10 | held-out | MRR@10 |
|---|---|---|---|---|---|
| vector only | bge-small (default) | 83 / 110 / 114 | 0.743 | 25 / 29 / 33 | 0.668 |
| vector only | bge-base | 73 / 109 / 112 | 0.699 | 23 / 31 / 33 | 0.643 |
| vector only | MiniLM-L6 | 72 / 100 / 110 | 0.668 | 21 / 26 / 28 | 0.577 |
| hybrid | bge-small (default) | 85 / 109 / 116 | 0.766 | 24 / 30 / 33 | 0.678 |
| hybrid | bge-base | 84 / 111 / 115 | 0.763 | 23 / 32 / 32 | 0.672 |
| hybrid | MiniLM-L6 | 83 / 111 / 114 | 0.749 | 24 / 31 / 32 | 0.662 |

Paraphrase questions at hit@10 with hybrid search: 43 / 42 / 41 of 52 (main set) and 13 / 12 / 12 of
20 (held-out), for the default, bge-base and MiniLM.

What it shows:

- **Neither model beat the default, so it stays.** With hybrid search, which is what the system
  uses, no difference is significant: every exact sign test against the default has p of 0.50 or
  more, on both question sets. That means "cannot tell" for the bigger model, not "equal".
- With vector search alone the default looks better. On the main set MiniLM lost 11 questions and
  won 1 at hit@5 (p = 0.01), and both other models lost more questions than they won at hit@1
  (bge-base 6 won / 16 lost, p = 0.05; MiniLM 7 / 18, p = 0.04). I ran 12 such tests on the main
  set and did not adjust for that; with a Bonferroni correction (a p-value must be below 0.05/12,
  about 0.004) none of them would count, so read these as suggestive. On the held-out set MiniLM is
  again lower with vector search (hit@10: 0 won / 5 lost, p = 0.06) while bge-base is about level;
  none of its differences reach p < 0.05.
- MiniLM's result may partly reflect the truncation rather than the model: it only reads the first
  256 tokens of most chunks. I did not test this with shorter chunks.
- BM25 hides the differences: in hybrid search it finds most of what a weaker embedding misses.
- This compares retrieval only. I did not re-run the answers with another embedding model.

### What step 6 shows so far

No setting beat the baseline at n=126. With hybrid search (the default) none could be told apart
from it; only the weaker vector-only searches with other embedding models looked worse. The only
visible pattern is that the model's behaviour (answer vs refuse) changes whenever it is given more
text: it answers more, and some of those new answers are wrong. Not tried by me: candidate pool
size, overlapping parts, other answer models. The reviewers below tried an RRF constant of 20 and
four prompt variants.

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
With the answer text in the prompt, the model got 27 of 30 held-out questions right (labelled by Claude, not saved as a file;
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

**Prompt changes tried by the reviewer** (four variants, one change each, same retrieval,
checked by reading the answers): require a verbatim quote (`quote`), cite the heading above the text, "answer only what is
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

### A second review, after step 7

Five more read-only reviewers (separate Claude agents) attacked the finished project from different
sides: the code and API (bad inputs, security), the test suite, the README's numbers, the
evaluation method, and a fresh user following the Quick start. I reproduced each finding before
fixing it.

- **Bugs fixed:** a lone surrogate character or `"k": NaN` caused a `500`; one slow `/ask` blocked
  `/health`; a refusal that still cited sections hid its text; oddly written citations such as
  `[§9.2.5 or §6.5]` were silently dropped; `--port 70000` crashed with a traceback. The Docker and
  CI files got a pinned torch version, a local-only port, `permissions: contents: read` and a
  timeout. The new citation rules change none of the 586 saved answers, so no number moved.
- **README corrected:** a wrongly stated "no significant gap" (hybrid beats BM25 at hit@3), a q113
  misattribution, a stale test count, and wording that said more than the data shows. Confidence
  intervals, the way the questions were written, and who made the labels are now stated.
- **Test suite:** a reviewer planted 108 small bugs in a copy of the code by hand; 17 were not
  caught by any test, and the reviewer counted 13 of those as real gaps (for example
  `--whole-sections` on `ask` was never tested, and the latency table could report the mean as the
  median). I wrote tests for them and re-ran 22 planted bugs, 15 of the 17 that had survived plus
  7 for my own fixes; every one is now caught. Two survivors were not retested: removing the lock
  (concurrency is not covered by these tests) and a citation-stripping call in one overlap score.
  The reviewer's claim that a trailing slash in the Ollama address was untested was right in
  effect: the fake server hides that mistake, so the test now checks the address the client builds.
- **Fresh user:** following the Quick start from scratch reproduced the chunks and the index
  exactly.

Not changed: there is no `Host` check or API key (the service is documented as local-only), and
CI cannot run the 25 tests that need the real spec.

## Step 7: API, Docker and CI

### API

`specrag serve 38.300 --version j50` starts a web service (FastAPI + uvicorn, install with
`pip install -e ".[api]"`) on `http://127.0.0.1:8000`, the same code as the command line behind
three endpoints. Interactive docs are at `/docs` (FastAPI loads that page's own files from a public
CDN, so it stays blank without internet; the main page at `/` loads nothing external).

| Endpoint | Body | Returns |
|---|---|---|
| `GET /health` | none | spec, version and number of chunks loaded |
| `POST /search` | `{"question": "...", "k": 5, "method": "hybrid"}` | the best sections with their text and score |
| `POST /ask` | `{"question": "...", "k": 5}` | the answer, `refused`, the sections it `cited`, `warnings`, and the sources (each marked cited or not) |

```
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" ^
     -d "{\"question\": \"How long does the UE keep a Successful PSCell report?\"}"
```

Errors: an empty or word-less question, `k` out of range (1 to 20 for search, 1 to 10 for ask, so
the sources fit the model's window) or a question over 2000 characters gives `422`, and the reply
names the problem without repeating the input; the model server being down or failing gives `502`
with the reason. Search and answer requests are handled one at a time, because the local model
answers one at a time anyway. `/health` and the page answer immediately even while a long answer is
running. **There is no login:** by default the service listens on `127.0.0.1` (this machine only).
Do not publish it to a network without putting authentication in front of it, because anyone who
can reach `/ask` can use your GPU. There is no check of the `Host` header and no limit on the size
of a request body.

Checked with tests (`tests/test_api.py`, using a fake model server) and by hand against the real
index and Ollama: `/ask` returned the right answer with its section marked as cited, and `502` when
the model server was not running. A reviewer's attack found three bugs that are now fixed and
tested: a question with a lone surrogate character, or `"k": NaN`, caused a `500` (the error reply
could not encode the input it echoed); and one slow `/ask` made `/health` time out. With one 24-second
`/ask` running and 60 searches waiting, `/health` and the page answered in about 15 ms.

### Web page

Open **http://127.0.0.1:8000/** while `specrag serve` is running (nothing to install: the page is
one HTML file plus its fonts, served by the API). It is built for reading specifications, not as a
chat window:

- **Header:** the active specification (read from `/health`, for example `3GPP TS 38.300 j50`), a
  theme toggle, and settings (theme: system, dark or light; text size). The theme is dark by
  default. Choices are remembered in the browser.
- **Question box:** type a question and press **Ask** (or Ctrl+Enter), or **Search only** to see the
  matching sections without calling the model. The number of sections sits in the same bar.
  Example questions are listed under it.
- **Answer (left):** written in IBM Plex Sans. Each citation is a small `§15.5.2.8` marker; click it
  and the section opens, scrolls into view and is highlighted. A marker for a section the model was
  not given is dashed and amber. Under the answer: model, time, number of sections cited, number
  retrieved.
- **Retrieved sections (right, below the answer on narrow screens):** one row per section with its
  number, title, relevance score and whether the answer cited it (a green bar and "cited"). Click a
  row to open or close its full text. A section the answer cites starts open.
- **While waiting:** skeleton placeholders and a running timer. A refusal, a warning and an error
  each get their own note; a refusal that still cites sections shows its text with a warning.

Fonts: Inter (interface), IBM Plex Sans (answer and specification text) and IBM Plex Mono (section
numbers and scores). The Latin subsets are in `src/specrag/static/fonts/` under the SIL Open Font
License (`LICENSES.txt` has the texts) and are served by the same server, so the page still loads
nothing from other sites. Symbols outside the Latin range fall back to a system font. Every
response carries `X-Frame-Options: DENY` and `X-Content-Type-Options: nosniff`, and the page also
gets its content security policy as a real header; its only addition for fonts is `font-src 'self'`.

Checked: tests for the page (served, no external resources, never builds HTML from text, every font
it names is served, only listed fonts can be fetched), and in a real Edge browser, driven by script,
against the real server and model: fonts really load and apply, no console errors or blocked
requests, an answer with a citation marker, clicking the marker, collapsing and opening sections,
settings, text size, theme toggle, Search only, an off-topic question (refusal note) and the model
server being down (error note). Rendering with hostile text (`<img onerror=...>` in an answer, a
title or a section, `<script>` tags, a made-up citation) shows it as plain text and runs nothing.
The layout was looked at in both themes at 1440, 820 and 390 px wide, with no sideways scrolling at
390 px. Not checked: browsers other than Edge, screen readers, screens narrower than 390 px. The page
uses recent CSS and DOM features (`inert`, animating grid rows), so it needs a current browser.

### Speed

`specrag latency 38.300 --version j50` times search and full answers on test questions: 50 questions
for search and 20 for answers, spread evenly through the test set, `k=5`, hybrid search. Each kind
gets one warm-up call that is not counted. Measured on the development laptop (Intel i7-13620H,
RTX 4060 laptop GPU, Windows 11), running the command directly, not in Docker. Ollama reported
`llama3.1:8b` as 100% on the GPU with an 8192-token context.

| What | calls | median (s) | p90 (s) | slowest (s) |
|---|---|---|---|---|
| search, hybrid | 50 | 0.017 | 0.020 | 0.022 |
| search, BM25 only | 50 | 0.002 | 0.003 | 0.004 |
| search, vector only | 50 | 0.013 | 0.015 | 0.016 |
| full answer (search + `llama3.1:8b`) | 20 | 3.76 | 4.54 | 6.19 |

The first search after the program starts takes 7.5 seconds, because it loads the embedding model.
Search is under 1% of the time of an answer, so answer speed is the speed of the model. These are
one run on warm models; I did not measure a cold Ollama start, a machine without a GPU, or the
Docker container.

### Docker (built and run on Windows 11 with Docker Desktop)

**Install Docker Desktop on Windows** (steps from the
[official guide](https://docs.docker.com/desktop/setup/install/windows-install/), which lists the
current requirements: Windows 11 23H2 or newer, or Windows 10 22H2, in the Pro, Enterprise or
Education edition; 64-bit CPU, 8 GB RAM, virtualization enabled in the BIOS):

1. Check virtualization: Task Manager, Performance tab, CPU: it must say "Virtualization: Enabled".
   If not, turn it on in the BIOS/UEFI settings.
2. Open PowerShell as administrator and run `wsl --install` (or `wsl --update` if WSL exists).
   Restart if asked. Docker Desktop needs WSL 2.1.5 or newer.
3. Download **Docker Desktop for Windows** from
   [docker.com/products/docker-desktop](https://www.docker.com/products/docker-desktop/) (choose the
   AMD64 build for a normal Intel/AMD PC) and run the installer. Keep "Use WSL 2" ticked. The
   per-user install needs no administrator rights.
4. Start Docker Desktop and accept the licence (free for personal use and education; read the terms
   if you use it at work). Wait until it says the engine is running.
5. In a new PowerShell: `docker --version`, then `docker run --rm hello-world`.

**Then verify this project's image**, one step at a time, from the project folder:

| Command | Expected |
|---|---|
| `docker build -t specrag .` | finishes with `naming to docker.io/library/specrag` |
| `docker run --rm specrag --help` | the command list, including `serve` |
| `docker run --rm --entrypoint id specrag` | a `uid` other than 0 (not root) |
| `docker run --rm -p 127.0.0.1:8000:8000 -v ${PWD}/data:/data -v specrag-hf:/hf-cache specrag` | `Uvicorn running on http://0.0.0.0:8000` |
| `curl.exe http://localhost:8000/health` (second terminal) | `"chunks":717` |
| open http://localhost:8000/ and ask the PSCell question | the answer from Step 4, `[§15.5.2.8]` |

(The `-v ${PWD}/data` mount reuses the chunks and index you already built on the host. The first
search downloads the embedding model into the `specrag-hf` volume, which needs internet.)

**What was checked** (Docker Desktop on Windows 11, with the existing `data/` folder mounted): the
image builds; `--help` lists the commands; the container runs as `uid=1000(specrag)`, not root;
`/health` returns `"chunks":717`; and `POST /ask` from the web page returned HTTP 200, which means
the container reached Ollama on the host (an unreachable Ollama gives 502). Not checked: building
`data/` from scratch inside the container (the second block below), a Linux or Mac host, and a
fresh build without the Docker layer cache.

**About the image.** The image holds only the code (CPU build of torch, a normal user instead of root);
the spec data, the index and the downloaded embedding model live in mounted folders, and the answer
model stays in Ollama on the host. On a machine without your `data/` folder, build everything
inside the container instead (PowerShell):

```
docker build -t specrag .
docker run --rm -v ${PWD}/data:/data -v specrag-hf:/hf-cache specrag ingest 38.300 --version j50 --data-dir /data
docker run --rm -v ${PWD}/data:/data -v specrag-hf:/hf-cache specrag index 38.300 --version j50 --data-dir /data
docker run --rm -p 127.0.0.1:8000:8000 -v ${PWD}/data:/data -v specrag-hf:/hf-cache specrag
```

The container reaches Ollama through `host.docker.internal`. If it reports that it cannot reach
Ollama, try starting Ollama listening on all interfaces (environment variable
`OLLAMA_HOST=0.0.0.0`) on the host. On the Windows machine above this was not needed. On Linux,
`host.docker.internal` also needs `--add-host=host.docker.internal:host-gateway` (not tested).
Indexing inside the container uses the CPU and needs internet once, to download the embedding
model. The commands publish the port as `127.0.0.1:8000`, so only this machine can reach it; plain
`-p 8000:8000` would open the service, which has no login, to your whole network.

### CI

`.github/workflows/ci.yml` runs `ruff check .` and `pytest -q` on every push and pull request, on
Python 3.12. The first run on GitHub failed on Python 3.11 because the pinned `numpy==2.5.5` needs
3.12, although `pyproject.toml` said 3.11 was allowed. My local simulation ran only on 3.12, so it
missed this. The project now requires Python 3.12 and CI tests only 3.12; the second run (commit
`e73f4c3`) passed on GitHub in 1 min 53 s. Since then the workflow also got `permissions: contents:
read`, a 20-minute timeout and a pinned torch version; those changes have not run on GitHub yet.
Run locally on the current code, the project copied without `data/` gives 513 passed and 25 skipped
(the skipped tests need the real spec, so CI never checks the test questions against the real
spec), 538 passed with `data/` present, and ruff is clean. No test
calls Ollama or downloads a model, so the runner needs neither. CI does not build the Docker image
and tests on Linux only.

## Known limitations

- The embedding model reads at most 512 tokens. 12 of the 717 chunks are longer, so their last
  part is not reflected in their vector. `specrag index` lists them. Lowering `--max-words` to 200
  or 150 reduces this to 1 chunk (experiment B) but did not change the search scores.
- A long section is cut between paragraphs, which can fall in the middle of a list. A part may then
  start with list items whose introducing sentence is in the previous part. The `path` field gives
  the section context. Overlapping parts was not tried.
- The model tends to refuse less, and sometimes answer wrongly, when it is given more text
  (experiments A and C), but the differences are not statistically significant.
- The main test set has a few flawed questions (listed under "Adversarial review") and was used to
  find these problems, so its numbers are optimistic, and with 126 questions a
  difference of a few answers is noise. All questions, including the held-out ones, were written by
  reading the spec passage they ask about, so they are easier than real user questions.
- The answer labels were made by one labeller (Claude), not blind to which run an answer came from,
  and only the k=5 labels are saved as a file.
- The citation check only verifies that a cited section was given to the model, not that the section
  supports the claim next to it.
