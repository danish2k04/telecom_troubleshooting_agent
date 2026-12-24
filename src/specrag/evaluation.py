"""Evaluation: the test set (questions with their gold sections) and retrieval metrics.

A search returns a ranked list of section numbers (best first, repeats allowed). Each test
question has a set of gold sections: the clauses that really answer it.
"""

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from specrag.chunk import Chunk
from specrag.search import Searcher

STYLES = ("keyword", "paraphrase")  # keyword: uses the spec's words; paraphrase: everyday words


@dataclass(frozen=True)
class Question:
    id: str  # "q01"
    question: str
    gold_sections: tuple[str, ...]  # the clause(s) that answer it, e.g. ("9.2.5",)
    evidence: str  # a quote copied from a gold section: proof that the answer is there
    style: str  # one of STYLES


def load_questions(path: Path) -> list[Question]:
    """Read a test set. Raises ValueError, naming the line, for anything malformed."""
    questions: list[Question] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8-sig") as f:  # utf-8-sig: Windows editors may add a BOM
        for number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            where = f"{path}:{number}"
            try:
                raw = json.loads(line)
                gold = raw["gold_sections"]
                q = Question(raw["id"], raw["question"], tuple(gold), raw["evidence"], raw["style"])
            except (json.JSONDecodeError, KeyError, TypeError) as err:
                raise ValueError(f"{where}: bad test-set line ({err!r})") from err
            if not all(isinstance(x, str) for x in (q.id, q.question, q.evidence, q.style)):
                raise ValueError(f"{where}: id, question, evidence and style must be text")
            if not (q.id.strip() and q.question.strip() and q.evidence.strip()):
                raise ValueError(f"{where}: id, question and evidence must not be empty")
            valid_gold = isinstance(gold, list) and all(isinstance(s, str) and s for s in gold)
            if not (valid_gold and gold):
                raise ValueError(f"{where}: gold_sections must be a non-empty list of strings")
            if q.style not in STYLES:
                raise ValueError(f"{where}: style must be one of {STYLES}, got {q.style!r}")
            if q.id in seen:
                raise ValueError(f"{where}: duplicate id {q.id}")
            seen.add(q.id)
            questions.append(q)
    if not questions:
        raise ValueError(f"{path}: the test set is empty")
    return questions


# A "paraphrase" question must share fewer than this fraction of its content words with the
# gold section's text. Measured on the first 99 questions: keyword questions had a median of 1.0
# and a lower quartile of 0.8; paraphrases from 0.0 to 0.83.
PARAPHRASE_MAX_OVERLAP = 0.7


_STOPWORDS = frozenset(
    "a an the of to in on at for and or is are be by with from as it its that this what which "
    "who how when where why does do can may if not into than then there their they them over "
    "under about also".split()
)


def content_words(text: str) -> set[str]:
    """Lowercase words of 3+ letters/digits without stopwords, with a trailing plural 's' cut."""
    words = set()
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word in _STOPWORDS or len(word) < 3:
            continue
        words.add(word[:-1] if word.endswith("s") and len(word) > 3 else word)
    return words


def overlap(question: str, gold_text: str) -> float:
    """The fraction of the question's content words that also occur in the gold text."""
    words = content_words(question)
    return len(words & content_words(gold_text)) / len(words) if words else 0.0


def _squash(text: str) -> str:
    return " ".join(text.split())


def _contains(text: str, quote: str) -> bool:
    """Is `quote` in `text`, not just inside a longer word ("foo bar" is not in "xfoo bar")?"""
    pattern = re.escape(quote)
    if quote[:1].isalnum():
        pattern = r"(?<!\w)" + pattern
    if quote[-1:].isalnum():
        pattern += r"(?!\w)"
    return re.search(pattern, text) is not None


def check_evidence(questions: Iterable[Question], chunks: Iterable[Chunk]) -> list[str]:
    """Problems found, one message each (an empty list means every question is grounded).

    Each gold section must exist, the evidence quote must appear in one of them, and it must
    appear in no other section (otherwise the "right answer" would be ambiguous).
    """
    text_of: dict[str, str] = {}
    for c in chunks:
        text_of[c.section] = text_of.get(c.section, "") + " " + _squash(c.text)
    problems = []
    for q in questions:
        quote = _squash(q.evidence)
        missing = [s for s in q.gold_sections if s not in text_of]
        if missing:
            problems.append(f"{q.id}: no chunk for gold section(s) {missing}")
        elif not any(_contains(text_of[s], quote) for s in q.gold_sections):
            problems.append(f"{q.id}: the evidence quote is not in {list(q.gold_sections)}")
        else:
            others = sorted(
                s for s, t in text_of.items() if s not in q.gold_sections and _contains(t, quote)
            )
            if others:
                problems.append(f"{q.id}: the evidence quote also appears in {others}")
    return problems


def _check(gold: set[str], k: int) -> None:
    if not gold:
        raise ValueError("a question needs at least one gold section")
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")


def hit_at_k(ranked: Sequence[str], gold: set[str], k: int) -> float:
    """1.0 if any gold section is in the top k results, else 0.0."""
    _check(gold, k)
    return 1.0 if gold & set(ranked[:k]) else 0.0


def recall_at_k(ranked: Sequence[str], gold: set[str], k: int) -> float:
    """The fraction of gold sections found in the top k results."""
    _check(gold, k)
    return len(gold & set(ranked[:k])) / len(gold)


def reciprocal_rank(ranked: Sequence[str], gold: set[str], k: int) -> float:
    """1 / rank of the first gold section within the top k results; 0.0 if there is none."""
    _check(gold, k)
    for rank, section in enumerate(ranked[:k], start=1):
        if section in gold:
            return 1 / rank
    return 0.0


def evaluate(
    results: Sequence[tuple[Sequence[str], set[str]]], ks: Sequence[int] = (1, 3, 5, 10)
) -> dict[str, float]:
    """Average the metrics over all questions. `results` holds (ranked sections, gold) pairs.

    MRR is cut off at the largest k, so a gold section at rank 40 counts as not found.
    """
    if not results:
        raise ValueError("no results to evaluate")
    if not ks:
        raise ValueError("ks must name at least one cutoff")
    n = len(results)
    scores: dict[str, float] = {}
    for k in ks:
        scores[f"hit@{k}"] = sum(hit_at_k(r, g, k) for r, g in results) / n
        scores[f"recall@{k}"] = sum(recall_at_k(r, g, k) for r, g in results) / n
    scores["mrr"] = sum(reciprocal_rank(r, g, max(ks)) for r, g in results) / n
    return scores


# ---------- running the test set against the search methods ----------

REPORT_ORDER = ("bm25", "vector", "hybrid")  # simplest first, the combination last
KS = (1, 3, 5, 10)  # the cutoffs that are reported
DEPTH = max(KS)  # how many distinct sections each search returns


@dataclass(frozen=True)
class Result:
    """What one search method returned for one question."""

    question: Question
    ranked: tuple[str, ...]  # distinct section numbers, best first

    @property
    def rank(self) -> int | None:
        """Position (1 = best) of the first gold section, or None if it was not returned."""
        for position, section in enumerate(self.ranked, start=1):
            if section in self.question.gold_sections:
                return position
        return None


def run_method(
    searcher: Searcher, questions: Sequence[Question], method: str, depth: int = DEPTH
) -> list[Result]:
    """Search every question. A section counts once (its best part), so `depth` means sections."""
    return [
        Result(
            q,
            tuple(
                hit.chunk.section
                for hit in searcher.search(q.question, k=depth, method=method, by_section=True)
            ),
        )
        for q in questions
    ]


def summarize(results: Sequence[Result], ks: Sequence[int] = KS) -> dict[str, float]:
    """hit@k, recall@k and MRR averaged over the results."""
    return evaluate([(r.ranked, set(r.question.gold_sections)) for r in results], ks)


def _count_cell(value: float, n: int) -> str:
    return f"{round(value * n)}/{n} {value:4.0%}"


def format_report(by_method: dict[str, list[Result]], ks: Sequence[int] = KS) -> str:
    """A text table per question group (all, keyword, paraphrase), then who missed what."""
    first = next(iter(by_method.values()))
    groups = [("all", lambda q: True)] + [(s, lambda q, s=s: q.style == s) for s in STYLES]
    lines: list[str] = []
    for label, keep in groups:
        n = sum(keep(r.question) for r in first)
        if n == 0:
            continue
        hit_columns = "".join(f"{f'hit@{k}':>14}" for k in ks)
        lines += [
            "",
            f"== {label} ({n} questions) ==",
            f"{'method':<8}{hit_columns}{f'recall@{max(ks)}':>11}{f'MRR@{max(ks)}':>9}",
        ]
        for method, results in by_method.items():
            s = summarize([r for r in results if keep(r.question)], ks)
            cells = "".join(f"{_count_cell(s[f'hit@{k}'], n):>14}" for k in ks)
            lines.append(f"{method:<8}{cells}{s[f'recall@{max(ks)}']:>11.3f}{s['mrr']:>9.3f}")
    lines += ["", f"Questions whose answer was not in the top {max(ks)} sections:"]
    for method, results in by_method.items():
        missed = [r.question.id for r in results if r.rank is None]
        lines.append(f"  {method:<8}{len(missed):>3}  {', '.join(missed) or '-'}")
    everyone = [
        row[0].question.id
        for row in zip(*by_method.values(), strict=True)
        if all(r.rank is None for r in row)
    ]
    lines.append(f"  {'all':<8}{len(everyone):>3}  {', '.join(everyone) or '-'}")
    return "\n".join(lines)


def run_all(
    searcher: Searcher,
    questions: Sequence[Question],
    methods: Sequence[str] = REPORT_ORDER,
    depth: int = DEPTH,
) -> dict[str, list[Result]]:
    return {m: run_method(searcher, questions, m, depth) for m in methods}
