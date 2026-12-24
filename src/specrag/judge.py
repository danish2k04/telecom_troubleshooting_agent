"""An automatic judge: a second model grades the answers, and we measure it against human labels.

Two narrow questions are asked separately, because small models answer narrow questions better:
  correctness: does the answer state the key fact of the reference sentence?
  support:     is every claim in the answer stated in the sections it cites?
"""

import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from specrag.answer import CITATION_RE, OLLAMA_URL, chat
from specrag.evaluation import AnswerRecord, Question, content_words
from specrag.search import Searcher

JUDGE_MODEL = "qwen2.5:7b"  # a different model family from the one that writes the answers
CORRECTNESS = ("CORRECT", "PARTIAL", "WRONG")
SUPPORT = ("SUPPORTED", "UNSUPPORTED")
SKIPPED = "SKIPPED"  # nothing to judge: the model refused, or cited no section
UNPARSEABLE = "UNPARSEABLE"  # the judge's reply was not clearly one of the allowed words

CORRECTNESS_RULES = """You grade answers to questions about a 3GPP specification.
You are given the question, a reference passage that contains the correct fact, and an answer.
Decide whether the answer states the key fact of the reference passage.

Reply with exactly one word:
CORRECT - the answer states the key fact and does not contradict the passage
PARTIAL - it states only part of the key fact, or adds a clearly false claim
WRONG - it misses the key fact, contradicts it, or answers a different question"""

SUPPORT_RULES = """You check whether an answer is supported by source text.
You are given source sections and an answer. Decide whether EVERY factual claim in the answer is
stated in the sources. Ignore wording differences. Do not use any outside knowledge.

Reply with exactly one word:
SUPPORTED - every claim in the answer is stated in the sources
UNSUPPORTED - at least one claim is not in the sources, or contradicts them"""


def strip_citations(answer: str) -> str:
    """The answer without its [§...] tags, on one line (the judge reads claims, not tags)."""
    return " ".join(CITATION_RE.sub("", answer).split())


def correctness_messages(question: str, reference: str, answer: str) -> list[dict[str, str]]:
    user = (
        f"Question: {question}\n\nReference passage: {reference}\n\n"
        f"Answer: {strip_citations(answer)}\n\nVerdict (one word):"
    )
    return [{"role": "system", "content": CORRECTNESS_RULES}, {"role": "user", "content": user}]


def support_messages(sources: str, answer: str) -> list[dict[str, str]]:
    user = f"Sources:\n\n{sources}\n\nAnswer: {strip_citations(answer)}\n\nVerdict (one word):"
    return [{"role": "system", "content": SUPPORT_RULES}, {"role": "user", "content": user}]


def parse_verdict(reply: str, allowed: Sequence[str]) -> str:
    """The judge's verdict: its first word if allowed, else the only allowed word it mentions."""
    words = re.findall(r"[A-Za-z]+", reply.upper())
    if words and words[0] in allowed:
        return words[0]
    mentioned = {w for w in words if w in allowed}
    return mentioned.pop() if len(mentioned) == 1 else UNPARSEABLE


@dataclass(frozen=True)
class Judgement:
    id: str
    correctness: str  # CORRECT | PARTIAL | WRONG | SKIPPED | UNPARSEABLE
    support: str  # SUPPORTED | UNSUPPORTED | SKIPPED | UNPARSEABLE
    raw_correctness: str  # the judge's own words, kept for debugging
    raw_support: str


def cited_source_text(
    searcher: Searcher, record: AnswerRecord, k: int, whole_sections: bool = False
) -> str:
    """The text of the cited sections exactly as the answering model was given them."""
    hits = searcher.sources(record.question, k=k, whole_sections=whole_sections)
    given = {h.chunk.section: h.chunk for h in hits}
    return "\n\n".join(
        f"[§{s}] {given[s].title}\n{given[s].text}" for s in record.cited if s in given
    )


def judge_path(data_dir: Path, answers_file: Path, judge_model: str) -> Path:
    slug = re.sub(r"[^A-Za-z0-9.]+", "-", judge_model).strip("-")
    return data_dir / "judgements" / f"{answers_file.stem}--judged-by-{slug}.jsonl"


def load_judgements(path: Path) -> list[Judgement]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rows.append(Judgement(**json.loads(line)))
            except (json.JSONDecodeError, TypeError) as err:
                raise ValueError(f"{path}:{number}: bad judgement line ({err!r})") from err
    return rows


def judge_answers(
    records: Sequence[AnswerRecord],
    questions: Mapping[str, Question],
    searcher: Searcher,
    path: Path,
    k: int = 5,
    model: str = JUDGE_MODEL,
    base_url: str = OLLAMA_URL,
    progress: Callable[[str], None] = lambda message: None,
    whole_sections: bool = False,
) -> list[Judgement]:
    """Judge every answer, appending each verdict to `path`. Already-judged answers are skipped."""
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {j.id: j for j in load_judgements(path)} if path.exists() else {}
    with path.open("a", encoding="utf-8", newline="\n") as f:
        for number, record in enumerate(records, start=1):
            if record.id in done:
                continue
            judgement = _judge_one(
                record, questions[record.id], searcher, k, model, base_url, whole_sections
            )
            f.write(json.dumps(asdict(judgement), ensure_ascii=False) + "\n")
            f.flush()
            done[record.id] = judgement
            progress(
                f"{number}/{len(records)} {record.id}: "
                f"{judgement.correctness}/{judgement.support}"
            )
    return [done[r.id] for r in records]


def _judge_one(
    record: AnswerRecord,
    question: Question,
    searcher: Searcher,
    k: int,
    model: str,
    url: str,
    whole_sections: bool,
) -> Judgement:
    if record.refused:
        return Judgement(record.id, SKIPPED, SKIPPED, "", "")
    reply = chat(
        correctness_messages(record.question, question.evidence, record.text), model, url
    )
    correctness = parse_verdict(reply, CORRECTNESS)
    sources = cited_source_text(searcher, record, k, whole_sections)
    if not sources:  # it cited nothing it was given: there is nothing to check it against
        return Judgement(record.id, correctness, SKIPPED, reply, "")
    support_reply = chat(support_messages(sources, record.text), model, url)
    return Judgement(
        record.id, correctness, parse_verdict(support_reply, SUPPORT), reply, support_reply
    )


# ---------- human labels, and how well the judge agrees with them ----------

LABEL_TO_CORRECTNESS = {"C": "CORRECT", "P": "PARTIAL", "W": "WRONG"}
LABEL_TO_SUPPORT = {"S": "SUPPORTED", "U": "UNSUPPORTED"}


@dataclass(frozen=True)
class Label:
    id: str
    correct: str  # C correct, P partial, W wrong, R refused
    supported: str  # S supported, U unsupported, N no citation, - nothing to check
    answer_sha: str  # which answer text this label was written for


def answer_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def load_labels(path: Path) -> dict[str, Label]:
    labels = {}
    with path.open(encoding="utf-8") as f:
        for number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                label = Label(raw["id"], raw["correct"], raw["supported"], raw["answer_sha"])
            except (json.JSONDecodeError, KeyError, TypeError) as err:
                raise ValueError(f"{path}:{number}: bad label line ({err!r})") from err
            labels[label.id] = label
    return labels


def check_labels_match(records: Sequence[AnswerRecord], labels: Mapping[str, Label]) -> None:
    """Refuse to compare a judge with labels that were written for different answers."""
    stale = [
        r.id for r in records if r.id in labels and labels[r.id].answer_sha != answer_sha(r.text)
    ]
    if stale:
        raise ValueError(f"The answers changed since they were labelled: {', '.join(stale[:8])}")


def _confusion(
    pairs: Sequence[tuple[str, str]], rows: Sequence[str], columns: Sequence[str]
) -> list[str]:
    """A small text table: human verdict down the side, judge verdict across the top."""
    counts = Counter(pairs)
    header = f"{'human / judge':<14}" + "".join(f"{c:>13}" for c in columns)
    lines = [header]
    for row in rows:
        lines.append(f"{row:<14}" + "".join(f"{counts[(row, c)]:>13}" for c in columns))
    return lines


def format_agreement(
    judgements: Sequence[Judgement], labels: Mapping[str, Label], judge_model: str
) -> str:
    """How often the judge agrees with the human labels, and what kinds of mistake it makes."""
    lines = [f"Judge {judge_model} compared with the human labels"]
    columns_c = (*CORRECTNESS, UNPARSEABLE)
    pairs_c = [
        (LABEL_TO_CORRECTNESS[labels[j.id].correct], j.correctness)
        for j in judgements
        if j.id in labels and labels[j.id].correct in LABEL_TO_CORRECTNESS
    ]
    if pairs_c:
        agree = sum(h == j for h, j in pairs_c)
        binary = sum((h == "CORRECT") == (j == "CORRECT") for h, j in pairs_c)
        lines += ["", f"Correctness ({len(pairs_c)} answers that were not refused)"]
        lines += _confusion(pairs_c, CORRECTNESS, columns_c)
        n = len(pairs_c)
        lines += [
            f"exact agreement {agree}/{n} ({agree / n:.0%}); "
            f"agreement on 'fully correct or not' {binary}/{n} ({binary / n:.0%})"
        ]
    columns_s = (*SUPPORT, UNPARSEABLE)
    pairs_s = [
        (LABEL_TO_SUPPORT[labels[j.id].supported], j.support)
        for j in judgements
        if j.id in labels and labels[j.id].supported in LABEL_TO_SUPPORT
    ]
    if pairs_s:
        agree = sum(h == j for h, j in pairs_s)
        unsupported = [(h, j) for h, j in pairs_s if h == "UNSUPPORTED"]
        caught = sum(j == "UNSUPPORTED" for _, j in unsupported)
        supported = [(h, j) for h, j in pairs_s if h == "SUPPORTED"]
        false_alarms = sum(j == "UNSUPPORTED" for _, j in supported)
        lines += ["", f"Support ({len(pairs_s)} answers with a citation)"]
        lines += _confusion(pairs_s, SUPPORT, columns_s)
        lines += [
            f"exact agreement {agree}/{len(pairs_s)} ({agree / len(pairs_s):.0%}); "
            f"unsupported answers caught {caught}/{len(unsupported)}; "
            f"false alarms on supported answers {false_alarms}/{len(supported)}"
        ]
    if not pairs_c and not pairs_s:
        raise ValueError("No judged answers have a human label to compare with")
    return "\n".join(lines)


def format_judged_summary(
    records: Sequence[AnswerRecord], judgements: Sequence[Judgement], model: str, judge_model: str
) -> str:
    """The quality of the answers as the judge sees it, for all questions and by question style."""
    by_id = {j.id: j for j in judgements}
    groups = [("all", lambda r: True), ("keyword", lambda r: r.style == "keyword"),
              ("paraphrase", lambda r: r.style == "paraphrase")]  # fmt: skip
    lines = [f"Answers by {model}, graded by {judge_model}"]
    for label, keep in groups:
        rows = [r for r in records if keep(r)]
        if not rows:
            continue
        judged = [by_id[r.id] for r in rows]
        count = Counter(j.correctness for j in judged)
        support = Counter(j.support for j in judged)
        lines += [
            "",
            f"== {label} ({len(rows)} questions) ==",
            f"refused {count[SKIPPED]}  |  correct {count['CORRECT']}  partial {count['PARTIAL']}  "
            f"wrong {count['WRONG']}  unparseable {count[UNPARSEABLE]}",
            f"of the answers that cite a section: supported {support['SUPPORTED']}  "
            f"unsupported {support['UNSUPPORTED']}  unparseable {support[UNPARSEABLE]}",
        ]
    return "\n".join(lines)


# ---------- deterministic word-overlap scores: no model, fully repeatable ----------


def reference_recall(reference: str, answer: str) -> float:
    """The share of the reference sentence's content words that the answer also contains."""
    wanted = content_words(reference)
    return len(wanted & content_words(strip_citations(answer))) / len(wanted) if wanted else 0.0


def novel_word_share(sources: str, answer: str) -> float | None:
    """The share of the answer's content words that are NOT in the sources (None: no sources)."""
    used = content_words(strip_citations(answer))
    if not sources or not used:
        return None
    return len(used - content_words(sources)) / len(used)


def auc(positives: Sequence[float], negatives: Sequence[float]) -> float:
    """The chance that a random positive scores higher than a random negative (0.5 = no signal)."""
    if not positives or not negatives:
        raise ValueError("AUC needs at least one positive and one negative example")
    wins = sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))


@dataclass(frozen=True)
class OverlapScores:
    id: str
    style: str
    recall: float  # of the reference sentence, found in the answer: low means likely wrong
    novel: float | None  # of the answer, not found in the cited sources: high means unsupported


def overlap_scores(
    records: Sequence[AnswerRecord],
    questions: Mapping[str, Question],
    searcher: Searcher,
    k: int,
    whole_sections: bool = False,
) -> list[OverlapScores]:
    """Scores for every answer that was not a refusal."""
    return [
        OverlapScores(
            r.id,
            r.style,
            reference_recall(questions[r.id].evidence, r.text),
            novel_word_share(cited_source_text(searcher, r, k, whole_sections), r.text),
        )
        for r in records
        if not r.refused
    ]


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def format_overlap_report(scores: Sequence[OverlapScores], labels: Mapping[str, Label]) -> str:
    """Average scores by question style, and how well they separate good answers from bad ones."""
    lines = ["Word-overlap scores (no model involved)"]
    groups = [("all", lambda s: True), ("keyword", lambda s: s.style == "keyword"),
              ("paraphrase", lambda s: s.style == "paraphrase")]  # fmt: skip
    for name, keep in groups:
        rows = [s for s in scores if keep(s)]
        if not rows:
            continue
        novel = [s.novel for s in rows if s.novel is not None]
        recall = _mean([s.recall for s in rows])
        text = f"  {name:<11}{len(rows):>4} answers | reference found in answer {recall:.2f}"
        if novel:
            text += f" | answer words not in its sources {_mean(novel):.2f}"
        lines.append(text)
    labelled = [s for s in scores if s.id in labels]
    bad = [1 - s.recall for s in labelled if labels[s.id].correct in ("P", "W")]
    good = [1 - s.recall for s in labelled if labels[s.id].correct == "C"]
    with_sources = [s for s in labelled if s.novel is not None]
    unsupported = [s.novel for s in with_sources if labels[s.id].supported == "U"]
    supported = [s.novel for s in with_sources if labels[s.id].supported == "S"]
    if bad and good:
        lines.append(
            f"  AUC for spotting partial/wrong answers: {auc(bad, good):.2f} "
            f"({len(bad)} bad vs {len(good)} good; 0.5 = no signal)"
        )
    if unsupported and supported:
        lines.append(
            f"  AUC for spotting unsupported answers:   {auc(unsupported, supported):.2f} "
            f"({len(unsupported)} unsupported vs {len(supported)} supported)"
        )
    return "\n".join(lines)
