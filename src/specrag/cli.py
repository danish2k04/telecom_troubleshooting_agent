"""Command line: ingest, index, search, ask, serve, eval, latency, eval-answers and judge."""

import argparse
import statistics
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from specrag.answer import DEFAULT_MODEL, OLLAMA_URL, answer_question, format_answer
from specrag.chunk import Chunk, chunks_path, read_jsonl, write_jsonl
from specrag.download import DownloadError, check_spec_version, download_spec
from specrag.embed import EMBEDDING_MODELS, MODEL_NAME, load_model
from specrag.evaluation import (
    answers_path,
    check_evidence,
    format_answer_report,
    format_report,
    load_answers,
    load_questions,
    run_all,
    run_answers,
)
from specrag.judge import (
    JUDGE_MODEL,
    check_labels_match,
    format_agreement,
    format_judged_summary,
    format_overlap_report,
    judge_answers,
    judge_path,
    load_labels,
    overlap_scores,
)
from specrag.latency import format_latency, spread_out, time_calls
from specrag.parse import MAX_WORDS, Section, parse_docx, sections_to_chunks
from specrag.search import CANDIDATES, METHODS, RRF_K, Searcher, build_index, index_file

SNIPPET_CHARS = 200
MIN_MAX_WORDS = 50  # --max-words below this makes chunks too small to mean anything
WHOLE_HELP = "give the model every part of a long section (within a word budget), not just one"


def summarize(sections: list[Section], chunks: list[Chunk], path: Path) -> str:
    """A few lines to sanity-check a run. Big surprises here mean something went wrong."""
    sizes = [len(c.text.split()) for c in chunks]
    empty = sum(1 for s in sections if not s.lines)
    split = sum(1 for c in chunks if c.part == 1 and c.n_parts > 1)
    return "\n".join(
        [
            f"Wrote {len(chunks)} chunks to {path}",
            f"  sections found:         {len(sections)}"
            f" ({empty} have no text of their own; they only appear in `path`)",
            f"  sections split in parts: {split}",
            f"  words per chunk:        min {min(sizes)} / median {statistics.median(sizes):.0f}"
            f" / max {max(sizes)}",
        ]
    )


def ingest(args: argparse.Namespace) -> int:
    """Download the spec, split it into chunks and save them as .jsonl."""
    docx_path = download_spec(args.spec, args.version, args.data_dir)
    sections = parse_docx(docx_path)
    chunks = sections_to_chunks(sections, args.spec, args.version, args.max_words)
    path = chunks_path(args.data_dir, args.spec, args.version)
    write_jsonl(chunks, path)
    print(summarize(sections, chunks, path))
    return 0


def index(args: argparse.Namespace) -> int:
    """Embed every chunk and save the vectors (the slow part, done once)."""
    check_spec_version(args.spec, args.version)
    source = chunks_path(args.data_dir, args.spec, args.version)
    if not source.exists():
        raise ValueError(
            f"No chunks at {source}. Run: specrag ingest {args.spec} --version {args.version}"
        )
    chunks = list(read_jsonl(source))
    target = index_file(args.data_dir, args.spec, args.version)
    name = args.embedding_model
    model = load_model() if name == MODEL_NAME else load_model(name)
    too_long = build_index(chunks, model, target, name)
    print(f"Embedded {len(chunks)} chunks with {name} into {target}")
    if too_long:
        print(
            f"warning: {len(too_long)} chunks are longer than the model's input limit, so their "
            f"last part is not reflected in their vector: {', '.join(too_long)}",
            file=sys.stderr,
        )
    return 0


def snippet(text: str, limit: int = SNIPPET_CHARS) -> str:
    """The start of a chunk on one line."""
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def search(args: argparse.Namespace) -> int:
    """Print the best chunks for a question."""
    check_spec_version(args.spec, args.version)
    if hasattr(sys.stdout, "reconfigure"):  # spec text has symbols like π; not all streams can
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    searcher = Searcher.load(args.data_dir, args.spec, args.version)
    hits = searcher.search(args.question, k=args.k, method=args.method)
    if not hits:
        print("No results.")
    for rank, hit in enumerate(hits, start=1):
        c = hit.chunk
        part = f" (part {c.part}/{c.n_parts})" if c.n_parts > 1 else ""
        print(f"{rank}. [{c.section}] {c.title}{part}  score {hit.score:.3f}")
        print(f"   {snippet(c.text)}")
    return 0


def ask(args: argparse.Namespace) -> int:
    """Answer a question from the spec with a local model, citing sections."""
    check_spec_version(args.spec, args.version)
    if hasattr(sys.stdout, "reconfigure"):  # answers contain "§"
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    searcher = Searcher.load(args.data_dir, args.spec, args.version)
    answer = answer_question(
        searcher,
        args.question,
        k=args.k,
        model=args.model,
        base_url=args.ollama_url,
        whole_sections=args.whole_sections,
    )
    print(format_answer(answer))
    for problem in answer.report.problems:
        print(f"warning: the answer {problem}", file=sys.stderr)
    return 0


def serve(args: argparse.Namespace) -> int:
    """Start the HTTP API (needs the extra packages: pip install -e ".[api]")."""
    check_spec_version(args.spec, args.version)
    try:
        import uvicorn

        from specrag.api import load_app
    except ImportError as err:
        raise ValueError(
            f'The API needs extra packages. Run: pip install -e ".[api]" ({err})'
        ) from err
    app = load_app(args.data_dir, args.spec, args.version, args.model, args.ollama_url)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def load_checked_testset(args: argparse.Namespace):
    """The test questions and the searcher, after checking the questions match the chunks."""
    check_spec_version(args.spec, args.version)
    testset = args.testset or Path("testset") / f"{args.spec.replace('.', '')}-{args.version}.jsonl"
    if not testset.exists():
        raise ValueError(f"No test set at {testset} (use --testset to point at another file)")
    questions = load_questions(testset)
    searcher = Searcher.load(args.data_dir, args.spec, args.version)
    problems = check_evidence(questions, searcher.chunks)  # never score an ungrounded test set
    if problems:
        shown = "\n  ".join(problems[:5])
        raise ValueError(f"The test set does not match these chunks ({len(problems)}):\n  {shown}")
    return questions, searcher


def run_eval_answers(args: argparse.Namespace) -> int:
    """Ask the model every test question, save the answers and report where they came from."""
    questions, searcher = load_checked_testset(args)
    if args.limit is not None:
        questions = questions[: args.limit]
    path = answers_path(
        args.data_dir, args.spec, args.version, args.model, args.k, args.whole_sections
    )
    records = run_answers(
        searcher,
        questions,
        path,
        model=args.model,
        k=args.k,
        base_url=args.ollama_url,
        progress=lambda message: print(message, file=sys.stderr),
        whole_sections=args.whole_sections,
    )
    print(f"Answers are saved in {path}")
    print(format_answer_report(records, args.model, args.k))
    return 0


def run_judge(args: argparse.Namespace) -> int:
    """Grade the saved answers with a second model and compare it with the human labels."""
    questions, searcher = load_checked_testset(args)
    answers_file = answers_path(
        args.data_dir, args.spec, args.version, args.model, args.k, args.whole_sections
    )
    if not answers_file.exists():
        whole = " --whole-sections" if args.whole_sections else ""
        raise ValueError(
            f"No answers at {answers_file}. Run first: specrag eval-answers {args.spec} "
            f"--version {args.version} --model {args.model} -k {args.k}{whole}"
        )
    records = load_answers(answers_file)
    by_id = {q.id: q for q in questions}
    records = [r for r in records if r.id in by_id]
    judgements = judge_answers(
        records,
        by_id,
        searcher,
        judge_path(args.data_dir, answers_file, args.judge_model),
        k=args.k,
        model=args.judge_model,
        base_url=args.ollama_url,
        progress=lambda message: print(message, file=sys.stderr),
        whole_sections=args.whole_sections,
    )
    print(format_judged_summary(records, judgements, args.model, args.judge_model))
    labels_file = args.labels or default_labels_path(args)
    labels = load_labels(labels_file) if labels_file.exists() else {}
    check_labels_match(records, labels)
    print()
    scores = overlap_scores(records, by_id, searcher, args.k, args.whole_sections)
    print(format_overlap_report(scores, labels))
    if labels:
        print()
        print(format_agreement(judgements, labels, args.judge_model))
    return 0


def default_labels_path(args: argparse.Namespace) -> Path:
    """testset/labels-38300-j50-llama3.1-8b-k5.jsonl: next to the test set."""
    stem = answers_path(
        Path("."), args.spec, args.version, args.model, args.k, args.whole_sections
    ).stem
    return Path("testset") / f"labels-{stem}.jsonl"


def run_eval(args: argparse.Namespace) -> int:
    """Run the test set through every search method and print the metrics."""
    questions, searcher = load_checked_testset(args)
    print(
        f"{args.spec} {args.version} | {len(questions)} questions | model {searcher.model_name} | "
        f"RRF_K {RRF_K} | candidates {CANDIDATES} | each section counts once (its best part)"
    )
    print(format_report(run_all(searcher, questions)))
    return 0


def run_latency(args: argparse.Namespace) -> int:
    """Time searches and full answers on test questions (the first call of each is not counted)."""
    if args.searches < 1 or args.answers < 0:
        raise ValueError("--searches must be at least 1 and --answers at least 0")
    questions, searcher = load_checked_testset(args)
    searches = [q.question for q in spread_out(questions, args.searches)]
    asked = [q.question for q in spread_out(questions, args.answers)] if args.answers else []
    warm = searches[0]
    started = time.perf_counter()
    searcher.search(warm, k=args.k, method="hybrid", by_section=True)
    first_search = time.perf_counter() - started
    rows = {}
    for method in METHODS:
        rows[f"search ({method})"] = time_calls(
            lambda q, m=method: searcher.search(q, k=args.k, method=m, by_section=True), searches
        )
    if asked:
        def ask_one(question: str) -> object:
            return answer_question(
                searcher, question, k=args.k, model=args.model, base_url=args.ollama_url
            )

        print("Warming up the answer model (not counted)...", file=sys.stderr)
        ask_one(warm)
        rows[f"answer ({args.model})"] = time_calls(ask_one, asked)
    print(
        f"{args.spec} {args.version} | embedding model {searcher.model_name} | k {args.k} | "
        f"first search, which loads the embedding model: {first_search:.2f} s"
    )
    print(format_latency(rows))
    return 0


def max_words_arg(value: str) -> int:
    """argparse type for --max-words: whole numbers of at least MIN_MAX_WORDS."""
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not a whole number") from None
    if number < MIN_MAX_WORDS:
        raise argparse.ArgumentTypeError(
            f"must be at least {MIN_MAX_WORDS} (tiny chunks would be useless), got {number}"
        )
    return number


def port_arg(value: str) -> int:
    """argparse type for --port: a whole number from 1 to 65535."""
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not a whole number") from None
    if not 1 <= number <= 65535:
        raise argparse.ArgumentTypeError(f"must be between 1 and 65535, got {number}")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="specrag", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("ingest", help="download a 3GPP spec and save it as chunks (.jsonl)")
    p.add_argument("spec", help="spec number, e.g. 38.300")
    p.add_argument("--version", required=True, help="archive version code, e.g. j50 (Release 19)")
    p.add_argument("--data-dir", type=Path, default=Path("data"), help="default: ./data")
    p.add_argument(
        "--max-words",
        type=max_words_arg,
        default=MAX_WORDS,
        help=f"split sections longer than this (default {MAX_WORDS})",
    )
    p.set_defaults(func=ingest)

    p = commands.add_parser("index", help="embed the chunks of an ingested spec (run once)")
    p.add_argument("spec", help="spec number, e.g. 38.300")
    p.add_argument("--version", required=True, help="archive version code, e.g. j50")
    p.add_argument(
        "--embedding-model",
        choices=list(EMBEDDING_MODELS),
        default=MODEL_NAME,
        help=f"model that makes the vectors (default {MODEL_NAME})",
    )
    p.add_argument("--data-dir", type=Path, default=Path("data"), help="default: ./data")
    p.set_defaults(func=index)

    p = commands.add_parser("search", help="find the chunks that best answer a question")
    p.add_argument("spec", help="spec number, e.g. 38.300")
    p.add_argument("question", help="the question, in quotes")
    p.add_argument("--version", required=True, help="archive version code, e.g. j50")
    p.add_argument("-k", type=int, default=5, help="how many results (default 5)")
    p.add_argument("--method", choices=METHODS, default="hybrid", help="default: hybrid")
    p.add_argument("--data-dir", type=Path, default=Path("data"), help="default: ./data")
    p.set_defaults(func=search)

    p = commands.add_parser("ask", help="answer a question from the spec, citing sections (Ollama)")
    p.add_argument("spec", help="spec number, e.g. 38.300")
    p.add_argument("question", help="the question, in quotes")
    p.add_argument("--version", required=True, help="archive version code, e.g. j50")
    p.add_argument("-k", type=int, default=5, help="sections to give the model (default 5)")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama model (default {DEFAULT_MODEL})")
    p.add_argument("--ollama-url", default=OLLAMA_URL, help=f"default: {OLLAMA_URL}")
    p.add_argument("--whole-sections", action="store_true", help=WHOLE_HELP)
    p.add_argument("--data-dir", type=Path, default=Path("data"), help="default: ./data")
    p.set_defaults(func=ask)

    p = commands.add_parser("serve", help="start the HTTP API: /search, /ask, /health")
    p.add_argument("spec", help="spec number, e.g. 38.300")
    p.add_argument("--version", required=True, help="archive version code, e.g. j50")
    p.add_argument("--host", default="127.0.0.1", help="default 127.0.0.1 (this machine only)")
    p.add_argument("--port", type=port_arg, default=8000, help="default 8000")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama model (default {DEFAULT_MODEL})")
    p.add_argument("--ollama-url", default=OLLAMA_URL, help=f"default: {OLLAMA_URL}")
    p.add_argument("--data-dir", type=Path, default=Path("data"), help="default: ./data")
    p.set_defaults(func=serve)

    p = commands.add_parser("eval", help="measure how well each search method finds the answers")
    p.add_argument("spec", help="spec number, e.g. 38.300")
    p.add_argument("--version", required=True, help="archive version code, e.g. j50")
    p.add_argument("--testset", type=Path, help="default: ./testset/<spec>-<version>.jsonl")
    p.add_argument("--data-dir", type=Path, default=Path("data"), help="default: ./data")
    p.set_defaults(func=run_eval)

    p = commands.add_parser("latency", help="time searches and full answers on test questions")
    p.add_argument("spec", help="spec number, e.g. 38.300")
    p.add_argument("--version", required=True, help="archive version code, e.g. j50")
    p.add_argument("--testset", type=Path, help="default: ./testset/<spec>-<version>.jsonl")
    p.add_argument("--searches", type=int, default=50, help="questions to time search on (50)")
    p.add_argument("--answers", type=int, default=20, help="questions to time answers on (20)")
    p.add_argument("-k", type=int, default=5, help="sections per question (default 5)")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama model (default {DEFAULT_MODEL})")
    p.add_argument("--ollama-url", default=OLLAMA_URL, help=f"default: {OLLAMA_URL}")
    p.add_argument("--data-dir", type=Path, default=Path("data"), help="default: ./data")
    p.set_defaults(func=run_latency)

    p = commands.add_parser(
        "eval-answers", help="ask the model every test question and report where answers came from"
    )
    p.add_argument("spec", help="spec number, e.g. 38.300")
    p.add_argument("--version", required=True, help="archive version code, e.g. j50")
    p.add_argument("--testset", type=Path, help="default: ./testset/<spec>-<version>.jsonl")
    p.add_argument("-k", type=int, default=5, help="sections to give the model (default 5)")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama model (default {DEFAULT_MODEL})")
    p.add_argument("--ollama-url", default=OLLAMA_URL, help=f"default: {OLLAMA_URL}")
    p.add_argument("--limit", type=int, help="only the first N questions (for a quick trial)")
    p.add_argument("--whole-sections", action="store_true", help=WHOLE_HELP)
    p.add_argument("--data-dir", type=Path, default=Path("data"), help="default: ./data")
    p.set_defaults(func=run_eval_answers)

    p = commands.add_parser("judge", help="grade saved answers with a second model")
    p.add_argument("spec", help="spec number, e.g. 38.300")
    p.add_argument("--version", required=True, help="archive version code, e.g. j50")
    p.add_argument("--testset", type=Path, help="default: ./testset/<spec>-<version>.jsonl")
    p.add_argument("--labels", type=Path, help="human labels (default: next to the test set)")
    p.add_argument("-k", type=int, default=5, help="k the answers were made with (default 5)")
    p.add_argument("--model", default=DEFAULT_MODEL, help="the model that wrote the answers")
    p.add_argument("--judge-model", default=JUDGE_MODEL, help=f"default {JUDGE_MODEL}")
    p.add_argument("--whole-sections", action="store_true", help="grade the --whole-sections run")
    p.add_argument("--ollama-url", default=OLLAMA_URL, help=f"default: {OLLAMA_URL}")
    p.add_argument("--data-dir", type=Path, default=Path("data"), help="default: ./data")
    p.set_defaults(func=run_judge)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI. Returns the exit code: 0 on success, 1 on a reported error."""
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (DownloadError, ValueError) as err:  # expected failures: say what, without a traceback
        print(f"error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
