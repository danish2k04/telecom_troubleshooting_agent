"""Command-line interface: `specrag ingest 38.300 --version j50`."""

import argparse
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path

from specrag.chunk import Chunk, write_jsonl
from specrag.download import DownloadError, download_spec
from specrag.parse import MAX_WORDS, Section, parse_docx, sections_to_chunks


def chunks_path(data_dir: Path, spec: str, version: str) -> Path:
    """Where chunks are saved, e.g. data/chunks/38300-j50.jsonl."""
    return data_dir / "chunks" / f"{spec.replace('.', '')}-{version}.jsonl"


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="specrag", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("ingest", help="download a 3GPP spec and save it as chunks (.jsonl)")
    p.add_argument("spec", help="spec number, e.g. 38.300")
    p.add_argument("--version", required=True, help="archive version code, e.g. j50 (Release 19)")
    p.add_argument("--data-dir", type=Path, default=Path("data"), help="default: ./data")
    p.add_argument(
        "--max-words",
        type=int,
        default=MAX_WORDS,
        help=f"split sections longer than this (default {MAX_WORDS})",
    )
    p.set_defaults(func=ingest)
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
