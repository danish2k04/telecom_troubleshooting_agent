"""The Chunk data type and reading/writing chunks as JSON Lines (.jsonl)."""

import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    """One searchable piece of a specification."""

    spec: str  # e.g. "38.300"
    version: str  # e.g. "j50"
    section: str  # e.g. "4.3.1.1" or "A.1"
    title: str  # e.g. "NG User Plane"
    text: str  # body text, tables already converted to readable lines


def write_jsonl(chunks: Iterable[Chunk], path: Path) -> int:
    """Write one JSON object per line. Returns how many chunks were written.

    Atomic: data goes to a temporary file that replaces `path` only when everything was
    written. If anything fails (e.g. the parser crashes while producing chunks), an existing
    good file at `path` is left untouched.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    count = 0
    try:
        # newline="\n": same bytes on Windows and Linux (no CRLF), so file hashes and diffs match.
        with tmp.open("w", encoding="utf-8", newline="\n") as f:
            for chunk in chunks:
                # ensure_ascii=False keeps characters like π readable in the file.
                f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
                count += 1
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return count


def read_jsonl(path: Path) -> Iterator[Chunk]:
    """Read chunks back from a .jsonl file, one at a time. Errors name the file and line."""
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                yield Chunk(**json.loads(line))
            except (json.JSONDecodeError, TypeError) as err:
                raise ValueError(f"{path}:{line_no}: bad chunk line ({err})") from err
