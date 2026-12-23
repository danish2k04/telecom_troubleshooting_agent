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
    """Write one JSON object per line. Returns how many chunks were written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            # ensure_ascii=False keeps characters like π readable in the file.
            f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: Path) -> Iterator[Chunk]:
    """Read chunks back from a .jsonl file, one at a time."""
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield Chunk(**json.loads(line))
