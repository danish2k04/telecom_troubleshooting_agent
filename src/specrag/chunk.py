"""The Chunk data type and reading/writing chunks as JSON Lines (.jsonl)."""

import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    """One searchable piece of a specification."""

    id: str  # unique and stable, built by make_id(), e.g. "38.300@j50#9.2.3.5.2:2"
    spec: str  # e.g. "38.300"
    version: str  # e.g. "j50"
    section: str  # the clause to cite: "4.3.1.1", "A.1", or "A" for the annex itself
    title: str  # e.g. "NG User Plane"
    path: str  # breadcrumb: "4 Overall ... > 4.3 Network Interfaces > 4.3.1 NG Interface"
    part: int  # 1-based piece number when a long section was split (1 if not split)
    n_parts: int  # how many pieces the section was split into (1 if not split)
    text: str  # body text, tables already converted to readable lines


def chunks_path(data_dir: Path, spec: str, version: str) -> Path:
    """Where chunks are saved, e.g. data/chunks/38300-j50.jsonl."""
    return data_dir / "chunks" / f"{spec.replace('.', '')}-{version}.jsonl"


def search_text(chunk: Chunk) -> str:
    """The text both search methods index: the title (a strong hint) followed by the body."""
    return f"{chunk.title}\n{chunk.text}"


def make_id(spec: str, version: str, section: str, part: int = 1, n_parts: int = 1) -> str:
    """Build a chunk id. Unsplit sections have no suffix; split ones end in ':<part>'."""
    if not 1 <= part <= n_parts:
        raise ValueError(f"part must be between 1 and n_parts, got part={part}, n_parts={n_parts}")
    base = f"{spec}@{version}#{section}"
    return base if n_parts == 1 else f"{base}:{part}"


def parent_section(section: str) -> str | None:
    """Return the section one level up, or None for a top-level clause.

    "4.3.1.1" -> "4.3.1", "A.1" -> "A", "16.3.3a" -> "16.3", "4" -> None.
    Works from the number alone, because heading styles do not reflect depth in annexes.
    """
    head, dot, _ = section.rpartition(".")
    return head if dot else None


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
