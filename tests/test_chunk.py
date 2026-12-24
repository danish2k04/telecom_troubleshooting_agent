import json

import pytest

from specrag.chunk import Chunk, make_id, parent_section, read_jsonl, search_text, write_jsonl

# Real text from TS 38.300 j50, clause 1 "Scope".
SCOPE = Chunk(
    id="38.300@j50#1",
    spec="38.300",
    version="j50",
    section="1",
    title="Scope",
    path="1 Scope",
    part=1,
    n_parts=1,
    text=(
        "The present document provides an overview and overall description of the NG-RAN and "
        "focuses on the radio interface protocol architecture of NR connected to 5GC (E-UTRA "
        "connected to 5GC is covered in the 36 series). Details of the radio interface protocols "
        "are specified in companion specifications of the 38 series."
    ),
)


# Real heading from the spec; the text is only there to test non-ASCII characters and newlines.
UNICODE = Chunk(
    id="38.300@j50#4.3.1.1",
    spec="38.300",
    version="j50",
    section="4.3.1.1",
    title="NG User Plane",
    path="4 Overall Architecture and Functional Split > 4.3 Network Interfaces"
    " > 4.3.1 NG Interface > 4.3.1.1 NG User Plane",
    part=1,
    n_parts=1,
    text="line one\nline two π",
)


def test_make_id_without_split_has_no_suffix():
    assert make_id("38.300", "j50", "4.3.1.1") == "38.300@j50#4.3.1.1"


def test_make_id_for_split_section_ends_with_part_number():
    assert make_id("38.300", "j50", "9.2.4", part=2, n_parts=5) == "38.300@j50#9.2.4:2"


@pytest.mark.parametrize(
    ("section", "parent"),
    [
        ("4.3.1.1", "4.3.1"),
        ("4.3", "4"),
        ("4", None),
        ("A.1", "A"),  # annex subsection -> annex
        ("A", None),
        ("16.3.3a", "16.3"),  # inserted clause with a letter suffix
        ("16.10.6.5A", "16.10.6"),
    ],
)
def test_parent_section(section, parent):
    assert parent_section(section) == parent


def test_round_trip_keeps_chunks_identical(tmp_path):
    path = tmp_path / "out" / "chunks.jsonl"  # parent folder does not exist yet
    assert write_jsonl([SCOPE, UNICODE], path) == 2
    assert list(read_jsonl(path)) == [SCOPE, UNICODE]


def test_file_has_one_json_object_per_line(tmp_path):
    path = tmp_path / "chunks.jsonl"
    write_jsonl([SCOPE, UNICODE], path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2  # the newline inside the text must be escaped, not a real line break
    assert json.loads(lines[0])["section"] == "1"
    assert "π" in lines[1]  # written as the character, not as π


def test_failed_write_keeps_the_old_good_file(tmp_path):
    path = tmp_path / "chunks.jsonl"
    write_jsonl([SCOPE], path)
    good_bytes = path.read_bytes()

    def crashing_parser():
        yield UNICODE
        raise RuntimeError("parser crashed halfway")

    with pytest.raises(RuntimeError):
        write_jsonl(crashing_parser(), path)
    assert path.read_bytes() == good_bytes  # old file untouched
    assert not (tmp_path / "chunks.jsonl.tmp").exists()  # no leftovers


def test_file_uses_unix_newlines(tmp_path):
    path = tmp_path / "chunks.jsonl"
    write_jsonl([SCOPE], path)
    assert b"\r" not in path.read_bytes()


def test_bad_line_error_names_file_and_line(tmp_path):
    path = tmp_path / "chunks.jsonl"
    write_jsonl([SCOPE], path)
    with path.open("a", encoding="utf-8") as f:
        f.write('{"spec": "38.300"}\n')  # valid JSON but missing fields
    with pytest.raises(ValueError, match=r"chunks\.jsonl:2"):
        list(read_jsonl(path))


def test_chunk_is_read_only():
    with pytest.raises(AttributeError):
        SCOPE.title = "changed"


# ---------- chunk file ----------

CHUNK = Chunk("38.300@j50#1", "38.300", "j50", "1", "Scope", "1 Scope", 1, 1, "pi π")


def test_non_ascii_text_is_written_as_characters_not_escapes(tmp_path):
    path = tmp_path / "c.jsonl"
    write_jsonl([CHUNK], path)
    raw = path.read_text(encoding="utf-8")
    assert "π" in raw
    assert "\\u03c0" not in raw


def test_bad_line_error_keeps_its_cause(tmp_path):
    path = tmp_path / "c.jsonl"
    path.write_text("not json\n", encoding="utf-8")
    with pytest.raises(ValueError) as info:
        list(read_jsonl(path))
    assert info.value.__cause__ is not None


@pytest.mark.parametrize(("part", "n_parts"), [(0, 1), (2, 1), (9, 3), (1, 0)])
def test_make_id_rejects_impossible_part_numbers(part, n_parts):
    with pytest.raises(ValueError):
        make_id("38.300", "j50", "1", part, n_parts)


def test_search_text_is_title_then_body():
    chunk = Chunk("id", "38.300", "j50", "6.5", "SDAP Sublayer", "p", 1, 1, "Body text.")
    assert search_text(chunk) == "SDAP Sublayer\nBody text."
