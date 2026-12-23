"""Turn a 3GPP .docx specification into Chunks."""

import re

# "4.3.1.1<TAB>NG User Plane", "A.1<TAB>PDU Session Establishment", "16.3.3a<TAB>Slice-based ..."
# Parts after the first are digits with an optional letter suffix (3GPP inserts clauses as 16.3.3a).
NUMBERED_RE = re.compile(r"^(?P<number>(?:\d+|[A-Z])(?:\.\d+[a-zA-Z]?)*)\t(?P<title>.+)$")
# "Annex A (informative):<NEWLINE>QoS Handling in RAN"
ANNEX_RE = re.compile(r"^Annex (?P<letter>[A-Z])\s+\((?:informative|normative)\):\s*(?P<title>.+)$")


def parse_heading(text: str) -> tuple[str, str] | None:
    """Split heading text into (section number, title); None if it has no number.

    Annex headings become ("Annex A", title). Titles are whitespace-normalised.
    """
    text = text.strip()
    if match := NUMBERED_RE.match(text):
        return match["number"], " ".join(match["title"].split())
    if match := ANNEX_RE.match(text):
        return f"Annex {match['letter']}", " ".join(match["title"].split())
    return None
