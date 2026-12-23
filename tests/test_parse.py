import pytest

from specrag.parse import parse_heading

# Every input below is a real heading from TS 38.300 j50.


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1\tScope", ("1", "Scope")),
        ("4.3.1.1\tNG User Plane", ("4.3.1.1", "NG User Plane")),
        ("A.1\tPDU Session Establishment", ("A.1", "PDU Session Establishment")),
        # 3GPP inserts later clauses with a letter suffix
        ("16.3.3a\tSlice-based cell reselection", ("16.3.3a", "Slice-based cell reselection")),
        (
            "16.10.6.5A\tReception of MBS Broadcast data",
            ("16.10.6.5A", "Reception of MBS Broadcast data"),
        ),
        # annex headings: the title is on the second line
        ("Annex A (informative):\nQoS Handling in RAN", ("Annex A", "QoS Handling in RAN")),
        (
            "Annex F (normative):\nUse and structure of the I-RNTI",
            ("Annex F", "Use and structure of the I-RNTI"),
        ),
    ],
)
def test_parse_heading(text, expected):
    assert parse_heading(text) == expected


def test_unnumbered_heading_returns_none():
    assert parse_heading("Foreword") is None
