"""Shared by the tests that check the real TS 38.300 j50 file (git-ignored, so it may be absent)."""

from pathlib import Path

import pytest

REAL_DOCX = Path(__file__).parents[1] / "data" / "raw" / "38300-j50.docx"
needs_real_spec = pytest.mark.skipif(not REAL_DOCX.exists(), reason="spec not downloaded")
