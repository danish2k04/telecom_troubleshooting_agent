import zipfile

import pytest

from specrag.download import extract_docx, spec_url


def test_spec_url_for_38_300():
    assert spec_url("38.300", "j50") == (
        "https://www.3gpp.org/ftp/Specs/archive/38_series/38.300/38300-j50.zip"
    )


@pytest.mark.parametrize("bad", ["38300", "38.30", "abc.def", ""])
def test_spec_url_rejects_bad_spec_number(bad):
    with pytest.raises(ValueError):
        spec_url(bad, "j50")


def test_extract_docx_keeps_only_file_name(tmp_path):
    zip_path = tmp_path / "x.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("../evil/38300-j50.docx", b"fake docx bytes")
    out = tmp_path / "out"
    out.mkdir()
    result = extract_docx(zip_path, out)
    assert result == out / "38300-j50.docx"
    assert result.read_bytes() == b"fake docx bytes"


def test_extract_docx_requires_exactly_one_docx(tmp_path):
    zip_path = tmp_path / "x.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("readme.txt", b"hi")
    with pytest.raises(ValueError):
        extract_docx(zip_path, tmp_path)
