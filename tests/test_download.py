import io
import urllib.error
import zipfile

import pytest

from specrag import download
from specrag.download import DownloadError, download_spec, extract_docx, spec_url


def make_zip_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("38300-j50.docx", b"fake docx bytes")
    return buf.getvalue()


class BrokenResponse(io.BytesIO):
    """A response that dies halfway through, like a dropped connection."""

    def read(self, size=-1):
        raise ConnectionResetError("connection dropped")


@pytest.mark.parametrize("bad_spec", ["38.300\n", " 38.300", "38.300 "])
def test_spec_url_rejects_whitespace(bad_spec):
    with pytest.raises(ValueError):
        spec_url(bad_spec, "j50")


@pytest.mark.parametrize("bad_version", ["J50", "j5", "j500", "../x", "a/b", "j50\n", ""])
def test_spec_url_rejects_bad_version(bad_version):
    with pytest.raises(ValueError):
        spec_url("38.300", bad_version)


def test_download_saves_docx_and_leaves_no_part_file(tmp_path, monkeypatch):
    monkeypatch.setattr(
        download.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(make_zip_bytes())
    )
    docx_path = download_spec("38.300", "j50", data_dir=tmp_path)
    assert docx_path.read_bytes() == b"fake docx bytes"
    assert not list((tmp_path / "raw").glob("*.part"))


def test_interrupted_download_leaves_no_zip_to_poison_the_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(download.urllib.request, "urlopen", lambda *a, **k: BrokenResponse())
    with pytest.raises(DownloadError, match="Could not download"):
        download_spec("38.300", "j50", data_dir=tmp_path)
    assert list((tmp_path / "raw").iterdir()) == []  # no .zip and no .part left behind


def test_http_error_becomes_readable_message(tmp_path, monkeypatch):
    def fake_urlopen(*args, **kwargs):
        raise urllib.error.HTTPError("http://x", 403, "Forbidden", {}, None)

    monkeypatch.setattr(download.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(DownloadError, match="HTTP 403"):
        download_spec("38.300", "zz9", data_dir=tmp_path)


def test_network_error_becomes_readable_message(tmp_path, monkeypatch):
    def fake_urlopen(*args, **kwargs):
        raise urllib.error.URLError("no route to host")

    monkeypatch.setattr(download.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(DownloadError, match="Could not download"):
        download_spec("38.300", "j50", data_dir=tmp_path)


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
