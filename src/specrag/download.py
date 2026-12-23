"""Download a 3GPP specification from the public archive and extract its .docx."""

import re
import urllib.request
import zipfile
from pathlib import Path

ARCHIVE = "https://www.3gpp.org/ftp/Specs/archive"
SPEC_RE = re.compile(r"^(\d{2})\.(\d{3})$")


def spec_url(spec: str, version: str) -> str:
    """Build the archive URL, e.g. ("38.300", "j50") -> .../38_series/38.300/38300-j50.zip."""
    match = SPEC_RE.match(spec)
    if not match:
        raise ValueError(f"Spec number must look like '38.300', got {spec!r}")
    series, number = match.groups()
    return f"{ARCHIVE}/{series}_series/{spec}/{series}{number}-{version}.zip"


def extract_docx(zip_path: Path, out_dir: Path) -> Path:
    """Copy the single .docx inside the zip to out_dir. Does not use extractall (untrusted zip)."""
    with zipfile.ZipFile(zip_path) as zf:
        docx_names = [n for n in zf.namelist() if n.lower().endswith(".docx")]
        if len(docx_names) != 1:
            raise ValueError(f"Expected exactly one .docx in {zip_path.name}, found {docx_names}")
        # Path(...).name drops any folder part, so a name like "../x.docx" cannot escape out_dir.
        target = out_dir / Path(docx_names[0]).name
        target.write_bytes(zf.read(docx_names[0]))
    return target


def download_spec(spec: str, version: str, data_dir: Path = Path("data")) -> Path:
    """Download (if not cached) and return the path of the spec's .docx file."""
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    url = spec_url(spec, version)
    zip_path = raw_dir / url.rsplit("/", 1)[1]

    if not zip_path.exists():
        print(f"Downloading {url}")
        request = urllib.request.Request(url, headers={"User-Agent": "specrag/0.1"})
        with urllib.request.urlopen(request, timeout=60) as response:
            zip_path.write_bytes(response.read())
    else:
        print(f"Using cached {zip_path}")

    return extract_docx(zip_path, raw_dir)
