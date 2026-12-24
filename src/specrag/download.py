"""Download a 3GPP specification from the public archive and extract its .docx."""

import http.client
import re
import shutil
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ARCHIVE = "https://www.3gpp.org/ftp/Specs/archive"
SPEC_RE = re.compile(r"(\d{2})\.(\d{3})")  # used with fullmatch: "38.300"
VERSION_RE = re.compile(r"[a-z0-9]{3}")  # used with fullmatch: "j50" = Release 19, v5.0


class DownloadError(Exception):
    """The spec could not be downloaded. The message says why, in plain words."""


def check_spec_version(spec: str, version: str) -> tuple[str, str]:
    """Validate a spec number and version code. Returns (series, number), e.g. ("38", "300").

    Every command calls this first, so odd input (such as "../x") never reaches a file path.
    """
    # fullmatch (not match + "$"): "$" would also accept a trailing newline.
    match = SPEC_RE.fullmatch(spec)
    if not match:
        raise ValueError(f"Spec number must look like '38.300', got {spec!r}")
    if not VERSION_RE.fullmatch(version):
        raise ValueError(f"Version must be 3 lowercase letters/digits like 'j50', got {version!r}")
    return match.groups()


def spec_url(spec: str, version: str) -> str:
    """Build the archive URL, e.g. ("38.300", "j50") -> .../38_series/38.300/38300-j50.zip."""
    series, number = check_spec_version(spec, version)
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


def _fetch(url: str, dest: Path) -> None:
    """Download url to dest atomically: write dest.part first, rename only when complete."""
    part = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "specrag/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, part.open("wb") as f:
            shutil.copyfileobj(response, f)  # streams in blocks, not all in memory
        part.replace(dest)  # atomic: dest is either missing or complete, never half-written
    except urllib.error.HTTPError as err:
        raise DownloadError(
            f"Server answered HTTP {err.code} for {url}. Does that version exist?"
        ) from err
    except (OSError, http.client.HTTPException) as err:
        # OSError covers URLError, timeouts and dropped connections; HTTPException covers
        # a response cut short (IncompleteRead). HTTPError was handled above.
        raise DownloadError(f"Could not download {url}: {err!r}") from err
    finally:
        part.unlink(missing_ok=True)  # clean up after any failure or Ctrl-C


def download_spec(spec: str, version: str, data_dir: Path = Path("data")) -> Path:
    """Download (if not cached) and return the path of the spec's .docx file."""
    url = spec_url(spec, version)  # validates the inputs before touching the disk
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / url.rsplit("/", 1)[1]

    cached = zip_path.exists()
    if cached:
        print(f"Using cached {zip_path}")
    else:
        print(f"Downloading {url}")
        _fetch(url, zip_path)

    try:
        return extract_docx(zip_path, raw_dir)
    except zipfile.BadZipFile as err:
        zip_path.unlink(missing_ok=True)  # never keep a broken file in the cache
        if not cached:  # we just downloaded it: the server sent something that is not a zip
            raise DownloadError(f"{url} did not return a valid zip file") from err
        print("The cached file was not a valid zip; downloading it again")
        return download_spec(spec, version, data_dir)
