"""Download and read cBioPortal study files (Cerami et al. 2012; Gao et al. 2013).

Two download routes:

* ``method="tarball"`` (default): the official study archive that the cBioPortal "Download" button
  serves (``datahub.assets.cbioportal.org/<study>.tar.gz``), extracted safely. The former S3 location
  (``cbioportal-datahub.s3.amazonaws.com``) answers 403 Forbidden as of December 2026.
* ``method="files"``: the individual files from the cBioPortal datahub repository on GitHub (large files
  via Git LFS). Useful where the archive host is blocked; very large LFS files may not be served.

Every download writes ``manifest.json`` next to the files: URLs, SHA-256 checksums, sizes and the UTC
download time, so the analysis records which data version it used (reproducibility, Sandve et al. 2013).
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import pandas as pd

TARBALL_URL = "https://datahub.assets.cbioportal.org/{study}.tar.gz"
LFS_URL = "https://media.githubusercontent.com/media/cBioPortal/datahub/master/public/{study}/{file}"
RAW_URL = "https://raw.githubusercontent.com/cBioPortal/datahub/master/public/{study}/{file}"

# files needed for the sMHN analyses; data_* files are stored in Git LFS, meta/case lists are plain text
STUDY_FILES = (
    "meta_study.txt",
    "data_clinical_patient.txt",
    "data_clinical_sample.txt",
    "data_mutations.txt",
    "data_cna.txt",
    "case_lists/cases_sequenced.txt",
    "case_lists/cases_cna.txt",
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _fetch(url: str, dest: Path, timeout: float = 600) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=timeout) as r, open(tmp, "wb") as fh:
        shutil.copyfileobj(r, fh)
    head = tmp.read_bytes()[:200]
    if head.startswith(b"version https://git-lfs"):
        tmp.unlink()
        raise RuntimeError(f"{url} returned a Git LFS pointer, not the file")
    tmp.replace(dest)


def download_study(study: str, dest_root: str | Path = "data/raw", *, method: str = "tarball",
                   files=STUDY_FILES, overwrite: bool = False) -> Path:
    """Download a cBioPortal study into ``dest_root/<study>`` and write ``manifest.json``."""
    dest = Path(dest_root) / study
    if dest.exists() and any(dest.iterdir()) and not overwrite:
        if (dest / "manifest.json").exists():
            return dest
        raise FileExistsError(f"{dest} exists but has no manifest; use overwrite=True")
    dest.mkdir(parents=True, exist_ok=True)
    entries = []
    if method == "tarball":
        url = TARBALL_URL.format(study=study)
        with tempfile.TemporaryDirectory() as tmp:
            arch = Path(tmp) / f"{study}.tar.gz"
            _fetch(url, arch)
            sha = _sha256(arch)
            extract_dir = Path(tmp) / "extract"
            extract_dir.mkdir()
            with tarfile.open(arch, "r:gz") as tf:
                tf.extractall(extract_dir, filter="data")          # refuses absolute paths and links outside
            roots = [p for p in extract_dir.iterdir() if p.is_dir()]
            src = roots[0] if len(roots) == 1 else extract_dir
            for f in files:
                if (src / f).exists():
                    (dest / f).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src / f, dest / f)
                    entries.append({"file": f, "sha256": _sha256(dest / f), "size": (dest / f).stat().st_size})
            entries.append({"archive": url, "sha256": sha})
    elif method == "files":
        for f in files:
            plain = f.startswith("meta_") or f.startswith("case_lists/")
            url = (RAW_URL if plain else LFS_URL).format(study=study, file=f)
            try:
                _fetch(url, dest / f)
            except Exception as exc:  # report and continue: the manifest says what is missing
                entries.append({"file": f, "url": url, "error": f"{type(exc).__name__}: {exc}"})
                continue
            entries.append({"file": f, "url": url, "sha256": _sha256(dest / f), "size": (dest / f).stat().st_size})
    else:
        raise ValueError("method must be 'tarball' or 'files'")
    manifest = {"study": study, "method": method,
                "downloaded_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                "files": entries}
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return dest


def read_table(path: str | Path, **kw) -> pd.DataFrame:
    """Read a cBioPortal tab-separated data file (header lines starting with '#' are skipped)."""
    return pd.read_csv(path, sep="\t", comment="#", low_memory=False, **kw)


def read_case_list(path: str | Path) -> set:
    """Sample IDs listed in a cBioPortal case list file."""
    for line in Path(path).read_text().splitlines():
        if line.startswith("case_list_ids:"):
            return {s for s in line.split(":", 1)[1].strip().split("\t") if s}
    raise ValueError(f"no case_list_ids line in {path}")
