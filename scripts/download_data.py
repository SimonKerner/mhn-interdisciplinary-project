"""Download the two IDP studies from cBioPortal into data/raw/<study>/ (with manifest.json).

Run: python scripts/download_data.py [--method tarball|files]

The default "tarball" route is the official study archive. "files" downloads the individual files from the
cBioPortal datahub on GitHub; it is a fallback where the archive host is blocked, but very large Git LFS files
(the 232 MB TCGA-LUAD mutation table) may not be served that way.
"""
from __future__ import annotations

import argparse
import json

from smhn.data.cbioportal import download_study

STUDIES = ("luad_tcga_pan_can_atlas_2018", "brca_metabric")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="tarball", choices=["tarball", "files"])
    ap.add_argument("--dest", default="data/raw")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    for s in STUDIES:
        d = download_study(s, a.dest, method=a.method, overwrite=a.overwrite)
        m = json.loads((d / "manifest.json").read_text())
        missing = [e["file"] for e in m["files"] if "error" in e]
        print(f"{s}: {d} (downloaded {m['downloaded_utc']})" + (f"; MISSING {missing}" if missing else ""))


if __name__ == "__main__":
    main()
