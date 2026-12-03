"""Download the public datasets used to pre-train the Stress Buddies models.

    uv run python scripts/download_data.py               # everything
    uv run python scripts/download_data.py duolingo      # one dataset

Files land in data/raw/<dataset>/ and are checked against a known MD5.
"""

from __future__ import annotations

import argparse
import hashlib
import zipfile
from dataclasses import dataclass
from pathlib import Path

import requests
from tqdm import tqdm

from stressbuddies.paths import RAW


@dataclass(frozen=True)
class RemoteFile:
    description: str
    url: str
    dest: Path
    md5: str
    extract: str | None = None  # member to pull out of a zip archive


_GOEMOTIONS_URL = "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/"
_GOEMOTIONS_MD5 = {"train.tsv": "83a206cc5aa2fa9749ee45675f866d03", "dev.tsv": "8820aa4fd13c5dee1b55c2893aad1232",
                   "test.tsv": "8c3482a12f52ff56429a5d178257be09", "emotions.txt": "e0e6d342e661e202e3a0f241db907512"}

DATASETS: dict[str, list[RemoteFile]] = {
    "duolingo": [RemoteFile(
        description="Duolingo half-life regression data (Settles & Meeder, ACL 2016), ~12.9M rows",
        # Harvard Dataverse, doi:10.7910/DVN/N8XJME
        url="https://dataverse.harvard.edu/api/access/datafile/3091087",
        dest=RAW / "duolingo" / "settles.acl16.learning_traces.13m.csv.gz",
        md5="0a1cae5eb7ad4b0bd9c0de91d74fcced",
    )],
    "assistments": [RemoteFile(
        description="ASSISTments 2009-2010 skill-builder data (corrected version), 401,756 rows",
        # Mirror used by the EduData toolkit. Official page (Google Drive links):
        # https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data
        url="http://base.ustc.edu.cn/data/ASSISTment/2009_skill_builder_data_corrected.zip",
        dest=RAW / "assistments" / "2009_skill_builder_data_corrected.zip",
        md5="1cdffa2ae641ae14160b1d0deb2b741f",
        extract="skill_builder_data_corrected.csv",
    )],
    # GoEmotions (Demszky et al., ACL 2020): 58k Reddit comments, 27 emotions + neutral; official splits
    "goemotions": [RemoteFile(description=f"GoEmotions {name}", url=_GOEMOTIONS_URL + name,
                              dest=RAW / "goemotions" / name, md5=md5)
                   for name, md5 in _GOEMOTIONS_MD5.items()],
}


def md5sum(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def download(name: str, force: bool = False) -> list[Path]:
    """Download (and unzip) every file of one dataset. Returns the paths of the usable files."""
    return [download_file(rf, force) for rf in DATASETS[name]]


def download_file(rf: RemoteFile, force: bool = False) -> Path:
    rf.dest.parent.mkdir(parents=True, exist_ok=True)

    if rf.dest.exists() and not force and md5sum(rf.dest) == rf.md5:
        print(f"[ok] {rf.dest.name} already downloaded and verified")
    else:
        print(f"[download] {rf.description}")
        tmp = rf.dest.with_name(rf.dest.name + ".part")
        with requests.get(rf.url, stream=True, timeout=60) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0)) or None
            with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True) as bar:
                for block in r.iter_content(chunk_size=1 << 20):
                    f.write(block)
                    bar.update(len(block))
        got = md5sum(tmp)
        if got != rf.md5:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"MD5 mismatch for {rf.dest.name}: got {got}, expected {rf.md5}")
        tmp.replace(rf.dest)

    if rf.extract:
        out = rf.dest.parent / rf.extract
        if force or not out.exists():
            with zipfile.ZipFile(rf.dest) as z:
                z.extract(rf.extract, rf.dest.parent)
        return out
    return rf.dest


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("datasets", nargs="*", help=f"any of {list(DATASETS)} (default: all)")
    p.add_argument("--force", action="store_true", help="re-download even if the file exists")
    args = p.parse_args(argv)
    unknown = set(args.datasets) - set(DATASETS)
    if unknown:
        p.error(f"unknown dataset(s) {sorted(unknown)}; choose from {list(DATASETS)}")
    for name in args.datasets or list(DATASETS):
        print(f"{name}: {', '.join(str(p) for p in download(name, force=args.force))}")


if __name__ == "__main__":
    main()
