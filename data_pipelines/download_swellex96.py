"""Download SWellEx-96 Event S5 (VLA, TLA, HLA-N, HLA-S) + CTDs + GPS + Bathymetry."""

from __future__ import annotations

import os
import subprocess
import tarfile
from pathlib import Path
from typing import Sequence

import requests

SWELLEX_BASE = "https://swellex96.ucsd.edu/downloads"
FILES_METADATA = [
    "sioread.m",
    "ctds.tar.gz",
    "range.tar",
    "gps.tar.gz",
    "positions_vla.txt",
    "positions_tla.txt",
    "positions_hlanorth.txt",
    "positions_hlasouth.txt",
]
FILES_AUDIO_S5 = [
    "J1312315.vla.21els.sio.gz",
    "J1312315.tla.22els.sio.gz",
    "J1312340.hla.north.sio.gz",
    "J1312340.hla.south.sio.gz",
]


def download_file(url: str, dest: Path, chunk_size: int = 1024 * 1024) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        # Quick size check against Content-Length if available
        try:
            r_head = requests.head(url, timeout=15, allow_redirects=True)
            cl = r_head.headers.get("Content-Length")
            if cl is not None and dest.stat().st_size == int(cl):
                print(f"  [skip] {dest.name} already downloaded ({dest.stat().st_size / 1e6:.1f} MB)")
                return
        except Exception:
            pass

    print(f"  [down] {url} -> {dest}", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        has_encoding = bool(r.headers.get("Content-Encoding"))
        total = int(r.headers.get("Content-Length", 0)) if not has_encoding else 0
        got = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    got += len(chunk)
        if total > 0 and got != total:
            raise IOError(f"Incomplete download {dest.name}: {got} != {total}")
    tmp.replace(dest)
    print(f"  [done] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)


def extract_archives(raw_dir: Path) -> None:
    for name, sub in [("ctds.tar.gz", "ctds"), ("range.tar", "range"), ("gps.tar.gz", "gps")]:
        arc = raw_dir / name
        out_dir = raw_dir / sub
        if out_dir.exists() and any(out_dir.iterdir()):
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(arc, "r:*") as tf:
            tf.extractall(out_dir)
        print(f"  [extract] {name} -> {out_dir}")


def download_all(raw_dir: Path, include_audio: bool = True) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for fn in FILES_METADATA:
        download_file(f"{SWELLEX_BASE}/{fn}", raw_dir / fn)
    extract_archives(raw_dir)

    bathy_csv = raw_dir / "etopo2022_swellex96.csv"
    if not bathy_csv.exists():
        bathy_url = (
            "https://coastwatch.pfeg.noaa.gov/erddap/griddap/ETOPO_2022_v1_15s.csv"
            "?z[(32.50):(32.80)][(-117.50):(-117.20)]"
        )
        download_file(bathy_url, bathy_csv)

    if include_audio:
        for fn in FILES_AUDIO_S5:
            download_file(f"{SWELLEX_BASE}/{fn}", raw_dir / fn)


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parents[1]
    download_all(repo_root / "data" / "raw" / "swellex96", include_audio=True)
