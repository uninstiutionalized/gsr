"""Pinned StuPASE model source for GSR training and inference."""
import hashlib
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "reference/pase"
COMMIT = "45614efae73dc49bf36018d1ca6a9319b3050038"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def check_source():
    if not (SOURCE / "stupase/models/flow/cfm.py").is_file():
        raise FileNotFoundError("Run git submodule update --init reference/pase from the GSR root")
    if (SOURCE / ".git").exists():
        sha = subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip()
        if sha != COMMIT:
            raise ValueError(f"Expected Cisco PASE {COMMIT}, found {sha}")
