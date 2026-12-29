"""Pinned Cisco StuPASE release. This module never substitutes a missing student."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "reference/pase"
WEIGHTS = ROOT / "weights/stupase"
COMMIT = "45614efae73dc49bf36018d1ca6a9319b3050038"
REVISION = "539963f425ae201ac8c379b6480e3b182a4840ad"
HASHES = {
    "DeWavLM-R.pt": "4eb21c9e6ab9bf51fe1c24a580e6f4c8f677ad4028e3b997e462e34f17c59ccf",
    "CFM.pt": "df8e77fcc31554abb1b3481f1f4bc62688e75b9bd83081fb4d336b128f760f5e",
    "Vocoder_Mel-16k.pt": "2d38b6adfb29129a4c78f7ed030aa75f1a922f71e0fc87f2e59f2c58d04ee13b",
}
PAPER = ROOT / "reference/papers/StuPASE-Interspeech-2026.pdf"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def check_source():
    if not (SOURCE / "stupase/models/stupase.py").is_file():
        raise FileNotFoundError("Run git submodule update --init reference/pase from the GSR root")
    if (SOURCE / ".git").exists():
        sha = subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip()
        if sha != COMMIT:
            raise ValueError(f"Expected Cisco PASE {COMMIT}, found {sha}")


def check(path, sha):
    if digest(path) != sha:
        raise ValueError(f"SHA-256 mismatch: {path}")


def fetch(path, url, sha):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            part = Path(tmp) / path.name
            with urlopen(url, timeout=120) as src, part.open("wb") as dst:
                shutil.copyfileobj(src, dst, 2**20)
            check(part, sha)
            part.rename(path)
    else:
        check(path, sha)
    print("verified", path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing paper and official weights")
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    args = parser.parse_args()
    check_source()
    if args.download:
        fetch(PAPER, "https://www.isca-archive.org/interspeech_2026/rong26_interspeech.pdf",
              "3fb4bdbb92fa66e38ca498a1575a09f4a1f9c8fd9316e125fc2d2e3d436a9ef0")
        fetch(ROOT / "weights/dnsmos/sig_bak_ovr.onnx",
              "https://raw.githubusercontent.com/microsoft/DNS-Challenge/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx",
              "269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd")
    for name, sha in HASHES.items():
        if args.download:
            fetch(args.weights / name, f"https://huggingface.co/cisco-ai/stupase/resolve/{REVISION}/{name}", sha)
        else:
            check(args.weights / name, sha)
            print("verified", name)


if __name__ == "__main__":
    main()
