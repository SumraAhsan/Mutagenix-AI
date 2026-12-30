"""One-shot local setup helper for Mutagenix AI v1.2.0:
1. Populates data/raw & data/sample (compressing >10 MB .a2m -> .a2m.gz so every file < 25 MB)
2. Installs dependencies if needed and runs pytest
3. Builds C:\\Users\\T14s\\.gemini\\antigravity\\scratch\\Mutagenix-AI-v1.2.0.zip
"""
from __future__ import annotations

import gzip
import pathlib
import subprocess
import sys
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent
SCRATCH = ROOT.parent


def populate_data() -> None:
    target_data = ROOT / "data"
    if (target_data / "sample" / "TAT_HV1BR_Fernandes_2016" / "metadata.json").exists():
        print("Sample data already present in v1.2.0.")
        return

    # Prefer extracting data/ from an existing Mutagenix-AI zip in scratch (instant, offline)
    zips = sorted(SCRATCH.glob("Mutagenix-AI-v1.*.zip"), reverse=True)
    if zips:
        src_zip = zips[0]
        print(f"Extracting authentic sample data from {src_zip.name}...")
        with zipfile.ZipFile(src_zip, "r") as zf:
            for member in zf.namelist():
                if "/data/" not in member and not member.startswith("Mutagenix-AI/data/"):
                    continue
                rel = member.split("Mutagenix-AI/", 1)[-1]
                if not rel or rel.endswith("/"):
                    continue
                raw_bytes = zf.read(member)
                dest = ROOT / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.suffix.lower() == ".a2m" and len(raw_bytes) > 10 * 1024 * 1024:
                    gz_dest = dest.with_suffix(".a2m.gz")
                    with gzip.open(gz_dest, "wb", compresslevel=6) as fz:
                        fz.write(raw_bytes)
                    print(f"  Compressed {dest.name} -> {gz_dest.name} ({gz_dest.stat().st_size/1e6:.2f} MB)")
                else:
                    dest.write_bytes(raw_bytes)
        return

    print("No local zip found; fetching all 3 viral assays from ProteinGym v1.3...")
    subprocess.check_call([sys.executable, str(ROOT / "src" / "data" / "fetch_single_assay.py")])


def build_zip() -> None:
    out = SCRATCH / "Mutagenix-AI-v1.2.0.zip"
    skip_dirs = {".venv", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "extracted", "custom_uploads"}
    skip_exts = {".pyc", ".pyo", ".tmp", ".log", ".db"}
    count = 0
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(ROOT.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(ROOT)
            if any(part in skip_dirs for part in rel.parts):
                continue
            if p.suffix.lower() in skip_exts or p.name == "prepare_v120.py":
                continue
            zf.write(p, pathlib.Path("Mutagenix-AI") / rel)
            count += 1
    with zipfile.ZipFile(out, "r") as zf:
        bad = zf.testzip()
    print(f"ZIP OK: {bad is None} | Files: {count} | Size: {out.stat().st_size / 1e6:.2f} MB | Path: {out}")


if __name__ == "__main__":
    populate_data()
    print("\nRunning pytest suite...")
    rc = subprocess.call([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", str(ROOT / "tests"), "-v"])
    if rc != 0:
        raise SystemExit(rc)
    build_zip()
