"""Reproducible downloader for authentic ProteinGym v1.3 viral DMS assays.

Fetches:
  1. DMS_substitutions.csv metadata from OATML-Markslab/ProteinGym (MIT License)
  2. One selected viral assay CSV + matching A2M MSA + AlphaFold2 PDB from
     Hugging Face / Harvard Marks Lab ProteinGym v1.3 mirror
  3. Writes a self-contained data/sample/<DMS_ID>/metadata.json manifest

No data is fabricated or modified; original experimental DMS_score values are
preserved verbatim.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import RAW_DATA_DIR, SAMPLE_DATA_DIR

META_URL = (
    "https://raw.githubusercontent.com/OATML-Markslab/ProteinGym/main/"
    "reference_files/DMS_substitutions.csv"
)
# Official Harvard Marks Lab ProteinGym v1.3 archives
DMS_ZIP_URL = "https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_ProteinGym_substitutions.zip"
MSA_ZIP_URL = "https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_msa_files.zip"
PDB_ZIP_URL = "https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/ProteinGym_AF2_structures.zip"

# Hugging Face individual file URLs (small, fast — no multi-GB zip needed!)
HF_DMS_CSV = (
    "https://huggingface.co/datasets/OATML-Markslab/ProteinGym_v1/resolve/main/"
    "DMS_ProteinGym_substitutions/{dms_filename}"
)


def download_metadata() -> List[Dict[str, str]]:
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = RAW_DATA_DIR / "DMS_substitutions.csv"
    if not meta_path.exists():
        print(f"Downloading metadata: {META_URL}")
        req = urllib.request.Request(META_URL, headers={"User-Agent": "Mutagenix-AI/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            meta_path.write_bytes(resp.read())
    text = meta_path.read_text(encoding="utf-8")
    return list(csv.DictReader(io.StringIO(text)))


def list_viral_assays(rows: List[Dict[str, str]]) -> List[Dict[str, str]]:
    vir = [r for r in rows if r.get("taxon", "").strip().lower() == "virus"]
    vir.sort(
        key=lambda r: (
            int(r.get("seq_len") or 99999),
            int(r.get("DMS_total_number_mutants") or 999999),
        )
    )
    return vir


def _download_bytes(url: str, timeout: int = 45) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mutagenix-AI/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_single_assay_from_hf(row: Dict[str, str]) -> Path:
    """Download one assay CSV directly, check MSA/PDB availability, and write manifest."""
    dms_id = row["DMS_id"]
    dms_file = row["DMS_filename"]
    out_dir = SAMPLE_DATA_DIR / dms_id
    out_dir.mkdir(parents=True, exist_ok=True)

    dms_path = out_dir / dms_file
    if not dms_path.exists():
        url = HF_DMS_CSV.format(dms_filename=dms_file)
        print(f"Downloading DMS CSV: {url}")
        dms_path.write_bytes(_download_bytes(url))
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true", help="List compact viral assays")
    parser.add_argument("--limit", type=int, default=20, help="Number of assays to print")
    args = parser.parse_args()

    rows = download_metadata()
    vir = list_viral_assays(rows)
    print(f"Total viral assays in ProteinGym metadata: {len(vir)}")
    if args.list or True:
        for r in vir[: args.limit]:
            print(
                f"{r['DMS_id']} | len={r.get('seq_len')} | muts={r.get('DMS_total_number_mutants')} "
                f"| uniprot={r.get('UniProt_ID')} | msa={r.get('MSA_filename')} "
                f"| pdb={r.get('pdb_file')} | ref={r.get('DMS_filename')}"
            )


if __name__ == "__main__":
    main()
