"""Extract single authentic viral assays from ProteinGym v1.3 ZIPs via HTTP Range.

Pulls only the exact DMS CSV, A2M MSA, and AlphaFold2 PDB bytes needed for
each requested assay directly from https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/
without downloading the 1.5 GB MSA archive.
"""
from __future__ import annotations

import csv
import io
import json
import struct
import sys
import urllib.request
import zlib
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import infer_wt_sequence_from_dms
from src.utils.config import RAW_DATA_DIR, SAMPLE_DATA_DIR

DMS_ZIP = "https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_ProteinGym_substitutions.zip"
PDB_ZIP = "https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/ProteinGym_AF2_structures.zip"
MSA_ZIP = "https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_msa_files.zip"


def _range_get(url: str, start: int, end: int) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "Range": f"bytes={start}-{end}",
            "User-Agent": "Mutagenix-AI/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def _content_length(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mutagenix-AI/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return int(resp.headers["Content-Length"])


def read_remote_zip_directory(url: str) -> Dict[str, Tuple[int, int, int, int]]:
    """Return mapping: filename -> (local_header_offset, comp_size, uncomp_size, method)."""
    total = _content_length(url)
    tail_len = min(total, 131072)  # 128 KB covers EOCD + comment + ZIP64 locator
    tail = _range_get(url, total - tail_len, total - 1)

    eocd_pos = tail.rfind(b"PK\x05\x06")
    if eocd_pos == -1:
        raise RuntimeError(f"Could not find EOCD signature in {url}")

    (
        _disk,
        _cd_disk,
        _entries_disk,
        entries_total,
        cd_size,
        cd_offset,
        _comment_len,
    ) = struct.unpack_from("<HHHHIIH", tail, eocd_pos + 4)

    # Check ZIP64 locator if sentinel values present
    if cd_offset == 0xFFFFFFFF or cd_size == 0xFFFFFFFF or entries_total == 0xFFFF:
        loc_pos = tail.rfind(b"PK\x06\x07", 0, eocd_pos)
        if loc_pos == -1:
            raise RuntimeError(f"ZIP64 sentinel found without locator in {url}")
        zip64_eocd_offset = struct.unpack_from("<Q", tail, loc_pos + 8)[0]
        z64 = _range_get(url, zip64_eocd_offset, zip64_eocd_offset + 55)
        if z64[:4] != b"PK\x06\x06":
            raise RuntimeError("Invalid ZIP64 EOCD record")
        entries_total = struct.unpack_from("<Q", z64, 32)[0]
        cd_size = struct.unpack_from("<Q", z64, 40)[0]
        cd_offset = struct.unpack_from("<Q", z64, 48)[0]

    cd_bytes = _range_get(url, cd_offset, cd_offset + cd_size - 1)
    entries: Dict[str, Tuple[int, int, int, int]] = {}
    pos = 0
    while pos + 46 <= len(cd_bytes):
        if cd_bytes[pos : pos + 4] != b"PK\x01\x02":
            break
        method = struct.unpack_from("<H", cd_bytes, pos + 10)[0]
        comp_size, uncomp_size = struct.unpack_from("<II", cd_bytes, pos + 20)
        fname_len, extra_len, comment_len = struct.unpack_from("<HHH", cd_bytes, pos + 28)
        local_offset = struct.unpack_from("<I", cd_bytes, pos + 42)[0]
        fname = cd_bytes[pos + 46 : pos + 46 + fname_len].decode("utf-8", errors="replace")
        extra = cd_bytes[pos + 46 + fname_len : pos + 46 + fname_len + extra_len]

        # Parse ZIP64 extra field if needed
        if 0xFFFFFFFF in (comp_size, uncomp_size, local_offset):
            ep = 0
            while ep + 4 <= len(extra):
                hid, hlen = struct.unpack_from("<HH", extra, ep)
                data = extra[ep + 4 : ep + 4 + hlen]
                ep += 4 + hlen
                if hid == 0x0001:
                    dp = 0
                    if uncomp_size == 0xFFFFFFFF and dp + 8 <= len(data):
                        uncomp_size = struct.unpack_from("<Q", data, dp)[0]
                        dp += 8
                    if comp_size == 0xFFFFFFFF and dp + 8 <= len(data):
                        comp_size = struct.unpack_from("<Q", data, dp)[0]
                        dp += 8
                    if local_offset == 0xFFFFFFFF and dp + 8 <= len(data):
                        local_offset = struct.unpack_from("<Q", data, dp)[0]
                        dp += 8
                    break

        entries[fname] = (local_offset, comp_size, uncomp_size, method)
        pos += 46 + fname_len + extra_len + comment_len

    return entries


def fetch_zip_member(
    url: str,
    entries: Dict[str, Tuple[int, int, int, int]],
    match_suffix: str,
) -> Tuple[str, bytes]:
    matches = [k for k in entries if k.endswith(match_suffix)]
    if not matches:
        raise KeyError(f"Entry ending with '{match_suffix}' not found in {url}")
    fname = matches[0]
    local_offset, comp_size, _uncomp_size, method = entries[fname]

    lh = _range_get(url, local_offset, local_offset + 29)
    if lh[:4] != b"PK\x03\x04":
        raise RuntimeError(f"Invalid local file header for {fname}")
    lf_len, lex_len = struct.unpack_from("<HH", lh, 26)
    data_start = local_offset + 30 + lf_len + lex_len
    raw = _range_get(url, data_start, data_start + comp_size - 1)

    if method == 0:
        return fname, raw
    if method == 8:
        return fname, zlib.decompress(raw, -zlib.MAX_WBITS)
    raise RuntimeError(f"Unsupported ZIP compression method {method} for {fname}")


def inspect_msa_sizes(targets: List[str]) -> None:
    meta_rows = list(csv.DictReader((RAW_DATA_DIR / "DMS_substitutions.csv").open(encoding="utf-8")))
    row_map = {r["DMS_id"]: r for r in meta_rows}
    print("Indexing remote ProteinGym v1.3 ZIPs...")
    dms_dir = read_remote_zip_directory(DMS_ZIP)
    pdb_dir = read_remote_zip_directory(PDB_ZIP)
    msa_dir = read_remote_zip_directory(MSA_ZIP)

    for tid in targets:
        r = row_map[tid]
        msa_name = r["MSA_filename"]
        pdb_name = r["pdb_file"]
        dms_name = r["DMS_filename"]
        dms_hit = [k for k in dms_dir if k.endswith(dms_name)]
        pdb_hit = [k for k in pdb_dir if k.endswith(pdb_name)]
        msa_hit = [k for k in msa_dir if k.endswith(msa_name)]
        msz = msa_dir[msa_hit[0]][1] / 1e6 if msa_hit else -1
        psz = pdb_dir[pdb_hit[0]][1] / 1e3 if pdb_hit else -1
        dsz = dms_dir[dms_hit[0]][1] / 1e3 if dms_hit else -1
        print(f"{tid}: DMS={dsz:.1f}KB PDB={psz:.1f}KB MSA_comp={msz:.2f}MB (msa={msa_name})")


def download_assays(targets: List[Tuple[str, str, str]]) -> None:
    """Download each (dms_id, display_name, virus_short) into data/sample/<dms_id>/."""
    import pandas as pd

    meta_rows = list(csv.DictReader((RAW_DATA_DIR / "DMS_substitutions.csv").open(encoding="utf-8")))
    row_map = {r["DMS_id"]: r for r in meta_rows}

    print("Reading remote ZIP central directories...")
    dms_dir = read_remote_zip_directory(DMS_ZIP)
    pdb_dir = read_remote_zip_directory(PDB_ZIP)
    msa_dir = read_remote_zip_directory(MSA_ZIP)

    for dms_id, display_name, virus_short in targets:
        r = row_map[dms_id]
        out_dir = SAMPLE_DATA_DIR / dms_id
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"\nFetching {dms_id} ({display_name})...")
        _, dms_bytes = fetch_zip_member(DMS_ZIP, dms_dir, r["DMS_filename"])
        dms_path = out_dir / r["DMS_filename"]
        dms_path.write_bytes(dms_bytes)
        print(f"  Saved DMS CSV: {dms_path.name} ({len(dms_bytes)/1e3:.1f} KB)")

        _, pdb_bytes = fetch_zip_member(PDB_ZIP, pdb_dir, r["pdb_file"])
        pdb_path = out_dir / r["pdb_file"]
        pdb_path.write_bytes(pdb_bytes)
        print(f"  Saved AF2 PDB: {pdb_path.name} ({len(pdb_bytes)/1e3:.1f} KB)")

        _, msa_bytes = fetch_zip_member(MSA_ZIP, msa_dir, r["MSA_filename"])
        msa_path = out_dir / r["MSA_filename"]
        msa_path.write_bytes(msa_bytes)
        print(f"  Saved MSA A2M: {msa_path.name} ({len(msa_bytes)/1e6:.2f} MB)")

        df = pd.read_csv(dms_path)
        wt_seq = infer_wt_sequence_from_dms(df) or ""
        if not wt_seq:
            raise RuntimeError(f"Could not infer wild-type sequence for {dms_id}")

        fasta_path = out_dir / f"{dms_id}_wt.fasta"
        fasta_path.write_text(f">{dms_id}|WT\n{wt_seq}\n", encoding="utf-8")

        manifest = {
            "dms_id": dms_id,
            "protein_name": display_name,
            "virus_short": virus_short,
            "uniprot_id": r.get("UniProt_ID", ""),
            "source": "ProteinGym v1.3 (OATML-Markslab)",
            "source_url": "https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/",
            "license": "MIT (ProteinGym benchmark)",
            "primary_author": r.get("first_author", ""),
            "year": r.get("year", ""),
            "title": r.get("title", ""),
            "selection_type": r.get("coarse_selection_type", ""),
            "dms_file": r["DMS_filename"],
            "msa_file": r["MSA_filename"],
            "structure_file": r["pdb_file"],
            "wt_fasta": fasta_path.name,
            "wt_sequence": wt_seq,
            "reported_seq_len": int(r.get("seq_len") or len(wt_seq)),
            "reported_num_mutants": int(r.get("DMS_total_number_mutants") or len(df)),
        }
        (out_dir / "metadata.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"  Wrote metadata.json (WT length={len(wt_seq)}, rows={len(df)})")


if __name__ == "__main__":
    download_assays(
        [
            ("TAT_HV1BR_Fernandes_2016", "HIV-1 Tat Transactivator (BRU strain)", "HIV-1 Tat"),
            ("REV_HV1H2_Fernandes_2016", "HIV-1 Rev Regulatory Protein (HXB2 strain)", "HIV-1 Rev"),
            ("R1AB_SARS2_Flynn_2022", "SARS-CoV-2 Main Protease (Mpro / 3CLpro)", "SARS-CoV-2 Mpro"),
        ]
    )
