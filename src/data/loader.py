"""Dataset loading and metadata discovery for Mutagenix AI."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.utils.config import SAMPLE_DATA_DIR


@dataclass
class AssayBundle:
    """Loaded authentic viral DMS assay with matching sequence, MSA, and structure."""

    dms_id: str
    metadata: Dict[str, Any]
    wt_sequence: str
    dms_df: pd.DataFrame
    msa_path: Path
    structure_path: Path


def list_available_assays(base_dir: Path = SAMPLE_DATA_DIR) -> List[Dict[str, Any]]:
    """Discover all local assay directories containing a metadata.json manifest."""
    assays: List[Dict[str, Any]] = []
    if not base_dir.exists():
        return assays
    for manifest in sorted(base_dir.glob("*/metadata.json")):
        try:
            meta = json.loads(manifest.read_text(encoding="utf-8"))
            meta["_dir"] = str(manifest.parent)
            assays.append(meta)
        except Exception:
            continue
    return assays


def load_assay_bundle(assay_dir: str | Path) -> AssayBundle:
    """Load an assay bundle (metadata, WT FASTA/sequence, DMS CSV, MSA, PDB)."""
    adir = Path(assay_dir)
    manifest_path = adir / "metadata.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing metadata.json in assay directory: {adir}")

    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    dms_path = adir / meta["dms_file"]
    if not dms_path.exists() and (adir / f"{meta['dms_file']}.gz").exists():
        dms_path = adir / f"{meta['dms_file']}.gz"

    msa_path = adir / meta["msa_file"]
    if not msa_path.exists():
        if (adir / f"{meta['msa_file']}.gz").exists():
            msa_path = adir / f"{meta['msa_file']}.gz"
        elif meta["msa_file"].endswith(".gz") and (adir / meta["msa_file"][:-3]).exists():
            msa_path = adir / meta["msa_file"][:-3]

    structure_path = adir / meta["structure_file"]

    if not dms_path.exists():
        raise FileNotFoundError(f"DMS CSV file not found: {dms_path}")
    if not msa_path.exists():
        raise FileNotFoundError(f"MSA file not found: {msa_path}")
    if not structure_path.exists():
        raise FileNotFoundError(f"Structure file not found: {structure_path}")

    dms_df = pd.read_csv(dms_path)

    # Load wild-type sequence (prefer explicit field, else read wt_fasta file)
    if meta.get("wt_sequence"):
        wt_seq = str(meta["wt_sequence"]).strip().upper()
    elif meta.get("wt_fasta") and (adir / meta["wt_fasta"]).exists():
        lines = (adir / meta["wt_fasta"]).read_text(encoding="utf-8").splitlines()
        wt_seq = "".join(ln.strip() for ln in lines if ln.strip() and not ln.startswith(">")).upper()
    else:
        raise ValueError(f"No wild-type sequence defined in {manifest_path}.")

    return AssayBundle(
        dms_id=meta.get("dms_id", adir.name),
        metadata=meta,
        wt_sequence=wt_seq,
        dms_df=dms_df,
        msa_path=msa_path,
        structure_path=structure_path,
    )


def infer_wt_sequence_from_dms(df: pd.DataFrame, mutation_col: str = "mutant", seq_col: str = "mutated_sequence") -> Optional[str]:
    """Reconstruct the wild-type sequence from a single-mutant ProteinGym DMS row."""
    if mutation_col not in df.columns or seq_col not in df.columns:
        return None
    for _, row in df.iterrows():
        mut = str(row[mutation_col]).strip()
        if ":" in mut or not mut:
            continue
        wt = mut[0].upper()
        try:
            pos = int(mut[1:-1])
        except ValueError:
            continue
        mut_seq = str(row[seq_col]).strip().upper()
        if 1 <= pos <= len(mut_seq):
            seq_list = list(mut_seq)
            seq_list[pos - 1] = wt
            return "".join(seq_list)
    return None
