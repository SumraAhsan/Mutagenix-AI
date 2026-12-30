"""Structural burial weighting module for AminoGrapes Model 01."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from Bio.PDB import MMCIFParser, PDBParser
from Bio.PDB.Polypeptide import protein_letters_3to1
from Bio.PDB.SASA import ShrakeRupley

from src.utils.config import (
    DEFAULT_PROBE_RADIUS,
    DEFAULT_SASA_POINTS,
    MAX_ASA_TIEN_2013,
)


@dataclass
class StructuralProfile:
    positions: np.ndarray
    residues: List[str]
    sasa: np.ndarray
    rsa: np.ndarray
    burial_weight: np.ndarray
    plddt: np.ndarray
    ca_coords: np.ndarray
    structure_source: str
    chain_id: str
    probe_radius: float
    n_points: int
    wt_sequence_length: int
    coverage_fraction: float

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "position": self.positions,
                "pdb_aa": self.residues,
                "sasa_A2": self.sasa,
                "rsa": self.rsa,
                "burial_weight": self.burial_weight,
                "plddt": self.plddt,
                "ca_x": self.ca_coords[:, 0],
                "ca_y": self.ca_coords[:, 1],
                "ca_z": self.ca_coords[:, 2],
            }
        )

    def get_burial_map(self) -> Dict[int, float]:
        return {
            int(pos): float(bw)
            for pos, bw in zip(self.positions, self.burial_weight)
            if np.isfinite(bw)
        }


def compute_structural_profile(
    structure_path: str | Path,
    wt_sequence: Optional[str] = None,
    chain_id: Optional[str] = None,
    probe_radius: float = DEFAULT_PROBE_RADIUS,
    n_points: int = DEFAULT_SASA_POINTS,
) -> StructuralProfile:
    path = Path(structure_path)
    if not path.exists():
        raise FileNotFoundError(f"Structure file not found: {path}")

    parser = MMCIFParser(QUIET=True) if path.suffix.lower() in (".cif", ".mmcif") else PDBParser(QUIET=True)
    structure = parser.get_structure(path.stem, str(path))
    model = next(structure.get_models())

    chains = list(model.get_chains())
    if not chains:
        raise ValueError(f"No chains found in structure file: {path}")

    target_chain = model[chain_id] if chain_id is not None else chains[0]
    sr = ShrakeRupley(probe_radius=float(probe_radius), n_points=int(n_points))
    sr.compute(model, level="R")

    positions: List[int] = []
    residues: List[str] = []
    sasa_vals: List[float] = []
    rsa_vals: List[float] = []
    burial_vals: List[float] = []
    plddt_vals: List[float] = []
    ca_coords: List[List[float]] = []

    for residue in target_chain.get_residues():
        if residue.id[0] != " ":
            continue
        resname = residue.get_resname().strip().upper()
        aa = protein_letters_3to1.get(resname)
        if aa is None:
            continue

        pos = int(residue.id[1])
        sasa = float(getattr(residue, "sasa", float("nan")))
        max_asa = MAX_ASA_TIEN_2013.get(aa)
        if max_asa is not None and np.isfinite(sasa):
            rsa = float(min(1.0, max(0.0, sasa / max_asa)))
            burial = float(1.0 - rsa)
        else:
            rsa = float("nan")
            burial = float("nan")

        if "CA" in residue:
            ca = residue["CA"]
            coord = [float(c) for c in ca.get_coord()]
            bfac = float(ca.get_bfactor())
        else:
            atoms = list(residue.get_atoms())
            coord = [float(c) for c in atoms[0].get_coord()] if atoms else [0.0, 0.0, 0.0]
            bfac = float(atoms[0].get_bfactor()) if atoms else float("nan")

        positions.append(pos)
        residues.append(aa)
        sasa_vals.append(sasa)
        rsa_vals.append(rsa)
        burial_vals.append(burial)
        plddt_vals.append(bfac)
        ca_coords.append(coord)

    if not positions:
        raise ValueError(f"No standard residues extracted from chain '{target_chain.id}' in {path}.")

    wt_len = len(wt_sequence) if wt_sequence else len(positions)
    coverage = len(positions) / float(wt_len) if wt_len > 0 else 0.0

    return StructuralProfile(
        positions=np.array(positions, dtype=np.int32),
        residues=residues,
        sasa=np.array(sasa_vals, dtype=np.float64),
        rsa=np.array(rsa_vals, dtype=np.float64),
        burial_weight=np.array(burial_vals, dtype=np.float64),
        plddt=np.array(plddt_vals, dtype=np.float64),
        ca_coords=np.array(ca_coords, dtype=np.float64),
        structure_source=path.name,
        chain_id=str(target_chain.id),
        probe_radius=float(probe_radius),
        n_points=int(n_points),
        wt_sequence_length=wt_len,
        coverage_fraction=min(1.0, coverage),
    )


def build_burial_array(
    structural_profile: StructuralProfile,
    wt_length: int,
    missing_strategy: str = "nan",
) -> np.ndarray:
    fill = np.nan if missing_strategy == "nan" else 1.0
    arr = np.full(wt_length, fill, dtype=np.float64)
    for pos, bw in zip(structural_profile.positions, structural_profile.burial_weight):
        idx = int(pos) - 1
        if 0 <= idx < wt_length and np.isfinite(bw):
            arr[idx] = float(bw)
    return arr
