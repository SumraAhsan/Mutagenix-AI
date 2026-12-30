"""Preprocessing and quality-control summary utilities for DMS mutation datasets."""
from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from src.aminograpes.validation import validate_mutation


def inspect_dms_dataframe(df: pd.DataFrame, wt_sequence: str, mutation_col: str = "mutant") -> Dict[str, Any]:
    """Audit a raw DMS DataFrame for size, missingness, single vs. multi-mutants, and validity."""
    total_rows = int(len(df))
    missing_counts = {col: int(df[col].isna().sum()) for col in df.columns}
    has_dms_score = "DMS_score" in df.columns
    dms_non_null = int(df["DMS_score"].notna().sum()) if has_dms_score else 0

    single_count = 0
    multi_count = 0
    duplicate_muts = int(df[mutation_col].duplicated().sum()) if mutation_col in df.columns else 0

    if mutation_col in df.columns:
        for val in df[mutation_col].dropna().astype(str):
            if ":" in val:
                multi_count += 1
            else:
                single_count += 1

    # Quick validity check sample (or full if <= 5000 rows)
    check_df = df if total_rows <= 5000 else df.head(2000)
    valid_checked = 0
    if mutation_col in check_df.columns:
        for val in check_df[mutation_col].dropna().astype(str):
            if validate_mutation(val, wt_sequence).is_valid:
                valid_checked += 1

    return {
        "total_rows": total_rows,
        "columns": list(df.columns),
        "missing_counts": missing_counts,
        "has_dms_score": has_dms_score,
        "dms_score_available": dms_non_null,
        "dms_score_missing": total_rows - dms_non_null if has_dms_score else total_rows,
        "single_mutants": single_count,
        "multi_mutants": multi_count,
        "duplicate_mutations": duplicate_muts,
        "sample_checked": int(len(check_df)),
        "sample_valid": valid_checked,
    }


def preprocess_dms_dataframe(
    df: pd.DataFrame,
    mutation_col: str = "mutant",
    dms_score_col: str = "DMS_score",
    deduplicate: bool = True,
    single_mutants_only: bool = False,
) -> pd.DataFrame:
    """Clean a DMS DataFrame while preserving authentic experimental measurements."""
    cleaned = df.copy()
    if mutation_col not in cleaned.columns:
        raise ValueError(f"Required mutation column '{mutation_col}' not found in dataset.")

    cleaned[mutation_col] = cleaned[mutation_col].astype(str).str.strip()
    cleaned = cleaned[cleaned[mutation_col].ne("") & cleaned[mutation_col].ne("nan")]

    if single_mutants_only:
        cleaned = cleaned[~cleaned[mutation_col].str.contains(":", na=False)]

    if dms_score_col in cleaned.columns:
        cleaned[dms_score_col] = pd.to_numeric(cleaned[dms_score_col], errors="coerce")

    if deduplicate:
        cleaned = cleaned.drop_duplicates(subset=[mutation_col], keep="first")

    return cleaned.reset_index(drop=True)


def compute_amino_acid_composition(sequence: str) -> pd.DataFrame:
    """Calculate exact amino-acid counts and percentages for a protein sequence."""
    seq = (sequence or "").strip().upper()
    total = len(seq)
    from src.utils.config import AA_CLASS, AA_FULL_NAME, STANDARD_AA

    rows = []
    for aa in STANDARD_AA:
        count = seq.count(aa)
        pct = (100.0 * count / total) if total > 0 else 0.0
        rows.append(
            {
                "AA": aa,
                "Name": AA_FULL_NAME[aa],
                "Class": AA_CLASS[aa],
                "Count": count,
                "Percentage": round(pct, 2),
            }
        )
    return pd.DataFrame(rows)
