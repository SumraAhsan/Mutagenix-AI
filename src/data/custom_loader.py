"""Custom user dataset loader, viral catalog reader, and benchmark CSV parsers.

Supports:
  1. Reading all 31 ProteinGym v1.3 viral assays from DMS_substitutions.csv
  2. Loading user-uploaded mutation CSVs (+ optional WT FASTA, MSA A2M/FASTA,
     precomputed .npy MSA weights, and AlphaFold2/PDB 3D structures)
  3. Loading optional Afrium AminoGrapes reproduction CSV outputs:
     - aminograpes_viral_per_assay.csv
     - official_viral_spearman_all_models.csv
"""
from __future__ import annotations

import io
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.aminograpes.evolutionary import (
    EvolutionaryProfile,
    load_evolutionary_profile_from_msa,
    profile_to_dataframe,
)
from src.aminograpes.scoring import AminoGrapesModel
from src.aminograpes.structural import StructuralProfile, compute_structural_profile
from src.aminograpes.validation import clean_sequence, validate_mutation, validate_sequence
from src.analysis.evaluation import evaluate_predictions
from src.analysis.ranking import compute_score_summary, rank_mutations
from src.data.loader import AssayBundle, infer_wt_sequence_from_dms, list_available_assays
from src.data.preprocessing import preprocess_dms_dataframe
from src.utils.config import (
    AA_TO_IDX,
    CORE_METHOD,
    DEFAULT_EPSILON,
    DEFAULT_PROBE_RADIUS,
    DEFAULT_THETA,
    METHOD_DOI,
    PROJECT_NAME,
    PROJECT_OWNER,
    PROJECT_VERSION,
    RAW_DATA_DIR,
    SAMPLE_DATA_DIR,
)

MUTATION_COL_CANDIDATES = ["mutant", "mutation", "variant", "substitution"]
EXP_SCORE_COL_CANDIDATES = ["DMS_score", "dms_score", "experimental_score", "fitness", "exp_score"]
PRED_SCORE_COL_CANDIDATES = ["predicted_score", "aminograpes", "aminograpes_score", "score", "pred_score"]
DMS_BIN_COL_CANDIDATES = ["DMS_score_bin", "dms_score_bin", "label", "binary_label"]


def _detect_column(columns: List[str], candidates: List[str]) -> Optional[str]:
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand in columns:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def load_viral_catalog(
    meta_csv_path: Path = RAW_DATA_DIR / "DMS_substitutions.csv",
    sample_dir: Path = SAMPLE_DATA_DIR,
) -> pd.DataFrame:
    """Return the official 31-assay ProteinGym v1.3 viral catalog with local availability flags."""
    if not meta_csv_path.exists():
        return pd.DataFrame()
    df = pd.read_csv(meta_csv_path)
    if "taxon" not in df.columns:
        return pd.DataFrame()
    vir = df[df["taxon"].astype(str).str.strip().str.lower() == "virus"].copy()
    local_ids = {rec["dms_id"] for rec in list_available_assays(sample_dir)}
    vir["Local Status"] = vir["DMS_id"].apply(
        lambda x: "Bundled sample" if x in local_ids else "Available via ProteinGym"
    )
    sort_cols = [c for c in ["seq_len", "DMS_total_number_mutants"] if c in vir.columns]
    if sort_cols:
        vir = vir.sort_values(sort_cols, ascending=True)
    return vir.reset_index(drop=True)


def make_sample_upload_template_csv() -> bytes:
    """Generate a minimal CSV template showing expected column names for custom uploads."""
    template = pd.DataFrame(
        {
            "mutant": ["M1A", "E2D", "P3G"],
            "DMS_score": ["", "", ""],
            "DMS_score_bin": ["", "", ""],
        }
    )
    return template.to_csv(index=False).encode("utf-8")


def parse_uploaded_csv_columns(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """Auto-detect standard mutation, experimental, and predicted score columns."""
    cols = list(df.columns)
    return {
        "mutation_col": _detect_column(cols, MUTATION_COL_CANDIDATES),
        "exp_score_col": _detect_column(cols, EXP_SCORE_COL_CANDIDATES),
        "pred_score_col": _detect_column(cols, PRED_SCORE_COL_CANDIDATES),
        "dms_bin_col": _detect_column(cols, DMS_BIN_COL_CANDIDATES),
    }


def _score_df_alignment_only(
    df: pd.DataFrame,
    evo: EvolutionaryProfile,
    mutation_col: str = "mutant",
    exp_score_col: Optional[str] = None,
    dms_bin_col: Optional[str] = None,
) -> pd.DataFrame:
    """Compute evolutionary log-odds scores when MSA is supplied without a PDB structure.

    Never fabricates structural burial weights: `mean_rsa`, `mean_burial`, and
    `predicted_score` remain NaN, and users see `alignment_only_score` clearly labeled.
    """
    records: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        raw_mut = str(row[mutation_col]).strip()
        val = validate_mutation(raw_mut, evo.wt_sequence)
        exp_val = (
            pd.to_numeric(row[exp_score_col], errors="coerce")
            if exp_score_col and exp_score_col in df.columns
            else np.nan
        )
        bin_val = row[dms_bin_col] if dms_bin_col and dms_bin_col in df.columns else np.nan
        if not val.is_valid:
            records.append(
                {
                    "mutation": raw_mut,
                    "is_valid": False,
                    "num_substitutions": 0,
                    "position": None,
                    "wt_aa": None,
                    "mut_aa": None,
                    "predicted_score": np.nan,
                    "alignment_only_score": np.nan,
                    "log_odds_sum": np.nan,
                    "mean_rsa": np.nan,
                    "mean_burial": np.nan,
                    "mean_conservation": np.nan,
                    "dms_score": exp_val,
                    "dms_score_bin": bin_val,
                    "validation_error": "; ".join(val.errors),
                    "validation_warning": "No PDB structure provided; AminoGrapes burial-weighted score unavailable.",
                }
            )
            continue

        lo_sum = 0.0
        cons_vals: List[float] = []
        for sub in val.substitutions:
            idx = sub.position - 1
            lo_sum += float(
                evo.log_frequencies[idx, AA_TO_IDX[sub.mut]]
                - evo.log_frequencies[idx, AA_TO_IDX[sub.wt]]
            )
            cons_vals.append(float(evo.conservation[idx]))

        first = val.substitutions[0]
        records.append(
            {
                "mutation": val.normalized or raw_mut,
                "is_valid": True,
                "num_substitutions": len(val.substitutions),
                "position": first.position,
                "wt_aa": first.wt,
                "mut_aa": first.mut,
                "predicted_score": np.nan,
                "alignment_only_score": lo_sum,
                "log_odds_sum": lo_sum,
                "mean_rsa": np.nan,
                "mean_burial": np.nan,
                "mean_conservation": float(np.mean(cons_vals)) if cons_vals else np.nan,
                "dms_score": exp_val,
                "dms_score_bin": bin_val,
                "validation_error": "",
                "validation_warning": "No PDB uploaded (alignment-only score computed; burial weight omitted)."
                + ("; " + "; ".join(val.warnings) if val.warnings else ""),
            }
        )
    return pd.DataFrame(records)


def _validate_only_df(
    df: pd.DataFrame,
    wt_sequence: str,
    mutation_col: str = "mutant",
    exp_score_col: Optional[str] = None,
    pred_score_col: Optional[str] = None,
    dms_bin_col: Optional[str] = None,
) -> pd.DataFrame:
    """Validate uploaded CSV records without MSA or PDB (preserves any precomputed predictions)."""
    records: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        raw_mut = str(row[mutation_col]).strip()
        val = validate_mutation(raw_mut, wt_sequence) if wt_sequence else None
        pred_val = (
            pd.to_numeric(row[pred_score_col], errors="coerce")
            if pred_score_col and pred_score_col in df.columns
            else np.nan
        )
        exp_val = (
            pd.to_numeric(row[exp_score_col], errors="coerce")
            if exp_score_col and exp_score_col in df.columns
            else np.nan
        )
        first = val.substitutions[0] if (val and val.is_valid and val.substitutions) else None
        records.append(
            {
                "mutation": (val.normalized or raw_mut) if val else raw_mut,
                "is_valid": bool(val.is_valid) if val else False,
                "num_substitutions": len(val.substitutions) if (val and val.is_valid) else 0,
                "position": first.position if first else None,
                "wt_aa": first.wt if first else None,
                "mut_aa": first.mut if first else None,
                "predicted_score": pred_val,
                "alignment_only_score": np.nan,
                "log_odds_sum": np.nan,
                "mean_rsa": np.nan,
                "mean_burial": np.nan,
                "mean_conservation": np.nan,
                "dms_score": exp_val,
                "dms_score_bin": row[dms_bin_col] if dms_bin_col and dms_bin_col in df.columns else np.nan,
                "validation_error": "; ".join(val.errors)
                if (val and val.errors)
                else ("" if wt_sequence else "Missing WT sequence."),
                "validation_warning": "; ".join(val.warnings) if (val and val.warnings) else "",
            }
        )
    return pd.DataFrame(records)


def build_custom_workspace(
    dataset_name: str,
    dms_df: pd.DataFrame,
    wt_sequence_input: str = "",
    msa_bytes: Optional[bytes] = None,
    msa_filename: str = "",
    weights_bytes: Optional[bytes] = None,
    weights_filename: str = "",
    pdb_bytes: Optional[bytes] = None,
    pdb_filename: str = "",
    theta: float = DEFAULT_THETA,
    epsilon: float = DEFAULT_EPSILON,
    probe_radius: float = DEFAULT_PROBE_RADIUS,
    max_msa_seqs: int = 4000,
    missing_burial_strategy: str = "nan",
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Build a Mutagenix AI workspace from user-uploaded files.

    Returns ``(workspace_dict, error_messages)``.
    """
    errors: List[str] = []
    detected = parse_uploaded_csv_columns(dms_df)
    mut_col = detected["mutation_col"]
    if not mut_col:
        return None, [
            "Uploaded CSV must contain a mutation column named 'mutant', 'mutation', 'variant', or 'substitution'."
        ]

    dms_clean = preprocess_dms_dataframe(dms_df, mutation_col=mut_col, deduplicate=True)
    if mut_col != "mutant":
        dms_clean = dms_clean.rename(columns={mut_col: "mutant"})
        dms_raw_norm = dms_df.rename(columns={mut_col: "mutant"})
    else:
        dms_raw_norm = dms_df

    exp_col = detected["exp_score_col"]
    pred_col = detected["pred_score_col"]
    bin_col = detected["dms_bin_col"]
    if exp_col and exp_col != "DMS_score" and exp_col in dms_raw_norm.columns:
        dms_raw_norm = dms_raw_norm.rename(columns={exp_col: "DMS_score"})
        dms_clean = dms_clean.rename(columns={exp_col: "DMS_score"})
        exp_col = "DMS_score"

    wt_seq = clean_sequence(wt_sequence_input)
    if not wt_seq:
        wt_seq = infer_wt_sequence_from_dms(dms_clean, mutation_col="mutant", seq_col="mutated_sequence") or ""
    if not wt_seq:
        return None, [
            "Wild-type sequence could not be inferred from the CSV. Please paste the WT FASTA sequence (or include a 'mutated_sequence' column)."
        ]

    seq_val = validate_sequence(wt_seq)
    if not seq_val.is_valid:
        return None, seq_val.errors
    wt_seq = seq_val.cleaned_sequence

    external_weights: Optional[np.ndarray] = None
    if weights_bytes is not None:
        try:
            external_weights = np.load(io.BytesIO(weights_bytes), allow_pickle=False)
        except Exception as exc:
            return None, [f"Failed to read MSA weights .npy file ({weights_filename}): {exc}"]

    evo: Optional[EvolutionaryProfile] = None
    struct: Optional[StructuralProfile] = None
    model: Optional[AminoGrapesModel] = None
    evo_df = pd.DataFrame()
    struct_df = pd.DataFrame()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        if msa_bytes is not None:
            msa_path = tmp / (Path(msa_filename).name or "uploaded.a2m")
            msa_path.write_bytes(msa_bytes)
            try:
                evo = load_evolutionary_profile_from_msa(
                    msa_path=msa_path,
                    wt_sequence=wt_seq,
                    theta=theta,
                    epsilon=epsilon,
                    max_sequences=max_msa_seqs,
                    external_weights=external_weights,
                )
                evo_df = profile_to_dataframe(evo)
            except Exception as exc:
                return None, [f"MSA processing failed ({msa_filename}): {exc}"]

        if pdb_bytes is not None:
            pdb_path = tmp / (Path(pdb_filename).name or "uploaded.pdb")
            pdb_path.write_bytes(pdb_bytes)
            try:
                struct = compute_structural_profile(
                    structure_path=pdb_path,
                    wt_sequence=wt_seq,
                    probe_radius=probe_radius,
                )
                struct_df = struct.to_dataframe()
            except Exception as exc:
                return None, [f"Structure PDB/mmCIF processing failed ({pdb_filename}): {exc}"]

    if evo is not None and struct is not None:
        mode = "full"
        model = AminoGrapesModel(
            evolutionary_profile=evo,
            structural_profile=struct,
            missing_burial_strategy=missing_burial_strategy,
        )
        scored_df = model.score_dataframe(
            dms_clean,
            mutation_col="mutant",
            dms_score_col=exp_col,
            dms_bin_col=bin_col,
        )
        rank_col = "predicted_score"
        meta_extra = model.get_metadata()
    elif evo is not None and struct is None:
        mode = "msa_only"
        scored_df = _score_df_alignment_only(
            dms_clean, evo=evo, mutation_col="mutant", exp_score_col=exp_col, dms_bin_col=bin_col
        )
        rank_col = "alignment_only_score"
        meta_extra = {
            "application": PROJECT_NAME,
            "owner": PROJECT_OWNER,
            "app_version": PROJECT_VERSION,
            "method": f"{CORE_METHOD} (MSA-only mode — no PDB supplied)",
            "methodology_doi": METHOD_DOI,
            "theta": evo.theta,
            "epsilon": evo.epsilon,
            "msa_source": evo.msa_source,
            "msa_num_seqs": evo.num_sequences_total,
            "msa_num_seqs_used": evo.num_sequences_used,
            "msa_subsampled": evo.subsampled,
            "msa_neff": round(evo.neff, 4),
            "wt_matches_msa_query": evo.wt_matches_query,
            "structure_source": "Not uploaded",
            "sequence_length": len(wt_seq),
            "structural_covered_sites": 0,
            "structural_coverage_pct": 0.0,
        }
    else:
        mode = "prescored" if pred_col else "csv_only"
        scored_df = _validate_only_df(
            dms_clean,
            wt_sequence=wt_seq,
            mutation_col="mutant",
            exp_score_col=exp_col,
            pred_score_col=pred_col,
            dms_bin_col=bin_col,
        )
        rank_col = "predicted_score"
        meta_extra = {
            "application": PROJECT_NAME,
            "owner": PROJECT_OWNER,
            "app_version": PROJECT_VERSION,
            "method": (
                f"Uploaded precomputed predictions ({pred_col})"
                if pred_col
                else "Uploaded CSV exploration (no MSA/PDB)"
            ),
            "methodology_doi": METHOD_DOI,
            "theta": theta,
            "epsilon": epsilon,
            "msa_source": "Not uploaded",
            "msa_num_seqs": 0,
            "msa_num_seqs_used": 0,
            "msa_subsampled": False,
            "msa_neff": 0.0,
            "wt_matches_msa_query": None,
            "structure_source": pdb_filename if pdb_bytes else "Not uploaded",
            "sequence_length": len(wt_seq),
            "structural_covered_sites": int(len(struct_df)) if not struct_df.empty else 0,
            "structural_coverage_pct": round(100.0 * len(struct_df) / max(len(wt_seq), 1), 2)
            if not struct_df.empty
            else 0.0,
        }

    ranked_df = rank_mutations(scored_df, score_col=rank_col, ascending=False)
    summary_stats = compute_score_summary(ranked_df, score_col=rank_col)
    eval_metrics = evaluate_predictions(ranked_df, pred_col=rank_col, exp_col="dms_score")

    safe_id = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in dataset_name).strip("_") or "custom_dataset"
    metadata = {
        "dms_id": safe_id,
        "protein_name": dataset_name,
        "virus_short": "Custom Upload",
        "source": "User-uploaded dataset",
        "license": "User-supplied",
        "primary_author": "User upload",
        "year": "",
        "selection_type": "Custom",
        "dms_file": dataset_name,
        "msa_file": msa_filename or "Not uploaded",
        "structure_file": pdb_filename or "Not uploaded",
        "external_weights_used": external_weights is not None,
        "external_weights_file": weights_filename or "Not used",
        "primary_score_col": rank_col,
        **meta_extra,
    }

    bundle = AssayBundle(
        dms_id=safe_id,
        metadata=metadata,
        wt_sequence=wt_seq,
        dms_df=dms_raw_norm,
        msa_path=Path(msa_filename) if msa_filename else Path("none"),
        structure_path=Path(pdb_filename) if pdb_filename else Path("none"),
    )

    return {
        "bundle": bundle,
        "dms_raw": dms_raw_norm,
        "dms_clean": dms_clean,
        "evo": evo,
        "evo_df": evo_df,
        "struct": struct,
        "struct_df": struct_df,
        "model": model,
        "scored_df": scored_df,
        "ranked_df": ranked_df,
        "summary_stats": summary_stats,
        "eval_metrics": eval_metrics,
        "metadata": metadata,
        "data_mode": mode,
        "has_msa": evo is not None,
        "has_structure": struct is not None,
        "has_model": model is not None,
        "has_external_weights": external_weights is not None,
        "primary_score_col": rank_col,
    }, errors


def parse_benchmark_per_assay_csv(df: pd.DataFrame) -> Dict[str, Any]:
    """Summarize an uploaded `aminograpes_viral_per_assay.csv` file across viral assays."""
    cols = list(df.columns)
    numeric_summary: Dict[str, float] = {}
    for cand in ["aminograpes", "plain", "esm2_ours", "esm2_650m"]:
        hit = _detect_column(cols, [cand])
        if hit:
            vals = pd.to_numeric(df[hit], errors="coerce").dropna()
            if len(vals):
                numeric_summary[hit] = float(vals.mean())
    return {
        "n_assays": int(len(df)),
        "columns": cols,
        "means": numeric_summary,
        "df": df,
    }


def parse_all_models_csv(df: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    """Summarize an uploaded `official_viral_spearman_all_models.csv` leaderboard."""
    num_df = df.select_dtypes(include=[np.number])
    if num_df.empty:
        return pd.DataFrame()
    means = num_df.mean(axis=0).sort_values(ascending=False).head(top_n)
    return pd.DataFrame(
        {
            "Model": means.index,
            "Mean Spearman": means.values,
            "Assays": [int(num_df[c].notna().sum()) for c in means.index],
        }
    )
