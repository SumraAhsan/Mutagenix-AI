"""Statistical evaluation module comparing predicted fitness vs. experimental DMS data."""
from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd
from scipy import stats


def _zscore(arr: np.ndarray) -> np.ndarray:
    std = np.std(arr)
    if std == 0.0 or not np.isfinite(std):
        return np.zeros_like(arr)
    return (arr - np.mean(arr)) / std


def evaluate_predictions(
    scored_df: pd.DataFrame,
    pred_col: str = "predicted_score",
    exp_col: str = "dms_score",
    alignment_col: str = "alignment_only_score",
) -> Dict[str, Any]:
    total_rows = int(len(scored_df))
    if pred_col not in scored_df.columns or exp_col not in scored_df.columns:
        return {
            "n_total": total_rows,
            "n_samples": 0,
            "n_dropped": total_rows,
            "spearman_rho": None,
            "spearman_p": None,
            "pearson_r": None,
            "pearson_p": None,
            "mae_z": None,
            "rmse_z": None,
            "alignment_only_spearman": None,
            "burial_delta_spearman": None,
            "paired_df": pd.DataFrame(),
            "note": f"Required columns ('{pred_col}', '{exp_col}') missing.",
        }

    pred = pd.to_numeric(scored_df[pred_col], errors="coerce")
    exp = pd.to_numeric(scored_df[exp_col], errors="coerce")
    valid_mask = np.isfinite(pred) & np.isfinite(exp)
    paired = scored_df[valid_mask].copy()
    n_samples = int(len(paired))

    if n_samples < 3:
        return {
            "n_total": total_rows,
            "n_samples": n_samples,
            "n_dropped": total_rows - n_samples,
            "spearman_rho": None,
            "spearman_p": None,
            "pearson_r": None,
            "pearson_p": None,
            "mae_z": None,
            "rmse_z": None,
            "alignment_only_spearman": None,
            "burial_delta_spearman": None,
            "paired_df": paired,
            "note": "At least 3 finite (predicted, experimental) pairs are required.",
        }

    y_pred = paired[pred_col].to_numpy(dtype=float)
    y_exp = paired[exp_col].to_numpy(dtype=float)

    if np.std(y_pred) == 0.0 or np.std(y_exp) == 0.0:
        sp_rho, sp_p = float("nan"), float("nan")
        pe_r, pe_p = float("nan"), float("nan")
    else:
        sp_res = stats.spearmanr(y_pred, y_exp)
        sp_rho, sp_p = float(sp_res.statistic), float(sp_res.pvalue)
        pe_res = stats.pearsonr(y_pred, y_exp)
        pe_r, pe_p = float(pe_res.statistic), float(pe_res.pvalue)

    z_pred = _zscore(y_pred)
    z_exp = _zscore(y_exp)
    mae_z = float(np.mean(np.abs(z_pred - z_exp)))
    rmse_z = float(np.sqrt(np.mean((z_pred - z_exp) ** 2)))

    align_rho = None
    delta_rho = None
    if alignment_col in paired.columns:
        y_align = pd.to_numeric(paired[alignment_col], errors="coerce").to_numpy(dtype=float)
        ok = np.isfinite(y_align)
        if ok.sum() >= 3 and np.std(y_align[ok]) > 0.0 and np.std(y_exp[ok]) > 0.0:
            align_rho = float(stats.spearmanr(y_align[ok], y_exp[ok]).statistic)
            if np.isfinite(sp_rho):
                delta_rho = sp_rho - align_rho

    paired["pred_z"] = z_pred
    paired["exp_z"] = z_exp
    paired["abs_err_z"] = np.abs(z_pred - z_exp)

    return {
        "n_total": total_rows,
        "n_samples": n_samples,
        "n_dropped": total_rows - n_samples,
        "spearman_rho": sp_rho if np.isfinite(sp_rho) else None,
        "spearman_p": sp_p if np.isfinite(sp_p) else None,
        "pearson_r": pe_r if np.isfinite(pe_r) else None,
        "pearson_p": pe_p if np.isfinite(pe_p) else None,
        "mae_z": mae_z if np.isfinite(mae_z) else None,
        "rmse_z": rmse_z if np.isfinite(rmse_z) else None,
        "alignment_only_spearman": align_rho,
        "burial_delta_spearman": delta_rho,
        "paired_df": paired,
        "note": "MAE and RMSE are computed on z-standardized scores.",
    }


def evaluate_by_burial_tertile(paired_df: pd.DataFrame) -> pd.DataFrame:
    if paired_df.empty or "mean_burial" not in paired_df.columns:
        return pd.DataFrame()
    df = paired_df.copy()
    df["mean_burial"] = pd.to_numeric(df["mean_burial"], errors="coerce")
    df = df.dropna(subset=["mean_burial", "predicted_score", "dms_score"])
    if len(df) < 15:
        return pd.DataFrame()

    df["Burial_Regime"] = pd.cut(
        df["mean_burial"],
        bins=[-0.001, 0.35, 0.70, 1.001],
        labels=["Exposed (0.00–0.35)", "Intermediate (0.35–0.70)", "Buried Core (0.70–1.00)"],
    )

    rows = []
    for label, group in df.groupby("Burial_Regime", observed=False):
        n = len(group)
        if n >= 5 and group["predicted_score"].std() > 0 and group["dms_score"].std() > 0:
            rho = float(stats.spearmanr(group["predicted_score"], group["dms_score"]).statistic)
            align_rho = (
                float(stats.spearmanr(group["alignment_only_score"], group["dms_score"]).statistic)
                if "alignment_only_score" in group.columns and group["alignment_only_score"].std() > 0
                else None
            )
        else:
            rho, align_rho = None, None
        rows.append(
            {
                "Burial Regime": str(label),
                "Mutations (n)": int(n),
                "AminoGrapes Spearman": rho,
                "Alignment-Only Spearman": align_rho,
            }
        )
    return pd.DataFrame(rows)
