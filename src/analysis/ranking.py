"""Mutation fitness ranking and summary statistics utilities."""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


def rank_mutations(
    scored_df: pd.DataFrame,
    score_col: str = "predicted_score",
    ascending: bool = False,
) -> pd.DataFrame:
    df = scored_df.copy()
    scores = pd.to_numeric(df[score_col], errors="coerce")
    df["_finite"] = np.isfinite(scores)

    ranked = df[df["_finite"]].sort_values(by=score_col, ascending=ascending, kind="mergesort").copy()
    ranked["rank"] = np.arange(1, len(ranked) + 1, dtype=int)
    ranked["percentile"] = (
        100.0 * (len(ranked) - ranked["rank"] + 1) / len(ranked) if len(ranked) > 0 else np.nan
    )

    unranked = df[~df["_finite"]].copy()
    unranked["rank"] = np.nan
    unranked["percentile"] = np.nan

    return pd.concat([ranked, unranked], ignore_index=True).drop(columns=["_finite"])


def compute_score_summary(scored_df: pd.DataFrame, score_col: str = "predicted_score") -> Dict[str, Any]:
    total_records = int(len(scored_df))
    valid_mutations = int(scored_df["is_valid"].sum()) if "is_valid" in scored_df.columns else total_records
    finite_scores = pd.to_numeric(scored_df[score_col], errors="coerce")
    finite_scores = finite_scores[np.isfinite(finite_scores)]
    n_scored = int(len(finite_scores))

    if n_scored == 0:
        return {
            "total_records": total_records,
            "valid_mutations": valid_mutations,
            "scored_mutations": 0,
            "missing_scores": total_records,
            "mean_score": None,
            "median_score": None,
            "std_score": None,
            "min_score": None,
            "max_score": None,
            "q25_score": None,
            "q75_score": None,
        }

    return {
        "total_records": total_records,
        "valid_mutations": valid_mutations,
        "scored_mutations": n_scored,
        "missing_scores": total_records - n_scored,
        "mean_score": float(finite_scores.mean()),
        "median_score": float(finite_scores.median()),
        "std_score": float(finite_scores.std(ddof=1)) if n_scored > 1 else 0.0,
        "min_score": float(finite_scores.min()),
        "max_score": float(finite_scores.max()),
        "q25_score": float(finite_scores.quantile(0.25)),
        "q75_score": float(finite_scores.quantile(0.75)),
    }


def filter_mutations(
    ranked_df: pd.DataFrame,
    search_query: str = "",
    min_score: Optional[float] = None,
    max_score: Optional[float] = None,
    position_range: Optional[tuple[int, int]] = None,
    burial_range: Optional[tuple[float, float]] = None,
    only_scored: bool = False,
) -> pd.DataFrame:
    df = ranked_df.copy()
    if only_scored:
        df = df[pd.to_numeric(df["predicted_score"], errors="coerce").notna()]
    if search_query and search_query.strip():
        q = search_query.strip().upper()
        df = df[df["mutation"].astype(str).str.upper().str.contains(q, na=False)]
    if min_score is not None:
        df = df[pd.to_numeric(df["predicted_score"], errors="coerce") >= min_score]
    if max_score is not None:
        df = df[pd.to_numeric(df["predicted_score"], errors="coerce") <= max_score]
    if position_range is not None and "position" in df.columns:
        pos = pd.to_numeric(df["position"], errors="coerce")
        df = df[(pos >= position_range[0]) & (pos <= position_range[1])]
    if burial_range is not None and "mean_burial" in df.columns:
        b = pd.to_numeric(df["mean_burial"], errors="coerce")
        df = df[(b >= burial_range[0]) & (b <= burial_range[1])]
    return df.reset_index(drop=True)
