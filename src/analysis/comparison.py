"""Side-by-side mutation comparison helpers for Mutagenix AI."""
from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd


def compare_mutations(ranked_df: pd.DataFrame, mutations: List[str]) -> pd.DataFrame:
    if not mutations:
        return pd.DataFrame()
    upper_targets = [m.strip().upper() for m in mutations if m.strip()]
    subset = ranked_df[ranked_df["mutation"].astype(str).str.upper().isin(upper_targets)].copy()
    if subset.empty:
        return subset
    order = {m: i for i, m in enumerate(upper_targets)}
    subset["_order"] = subset["mutation"].astype(str).str.upper().map(order)
    subset = subset.sort_values("_order").drop(columns=["_order"]).reset_index(drop=True)
    base_score = pd.to_numeric(subset.iloc[0]["predicted_score"], errors="coerce")
    if np.isfinite(base_score):
        subset["delta_vs_first"] = pd.to_numeric(subset["predicted_score"], errors="coerce") - base_score
    else:
        subset["delta_vs_first"] = np.nan
    return subset


def pairwise_score_differences(comp_df: pd.DataFrame, score_col: str = "predicted_score") -> pd.DataFrame:
    if comp_df.empty:
        return pd.DataFrame()
    labels = comp_df["mutation"].astype(str).tolist()
    scores = pd.to_numeric(comp_df[score_col], errors="coerce").to_numpy(dtype=float)
    diff = scores[:, None] - scores[None, :]
    return pd.DataFrame(diff, index=labels, columns=labels)
