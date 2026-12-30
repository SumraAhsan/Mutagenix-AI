"""Automated tests for mutation ranking, filtering, comparison, and summary stats."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis.comparison import compare_mutations, pairwise_score_differences
from src.analysis.ranking import compute_score_summary, filter_mutations, rank_mutations


def _sample_scored_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "mutation": ["A1G", "K2R", "M3V", "D4E", "P5A"],
            "is_valid": [True, True, True, True, True],
            "position": [1, 2, 3, 4, 5],
            "predicted_score": [-1.2, 0.4, np.nan, -0.3, 1.1],
            "alignment_only_score": [-1.5, 0.5, -0.8, -0.4, 1.3],
            "mean_burial": [0.8, 0.5, 0.2, 0.9, 0.4],
            "dms_score": [-0.9, 0.6, -0.2, -0.1, 1.0],
        }
    )


def test_rank_mutations_keeps_nan_unranked_at_bottom():
    ranked = rank_mutations(_sample_scored_df(), ascending=False)
    assert ranked.iloc[0]["mutation"] == "P5A"
    assert int(ranked.iloc[0]["rank"]) == 1
    assert ranked.iloc[-1]["mutation"] == "M3V"
    assert pd.isna(ranked.iloc[-1]["rank"])


def test_compute_score_summary():
    summary = compute_score_summary(_sample_scored_df())
    assert summary["total_records"] == 5
    assert summary["scored_mutations"] == 4
    assert summary["missing_scores"] == 1
    assert np.isclose(summary["mean_score"], 0.0)


def test_filter_and_compare_mutations():
    ranked = rank_mutations(_sample_scored_df())
    filtered = filter_mutations(ranked, search_query="k2", only_scored=True)
    assert len(filtered) == 1 and filtered.iloc[0]["mutation"] == "K2R"

    comp = compare_mutations(ranked, ["P5A", "A1G"])
    assert np.isclose(comp.iloc[1]["delta_vs_first"], -2.3)

    diffs = pairwise_score_differences(comp)
    assert np.isclose(diffs.loc["P5A", "A1G"], 2.3)
