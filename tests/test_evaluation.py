"""Automated tests for statistical evaluation metrics."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis.evaluation import evaluate_by_burial_tertile, evaluate_predictions


def test_evaluate_predictions_perfect_monotonic():
    df = pd.DataFrame(
        {
            "mutation": [f"A{i}G" for i in range(1, 11)],
            "predicted_score": np.linspace(-2.0, 2.0, 10),
            "alignment_only_score": np.linspace(-1.0, 1.0, 10),
            "dms_score": np.linspace(0.0, 100.0, 10),
            "mean_burial": np.linspace(0.1, 0.9, 10),
        }
    )
    res = evaluate_predictions(df)
    assert res["n_samples"] == 10
    assert np.isclose(res["spearman_rho"], 1.0)
    assert np.isclose(res["pearson_r"], 1.0)
    assert np.isclose(res["mae_z"], 0.0)


def test_evaluate_predictions_handles_missing_and_small_n():
    df = pd.DataFrame({"mutation": ["A1G", "A2G"], "predicted_score": [1.0, np.nan], "dms_score": [2.0, 3.0]})
    res = evaluate_predictions(df)
    assert res["n_samples"] == 1
    assert res["spearman_rho"] is None


def test_evaluate_by_burial_tertile_returns_regimes():
    rng = np.random.default_rng(0)
    n = 60
    x = rng.normal(size=n)
    df = pd.DataFrame(
        {
            "mutation": [f"A{i}G" for i in range(1, n + 1)],
            "predicted_score": x,
            "alignment_only_score": x * 0.8 + rng.normal(scale=0.3, size=n),
            "dms_score": x + rng.normal(scale=0.2, size=n),
            "mean_burial": np.linspace(0.05, 0.95, n),
        }
    )
    out = evaluate_by_burial_tertile(df)
    assert len(out) == 3
