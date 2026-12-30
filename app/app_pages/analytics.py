"""Analytics Dashboard page — real computed statistics and visual overview."""
from __future__ import annotations

import numpy as np
import streamlit as st

from app.shared import require_workspace
from src.utils.helpers import fmt_metric, fmt_score
from src.visualization.charts import (
    conservation_burial_track,
    exp_vs_pred_scatter,
    fitness_distribution_plot,
    ranking_bar_chart,
)

ws = require_workspace("Analytics")
stats = ws["summary_stats"]
ev = ws["eval_metrics"]
ranked_df = ws["ranked_df"]
evo_df = ws["evo_df"]
evo = ws["evo"]
model = ws["model"]
score_col = ws.get("primary_score_col", "predicted_score")

st.caption("Comprehensive quantitative dashboard generated directly from the active dataset and AminoGrapes Model 01 computations.")

with st.grid(4, min_column_width=175, gap="medium"):
    st.metric("Total records", f"{stats['total_records']:,}", border=True, height="stretch")
    st.metric("Valid mutations", f"{stats['valid_mutations']:,}", border=True, height="stretch")
    st.metric("Scored mutations", f"{stats['scored_mutations']:,}", f"{stats['missing_scores']:,} unscored", border=True, height="stretch")
    st.metric("Spearman ρ (live)", fmt_metric(ev.get("spearman_rho")), f"n = {ev.get('n_samples', 0):,}", border=True, height="stretch")

with st.grid(4, min_column_width=175, gap="medium"):
    st.metric("Mean score", fmt_score(stats.get("mean_score")), border=True, height="stretch")
    st.metric("Median score", fmt_score(stats.get("median_score")), border=True, height="stretch")
    st.metric("Minimum score", fmt_score(stats.get("min_score")), border=True, height="stretch")
    st.metric("Maximum score", fmt_score(stats.get("max_score")), border=True, height="stretch")

st.space("small")

plot_df = ranked_df.copy()
if score_col != "predicted_score":
    plot_df["predicted_score"] = plot_df[score_col]

c1, c2 = st.columns(2, gap="medium")
with c1.card("Fitness score distribution", icon=":material/ssid_chart:"):
    st.plotly_chart(fitness_distribution_plot(plot_df, height=350), width="stretch", alt="Fitness score histogram")
with c2.card("Experimental vs. predicted", icon=":material/scatter_plot:"):
    paired = ev["paired_df"].copy()
    if not paired.empty and score_col != "predicted_score":
        paired["predicted_score"] = paired[score_col]
    st.plotly_chart(exp_vs_pred_scatter(paired, spearman_rho=ev.get("spearman_rho"), height=350), width="stretch", alt="Experimental vs predicted scatter plot")

c3, c4 = st.columns(2, gap="medium")
with c3.card("Top 12 highest-scoring mutations", icon=":material/arrow_upward:"):
    st.plotly_chart(ranking_bar_chart(plot_df, n=12, mode="top", height=360), width="stretch", alt="Top 12 highest-scoring mutations")
with c4.card("Lowest 12 scoring mutations", icon=":material/arrow_downward:"):
    st.plotly_chart(ranking_bar_chart(plot_df, n=12, mode="bottom", height=360), width="stretch", alt="Lowest 12 scoring mutations")

if evo is not None and not evo_df.empty:
    with st.card("Conservation & structural burial landscape", icon=":material/waves:"):
        burial_arr = model.burial_weights if model is not None else np.full(len(evo.conservation), np.nan, dtype=float)
        st.plotly_chart(
            conservation_burial_track(positions=evo_df["position"].to_numpy(), conservation=evo.conservation, burial_weights=burial_arr, height=300),
            width="stretch",
            alt="Sequence conservation and burial weights",
        )
