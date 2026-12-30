"""Evaluation & Analytics page — live accuracy metrics, distributions, and published benchmarks."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from app.shared import render_no_data_onboarding
from src.analysis.evaluation import evaluate_by_burial_tertile
from src.utils.config import METHOD_DOI, PUBLISHED_BENCHMARKS
from src.utils.helpers import fmt_metric, fmt_score
from src.visualization.charts import (
    benchmark_comparison_chart,
    conservation_burial_track,
    exp_vs_pred_scatter,
    fitness_distribution_plot,
    ranking_bar_chart,
)

ws = st.session_state.get("_workspace")

st.caption("Check how closely Mutagenix AI predictions match experimental lab data, and explore score trends across the protein.")

if ws is not None:
    ev = ws["eval_metrics"]
    stats = ws["summary_stats"]
    meta = ws["metadata"]
    ranked_df = ws["ranked_df"]
    evo_df = ws["evo_df"]
    evo = ws["evo"]
    model = ws["model"]
    score_col = ws.get("primary_score_col", "predicted_score")

    with st.grid(4, min_column_width=175, gap="medium"):
        st.metric(
            "Accuracy (Spearman ρ)",
            fmt_metric(ev.get("spearman_rho"), 4),
            f"{ev.get('n_samples', 0):,} tested pairs",
            help="Primary accuracy metric (0 to 1): measures whether mutations are ranked in the same order as lab tests.",
            border=True,
            height="stretch",
        )
        st.metric(
            "Sequence-Only ρ",
            fmt_metric(ev.get("alignment_only_spearman"), 4),
            f"3D gain: {fmt_score(ev.get('burial_delta_spearman'), 4)}",
            help="Baseline accuracy using sequence alignment alone, without 3D protein structure.",
            border=True,
            height="stretch",
        )
        st.metric(
            "Pearson Correlation",
            fmt_metric(ev.get("pearson_r"), 4),
            f"Normalized MAE: {fmt_metric(ev.get('mae_z'), 3)}",
            help="Linear correlation between predicted scores and experimental lab values.",
            border=True,
            height="stretch",
        )
        st.metric(
            "Score Range",
            f"{fmt_score(stats.get('min_score'), 2)} to {fmt_score(stats.get('max_score'), 2)}",
            f"Median: {fmt_score(stats.get('median_score'), 2)}",
            help="Lowest to highest predicted fitness scores across this protein.",
            border=True,
            height="stretch",
        )

    st.space("small")

    delta_b = ev.get("burial_delta_spearman")
    rho_val = ev.get("spearman_rho")
    if rho_val is not None and delta_b is not None:
        direction = "improved" if delta_b >= 0 else "shifted"
        st.info(
            f"**Summary:** Predictions match lab rankings with Spearman **ρ = {rho_val:.4f}**. "
            f"Adding 3D core burial {direction} accuracy by **{delta_b:+.4f}** compared to sequence alignment alone.",
            icon=":material/insights:",
        )
    elif rho_val is not None:
        st.info(
            f"**Summary:** Predictions match lab rankings with Spearman **ρ = {rho_val:.4f}** across {ev.get('n_samples', 0):,} tested mutations.",
            icon=":material/insights:",
        )

    plot_df = ranked_df.copy()
    if score_col != "predicted_score":
        plot_df["predicted_score"] = plot_df[score_col]

    paired = ev["paired_df"].copy()
    if not paired.empty and score_col != "predicted_score":
        paired["predicted_score"] = paired[score_col]

    c1, c2 = st.columns([1.3, 1.0], gap="medium")
    with c1.card("Lab Data vs. Predicted Score", icon=":material/scatter_plot:"):
        st.plotly_chart(
            exp_vs_pred_scatter(paired, spearman_rho=ev.get("spearman_rho"), title=f"{meta.get('virus_short', '')} — Lab vs. Predicted", height=370),
            width="stretch",
            alt="Scatter plot comparing predictions with experimental lab measurements",
        )
    with c2.card("Accuracy by Core Burial", icon=":material/layers:"):
        regime_df = evaluate_by_burial_tertile(paired)
        if not regime_df.empty:
            st.dataframe(
                regime_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "AminoGrapes Spearman": st.column_config.NumberColumn("AminoGrapes ρ", format="%.4f"),
                    "Alignment-Only Spearman": st.column_config.NumberColumn("Seq-Only ρ", format="%.4f"),
                },
            )
        else:
            st.info("Requires 3D structure burial weights and at least 15 paired lab scores.")
        st.caption(
            "Spearman correlation measures whether mutations are ranked in the right order, "
            "even when different labs measure fitness on different scales."
        )

    c3, c4 = st.columns(2, gap="medium")
    with c3.card("Score Distribution", icon=":material/ssid_chart:"):
        st.plotly_chart(fitness_distribution_plot(plot_df, height=330), width="stretch", alt="Fitness score histogram")
    with c4.card("Top 12 Tolerated Mutations", icon=":material/arrow_upward:"):
        st.plotly_chart(ranking_bar_chart(plot_df, n=12, mode="top", height=330), width="stretch", alt="Top 12 highest-scoring mutations")

    if evo is not None and not evo_df.empty:
        with st.card("Conservation & Burial Across Protein", icon=":material/waves:"):
            burial_arr = model.burial_weights if model is not None else np.full(len(evo.conservation), np.nan, dtype=float)
            st.plotly_chart(
                conservation_burial_track(positions=evo_df["position"].to_numpy(), conservation=evo.conservation, burial_weights=burial_arr, height=290),
                width="stretch",
                alt="Sequence conservation and burial weights",
            )
else:
    render_no_data_onboarding("Evaluation & Analytics")

st.space("small")

with st.card("Published Benchmarks (31 Viral Assays)", icon=":material/verified:", caption=f"Historical reference averages (DOI: {METHOD_DOI}) vs. current dataset"):
    bench_df = pd.DataFrame(PUBLISHED_BENCHMARKS)
    current_rho = ws["eval_metrics"].get("spearman_rho") if ws is not None else None
    assay_lbl = ws["metadata"].get("virus_short", "Current") if ws is not None else ""
    st.plotly_chart(
        benchmark_comparison_chart(bench_df, current_rho=current_rho, assay_label=assay_lbl, height=320),
        width="stretch",
        alt="Horizontal bar chart showing published benchmark Spearman correlations",
    )
