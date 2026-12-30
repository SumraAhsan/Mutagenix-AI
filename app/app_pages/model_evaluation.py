"""Model Evaluation page — live single-assay metrics + optional Afrium benchmark CSV uploads."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app.shared import render_no_data_onboarding
from src.analysis.evaluation import evaluate_by_burial_tertile
from src.data.custom_loader import parse_all_models_csv, parse_benchmark_per_assay_csv
from src.utils.config import METHOD_DOI, PUBLISHED_BENCHMARKS
from src.utils.helpers import fmt_metric, fmt_score
from src.visualization.charts import benchmark_comparison_chart, exp_vs_pred_scatter

ws = st.session_state.get("_workspace")

st.caption("Evaluate Mutagenix AI predictions against experimental DMS measurements, and optionally upload Afrium AminoGrapes 31-assay benchmark CSVs.")

if ws is not None:
    ev = ws["eval_metrics"]
    meta = ws["metadata"]
    score_col = ws.get("primary_score_col", "predicted_score")

    with st.grid(4, min_column_width=175, gap="medium"):
        st.metric(
            "Spearman ρ (primary)",
            fmt_metric(ev.get("spearman_rho"), 4),
            f"p = {ev['spearman_p']:.2e}" if ev.get("spearman_p") is not None else "N/A",
            border=True,
            height="stretch",
        )
        st.metric(
            "Alignment-only ρ",
            fmt_metric(ev.get("alignment_only_spearman"), 4),
            f"Δ(burial) = {fmt_score(ev.get('burial_delta_spearman'), 4)}",
            border=True,
            height="stretch",
        )
        st.metric(
            "Pearson r",
            fmt_metric(ev.get("pearson_r"), 4),
            f"p = {ev['pearson_p']:.2e}" if ev.get("pearson_p") is not None else "N/A",
            border=True,
            height="stretch",
        )
        st.metric(
            "MAE / RMSE (z-score)",
            f"{fmt_metric(ev.get('mae_z'), 3)} / {fmt_metric(ev.get('rmse_z'), 3)}",
            f"n = {ev.get('n_samples', 0):,} pairs",
            border=True,
            height="stretch",
        )

    st.caption(
        f"Sample accounting: **{ev.get('n_samples', 0):,}** finite paired mutations evaluated · "
        f"**{ev.get('n_dropped', 0):,}** dropped due to missing DMS score or unmodeled PDB residue."
    )

    c1, c2 = st.columns([3, 2], gap="medium")
    paired = ev["paired_df"].copy()
    if not paired.empty and score_col != "predicted_score":
        paired["predicted_score"] = paired[score_col]

    with c1.card("Predicted vs. experimental DMS", icon=":material/scatter_plot:"):
        st.plotly_chart(
            exp_vs_pred_scatter(paired, spearman_rho=ev.get("spearman_rho"), title=f"{meta.get('dms_id', '')} — Experimental vs. Predicted", height=400),
            width="stretch",
            alt="Scatter plot comparing predictions with experimental DMS measurements",
        )

    with c2.card("Performance by burial regime", icon=":material/layers:"):
        regime_df = evaluate_by_burial_tertile(paired)
        if not regime_df.empty:
            st.dataframe(
                regime_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "AminoGrapes Spearman": st.column_config.NumberColumn("AminoGrapes ρ", format="%.4f"),
                    "Alignment-Only Spearman": st.column_config.NumberColumn("Align-Only ρ", format="%.4f"),
                },
                alt="Spearman correlation breakdown across burial regimes",
            )
        else:
            st.info("Burial breakdown requires both PDB burial weights and >=15 paired experimental DMS scores.")
        st.markdown(
            r"""
**Why z-standardized MAE/RMSE?**  
AminoGrapes outputs structure-weighted natural-log frequency differences (dimensionless evolutionary log-odds), whereas DMS assays measure fluorescence, enrichment, or replication scores on study-specific scales. **Spearman rank correlation ($\rho$)** is therefore the primary evaluation metric.
            """
        )

    st.space("small")
else:
    render_no_data_onboarding("Model Evaluation")
    st.space("small")

with st.card("Published reference benchmarks vs. current dataset", icon=":material/verified:", caption=f"Historical 31-assay viral figures from DOI: {METHOD_DOI}"):
    st.warning(
        "Important scientific distinction: The bar chart values below are **published historical mean Spearman correlations across 31 viral assays**. "
        "The dashed pink line (when a dataset is active) marks Mutagenix AI's **live result on this single dataset only**.",
        title="Scope comparison notice",
    )
    bench_df = pd.DataFrame(PUBLISHED_BENCHMARKS)
    current_rho = ws["eval_metrics"].get("spearman_rho") if ws is not None else None
    assay_lbl = ws["metadata"].get("virus_short", "Current") if ws is not None else ""
    st.plotly_chart(
        benchmark_comparison_chart(bench_df, current_rho=current_rho, assay_label=assay_lbl, height=340),
        width="stretch",
        alt="Horizontal bar chart showing published 31-assay benchmark Spearman correlations",
    )
    st.dataframe(
        bench_df,
        hide_index=True,
        width="stretch",
        column_config={"Mean_Spearman": st.column_config.NumberColumn("Published Mean ρ", format="%.4f")},
        alt="Reference table of published benchmark Spearman correlations",
    )

with st.card("Upload Afrium AminoGrapes Benchmark CSVs (optional)", icon=":material/upload_file:", caption="Inspect aminograpes_viral_per_assay.csv or official_viral_spearman_all_models.csv"):
    b1, b2 = st.columns(2)
    per_assay_up = b1.file_uploader("Upload aminograpes_viral_per_assay.csv", type=["csv"], key="eval_up_per_assay")
    all_models_up = b2.file_uploader("Upload official_viral_spearman_all_models.csv", type=["csv"], key="eval_up_all_models")
    if per_assay_up is not None:
        pa_df = pd.read_csv(per_assay_up)
        pa_summary = parse_benchmark_per_assay_csv(pa_df)
        st.success(f"Loaded {pa_summary['n_assays']} viral assay rows.", title="Per-assay benchmark loaded")
        if pa_summary["means"]:
            with st.grid(len(pa_summary["means"]), min_column_width=150, gap="small"):
                for k, v in pa_summary["means"].items():
                    st.metric(f"Mean {k}", f"{v:.4f}", border=True)
        st.dataframe(pa_df, hide_index=True, width="stretch", alt="Uploaded per-assay benchmark CSV")

    if all_models_up is not None:
        am_df = pd.read_csv(all_models_up)
        leaderboard = parse_all_models_csv(am_df, top_n=25)
        st.success(f"Computed leaderboard across {len(am_df)} viral assays.", title="All-models leaderboard loaded")
        st.dataframe(
            leaderboard,
            hide_index=True,
            width="stretch",
            column_config={"Mean Spearman": st.column_config.NumberColumn("Mean ρ", format="%.4f")},
            alt="Top ProteinGym viral models leaderboard",
        )
