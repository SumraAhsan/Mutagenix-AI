"""Mutation Comparison page — side-by-side scoring, delta matrix, and charts."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app.shared import persist_ui_updates, require_workspace
from src.analysis.comparison import compare_mutations, pairwise_score_differences
from src.utils.helpers import fmt_metric, fmt_score
from src.visualization.charts import comparison_bar_chart, protein_3d_backbone_plot

ws = require_workspace("Mutation Comparison")
ranked_df = ws["ranked_df"]
struct_df = ws["struct_df"]
score_col = ws.get("primary_score_col", "predicted_score")

st.caption("Select multiple mutations from the active dataset to compare predicted scores, structural burial, ranks, and experimental DMS measurements.")

scored_mask = pd.to_numeric(ranked_df[score_col], errors="coerce").notna()
valid_muts = ranked_df[scored_mask]["mutation"].tolist()
if not valid_muts:
    valid_muts = ranked_df["mutation"].tolist()

persisted_cmp = st.session_state.get("_persisted_state", {}).get("comparison_mutations", [])
saved_sel = [m for m in persisted_cmp if m in valid_muts]
if not saved_sel:
    if len(valid_muts) >= 4:
        saved_sel = [valid_muts[0], valid_muts[len(valid_muts) // 3], valid_muts[2 * len(valid_muts) // 3], valid_muts[-1]]
    else:
        saved_sel = valid_muts[:4]

selected = st.multiselect(
    "Choose 2–8 mutations to compare",
    options=valid_muts,
    default=saved_sel,
    max_selections=8,
    key="mc_selected",
)

if selected != st.session_state.get("_persisted_state", {}).get("comparison_mutations"):
    persist_ui_updates(comparison_mutations=list(selected))

if len(selected) < 2:
    st.info("Select at least 2 mutations above to display side-by-side comparisons.", title="Selection needed")
    st.stop()

comp_df = compare_mutations(ranked_df, selected)
if score_col != "predicted_score":
    comp_df["predicted_score"] = comp_df[score_col]

with st.grid(min(4, len(comp_df)), min_column_width=170, gap="medium"):
    for _, row in comp_df.iterrows():
        delta_txt = (
            "Reference"
            if pd.isna(row.get("delta_vs_first")) or row["mutation"] == comp_df.iloc[0]["mutation"]
            else f"{row['delta_vs_first']:+.4f} vs {comp_df.iloc[0]['mutation']}"
        )
        st.metric(str(row["mutation"]), fmt_score(row[score_col]), delta_txt, border=True, height="stretch")

st.space("small")

c1, c2 = st.columns([3, 2], gap="medium")
with c1.card("Score comparison chart", icon=":material/grouped_bar_chart:"):
    st.plotly_chart(comparison_bar_chart(comp_df, height=370), width="stretch", alt="Grouped bar chart comparing selected mutations")
with c2.card("3D structural positions", icon=":material/view_in_ar:"):
    if not struct_df.empty:
        pos_list = sorted({int(p) for p in comp_df["position"].dropna().tolist()})
        st.plotly_chart(
            protein_3d_backbone_plot(struct_df, highlight_positions=pos_list, title="Compared Sites on 3D Backbone", height=370),
            width="stretch",
            alt="3D C-alpha backbone highlighting compared sites",
        )
    else:
        st.info("Upload a `.pdb` structure to highlight compared residues in 3D.", title="No PDB loaded")

with st.card("Detailed side-by-side table", icon=":material/table_chart:"):
    cols = [c for c in ["mutation", "rank", "predicted_score", "delta_vs_first", "alignment_only_score", "dms_score", "mean_burial", "mean_rsa", "mean_conservation"] if c in comp_df.columns]
    st.dataframe(
        comp_df[cols],
        hide_index=True,
        width="stretch",
        column_config={
            "rank": st.column_config.NumberColumn("Rank", format="%d"),
            "predicted_score": st.column_config.NumberColumn("Primary Score", format="%+.4f"),
            "delta_vs_first": st.column_config.NumberColumn("Δ vs First", format="%+.4f"),
            "alignment_only_score": st.column_config.NumberColumn("Alignment-Only", format="%+.4f"),
            "dms_score": st.column_config.NumberColumn("Exp. DMS", format="%.4f"),
            "mean_burial": st.column_config.NumberColumn("Burial (1-RSA)", format="%.3f"),
            "mean_rsa": st.column_config.NumberColumn("RSA", format="%.3f"),
            "mean_conservation": st.column_config.NumberColumn("Conservation", format="%.3f"),
        },
        alt="Detailed numerical comparison table",
    )

with st.card("Pairwise score difference matrix (row − column)", icon=":material/grid_on:"):
    diff_mat = pairwise_score_differences(comp_df, score_col=score_col)
    st.dataframe(diff_mat.map(lambda v: fmt_score(v) if pd.notna(v) else "N/A"), width="stretch", alt="Pairwise difference matrix")
    st.caption(f"Live dataset Spearman ρ = **{fmt_metric(ws['eval_metrics'].get('spearman_rho'))}**.")
