"""Mutation Rankings page — sort, search, filter, visualize, and export ranked mutations."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app.shared import persist_ui_updates, require_workspace
from src.analysis.ranking import rank_mutations
from src.utils.helpers import dataframe_to_csv_bytes
from src.visualization.charts import ranking_bar_chart

ws = require_workspace("Mutation Rankings")
ranked_base = ws["ranked_df"]
meta = ws["metadata"]
score_col = ws.get("primary_score_col", "predicted_score")

st.caption("Organize mutations by predicted fitness score. Higher predicted score reflects sequence/structural tolerance — not viral pathogenicity or infectivity.")

with st.card("Ranking filters", icon=":material/filter_list:"):
    c1, c2, c3 = st.columns([1.2, 1.5, 1], vertical_alignment="bottom")
    sort_dir = c1.segmented_control(
        "Sort order",
        ["Highest first", "Lowest first"],
        default=st.session_state.get("_persisted_state", {}).get("ranking_sort") or "Highest first",
        required=True,
        key="rk_sort",
    )
    query = c2.text_input("Search mutation", placeholder="e.g., R52, A12G", key="rk_search")
    only_scored = c3.toggle("Scored only", value=True, key="rk_only_scored")

    persisted = st.session_state.get("_persisted_state", {})
    if query != persisted.get("ranking_search") or sort_dir != persisted.get("ranking_sort"):
        persist_ui_updates(ranking_search=query, ranking_sort=sort_dir)

    pos_vals = pd.to_numeric(ranked_base["position"], errors="coerce").dropna()
    pos_min, pos_max = (int(pos_vals.min()), int(pos_vals.max())) if len(pos_vals) else (1, max(1, meta["sequence_length"]))
    sc_vals = pd.to_numeric(ranked_base[score_col], errors="coerce").dropna()
    sc_min, sc_max = (float(sc_vals.min()), float(sc_vals.max())) if len(sc_vals) else (-5.0, 5.0)
    if abs(sc_max - sc_min) < 1e-4:
        sc_min, sc_max = sc_min - 1.0, sc_max + 1.0

    fc1, fc2, fc3 = st.columns(3)
    pos_range = fc1.slider("Position range", min_value=pos_min, max_value=max(pos_min + 1, pos_max), value=(pos_min, max(pos_min + 1, pos_max)), key="rk_pos_range")
    burial_range = fc2.slider("Burial weight (1-RSA)", 0.0, 1.0, (0.0, 1.0), 0.05, key="rk_burial")
    score_range = fc3.slider("Score range", float(round(sc_min - 0.01, 2)), float(round(sc_max + 0.01, 2)), (float(round(sc_min - 0.01, 2)), float(round(sc_max + 0.01, 2))), key="rk_score_range")

ascending = sort_dir == "Lowest first"
re_ranked = rank_mutations(ranked_base.drop(columns=["rank", "percentile"], errors="ignore"), score_col=score_col, ascending=ascending)
has_burial = pd.to_numeric(re_ranked["mean_burial"], errors="coerce").notna().any()

df_filt = re_ranked.copy()
if only_scored:
    df_filt = df_filt[pd.to_numeric(df_filt[score_col], errors="coerce").notna()]
if query and query.strip():
    df_filt = df_filt[df_filt["mutation"].astype(str).str.upper().str.contains(query.strip().upper(), na=False)]
if only_scored:
    sc_num = pd.to_numeric(df_filt[score_col], errors="coerce")
    df_filt = df_filt[(sc_num >= score_range[0]) & (sc_num <= score_range[1])]
if "position" in df_filt.columns:
    pos_num = pd.to_numeric(df_filt["position"], errors="coerce")
    pos_mask = (pos_num >= pos_range[0]) & (pos_num <= pos_range[1])
    df_filt = df_filt[pos_mask if only_scored else (pos_mask | pos_num.isna())]
if only_scored and has_burial:
    b_num = pd.to_numeric(df_filt["mean_burial"], errors="coerce")
    df_filt = df_filt[(b_num >= burial_range[0]) & (b_num <= burial_range[1])]
filtered = df_filt.reset_index(drop=True)

chart_df = filtered.copy()
if score_col != "predicted_score":
    chart_df["predicted_score"] = chart_df[score_col]

c_chart, c_info = st.columns([2, 1], gap="medium")
with c_chart.card("Top / bottom ranked chart", icon=":material/bar_chart:"):
    st.plotly_chart(
        ranking_bar_chart(chart_df, n=15, mode="bottom" if ascending else "top", height=380),
        width="stretch",
        alt="Horizontal bar chart of ranked mutations",
    )
with c_info.card("Filtered slice summary", icon=":material/summarize:"):
    st.metric("Matching mutations", f"{len(filtered):,}", f"of {len(ranked_base):,} total", border=True)
    fin = pd.to_numeric(filtered[score_col], errors="coerce").dropna()
    if len(fin):
        st.metric(f"Mean ({score_col})", f"{fin.mean():+.4f}", border=True)
        st.metric(f"Median ({score_col})", f"{fin.median():+.4f}", border=True)
    st.download_button(
        "Export filtered rankings (CSV)",
        data=dataframe_to_csv_bytes(filtered),
        file_name=f"{meta['dms_id']}_ranked_mutations.csv",
        mime="text/csv",
        icon=":material/download:",
        width="stretch",
    )

with st.card("Ranked mutation table", icon=":material/table_rows:"):
    cols = [c for c in ["rank", "percentile", "mutation", "predicted_score", "alignment_only_score", "dms_score", "mean_burial", "mean_rsa", "mean_conservation", "validation_warning"] if c in filtered.columns]
    st.dataframe(
        filtered[cols].head(500),
        hide_index=True,
        height=440,
        width="stretch",
        column_config={
            "rank": st.column_config.NumberColumn("Rank", format="%d"),
            "percentile": st.column_config.NumberColumn("Percentile", format="%.1f%%"),
            "predicted_score": st.column_config.NumberColumn("AminoGrapes S(m)", format="%+.4f"),
            "alignment_only_score": st.column_config.NumberColumn("Alignment-Only", format="%+.4f"),
            "dms_score": st.column_config.NumberColumn("Exp. DMS", format="%.4f"),
            "mean_burial": st.column_config.NumberColumn("Burial (1-RSA)", format="%.3f"),
            "mean_rsa": st.column_config.NumberColumn("RSA", format="%.3f"),
            "mean_conservation": st.column_config.NumberColumn("Conservation", format="%.3f"),
        },
        alt="Sortable table of ranked mutations",
    )
    if len(filtered) > 500:
        st.caption(f"Displaying first 500 of {len(filtered):,} rows. Use the CSV export button above for the full table.")
