"""Rankings & Compare page — filter, rank, export, and compare mutations side by side."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app.shared import persist_ui_updates, require_workspace
from src.analysis.comparison import compare_mutations, pairwise_score_differences
from src.analysis.ranking import rank_mutations
from src.utils.helpers import dataframe_to_csv_bytes, fmt_metric, fmt_score
from src.visualization.charts import comparison_bar_chart, protein_3d_backbone_plot, ranking_bar_chart

ws = require_workspace("Rankings & Compare")
ranked_base = ws["ranked_df"]
struct_df = ws["struct_df"]
meta = ws["metadata"]
score_col = ws.get("primary_score_col", "predicted_score")

st.caption("Rank all mutations by predicted fitness, filter by region or score, and compare specific variants side by side.")

tab_rank, tab_cmp = st.tabs([":material/leaderboard: All Rankings", ":material/compare_arrows: Compare Side by Side"])

with tab_rank:
    with st.card("Filter & Sort", icon=":material/filter_list:"):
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
        burial_range = fc2.slider("Core burial (0–1)", 0.0, 1.0, (0.0, 1.0), 0.05, key="rk_burial")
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
    with c_chart.card("Top / Bottom Mutations", icon=":material/bar_chart:"):
        st.plotly_chart(
            ranking_bar_chart(chart_df, n=15, mode="bottom" if ascending else "top", height=380),
            width="stretch",
            alt="Horizontal bar chart of ranked mutations",
        )
    with c_info.card("Filtered Summary", icon=":material/summarize:"):
        st.metric("Matching Mutations", f"{len(filtered):,}", f"of {len(ranked_base):,} total", border=True)
        fin = pd.to_numeric(filtered[score_col], errors="coerce").dropna()
        if len(fin):
            st.metric("Mean Score", f"{fin.mean():+.4f}", border=True)
            st.metric("Median Score", f"{fin.median():+.4f}", border=True)
        st.download_button(
            "Download Filtered CSV",
            data=dataframe_to_csv_bytes(filtered),
            file_name=f"{meta['dms_id']}_ranked_mutations.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )

    with st.card("Ranked Table", icon=":material/table_rows:"):
        cols = [c for c in ["rank", "percentile", "mutation", "predicted_score", "alignment_only_score", "dms_score", "mean_burial", "mean_conservation"] if c in filtered.columns]
        st.dataframe(
            filtered[cols].head(500),
            hide_index=True,
            height=420,
            width="stretch",
            column_config={
                "rank": st.column_config.NumberColumn("Rank", format="%d"),
                "percentile": st.column_config.NumberColumn("Percentile", format="%.1f%%"),
                "predicted_score": st.column_config.NumberColumn("Predicted Score", format="%+.4f"),
                "alignment_only_score": st.column_config.NumberColumn("Sequence Only", format="%+.4f"),
                "dms_score": st.column_config.NumberColumn("Lab Score", format="%.4f"),
                "mean_burial": st.column_config.NumberColumn("Burial (0–1)", format="%.3f"),
                "mean_conservation": st.column_config.NumberColumn("Conservation", format="%.3f"),
            },
            alt="Sortable table of ranked mutations",
        )

with tab_cmp:
    scored_mask = pd.to_numeric(ranked_base[score_col], errors="coerce").notna()
    valid_muts = ranked_base[scored_mask]["mutation"].tolist() or ranked_base["mutation"].tolist()

    persisted_cmp = st.session_state.get("_persisted_state", {}).get("comparison_mutations", [])
    saved_sel = [m for m in persisted_cmp if m in valid_muts]
    if not saved_sel:
        if len(valid_muts) >= 4:
            saved_sel = [valid_muts[0], valid_muts[len(valid_muts) // 3], valid_muts[2 * len(valid_muts) // 3], valid_muts[-1]]
        else:
            saved_sel = valid_muts[:4]

    selected = st.multiselect(
        "Pick 2 to 8 mutations to compare",
        options=valid_muts,
        default=saved_sel,
        max_selections=8,
        key="mc_selected",
    )

    if selected != st.session_state.get("_persisted_state", {}).get("comparison_mutations"):
        persist_ui_updates(comparison_mutations=list(selected))

    if len(selected) < 2:
        st.info("Select at least 2 mutations above to compare them side by side.")
    else:
        comp_df = compare_mutations(ranked_base, selected)
        if score_col != "predicted_score":
            comp_df["predicted_score"] = comp_df[score_col]

        with st.grid(min(4, len(comp_df)), min_column_width=170, gap="medium"):
            for _, row in comp_df.iterrows():
                delta_txt = (
                    "Baseline"
                    if pd.isna(row.get("delta_vs_first")) or row["mutation"] == comp_df.iloc[0]["mutation"]
                    else f"{row['delta_vs_first']:+.4f} vs {comp_df.iloc[0]['mutation']}"
                )
                st.metric(str(row["mutation"]), fmt_score(row[score_col]), delta_txt, border=True, height="stretch")

        st.space("small")

        c1, c2 = st.columns([3, 2], gap="medium")
        with c1.card("Score Comparison", icon=":material/grouped_bar_chart:"):
            st.plotly_chart(comparison_bar_chart(comp_df, height=360), width="stretch", alt="Grouped bar chart comparing selected mutations")
        with c2.card("3D Positions", icon=":material/view_in_ar:"):
            if not struct_df.empty:
                pos_list = sorted({int(p) for p in comp_df["position"].dropna().tolist()})
                st.plotly_chart(
                    protein_3d_backbone_plot(struct_df, highlight_positions=pos_list, title="Selected Sites on 3D Structure", height=360),
                    width="stretch",
                    alt="3D backbone highlighting compared sites",
                )
            else:
                st.info("Upload a `.pdb` file to view compared sites in 3D.")

        with st.card("Side-by-Side Table", icon=":material/table_chart:"):
            cols = [c for c in ["mutation", "rank", "predicted_score", "delta_vs_first", "alignment_only_score", "dms_score", "mean_burial", "mean_conservation"] if c in comp_df.columns]
            st.dataframe(comp_df[cols], hide_index=True, width="stretch")

        with st.card("Pairwise Score Differences (Row − Column)", icon=":material/grid_on:"):
            diff_mat = pairwise_score_differences(comp_df, score_col=score_col)
            st.dataframe(diff_mat.map(lambda v: fmt_score(v) if pd.notna(v) else "N/A"), width="stretch")
            st.caption(f"Dataset accuracy (Spearman ρ): **{fmt_metric(ws['eval_metrics'].get('spearman_rho'))}**.")
