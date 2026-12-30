"""Mutation Analysis page — interactive command view, 3D backbone, & site scan."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app.shared import persist_ui_updates, require_workspace, tag_html
from src.aminograpes.validation import validate_batch, validate_mutation
from src.utils.config import AA_LIST
from src.utils.helpers import describe_substitution_properties, fmt_metric, fmt_score
from src.visualization.charts import (
    fitness_distribution_plot,
    protein_3d_backbone_plot,
    site_saturation_bar_chart,
)

ws = require_workspace("Mutation Analysis")
bundle = ws["bundle"]
model = ws["model"]
ranked_df = ws["ranked_df"]
struct_df = ws["struct_df"]
wt_seq = bundle.wt_sequence
score_col = ws.get("primary_score_col", "predicted_score")

st.caption("Score single or multi-site mutations, inspect the 3D protein structure, and check all 20 amino-acid substitutions at any site.")

if model is None:
    st.warning(
        f"Active dataset mode is **`{ws['data_mode']}`**. "
        "Full AminoGrapes structure-weighted scoring requires both an MSA (`.a2m`/`.fasta`) and a 3D structure (`.pdb`).",
        title="Partial resource mode",
    )

tab_single, tab_batch = st.tabs([":material/biotech: Single / Multi-Site Scorer", ":material/playlist_add_check: Batch Scorer"])

with tab_single:
    # 1-click demo presets computed live from the active dataset
    scored_only = ranked_df[pd.to_numeric(ranked_df[score_col], errors="coerce").notna()]
    if not scored_only.empty:
        best_row = scored_only.sort_values(score_col, ascending=False).iloc[0]
        worst_row = scored_only.sort_values(score_col, ascending=True).iloc[0]
        buried_rows = scored_only[pd.to_numeric(scored_only.get("mean_burial"), errors="coerce").notna()]
        core_row = (
            buried_rows.sort_values("mean_burial", ascending=False).iloc[0]
            if not buried_rows.empty
            else best_row
        )
        p1, p2, p3, _ = st.columns([1.1, 1.1, 1.1, 1.7], gap="small")
        presets = [
            (p1, f"Best Tolerated ({best_row['mutation']})", best_row, "preset_best"),
            (p2, f"Most Disruptive ({worst_row['mutation']})", worst_row, "preset_worst"),
            (p3, f"Deep Core ({core_row['mutation']})", core_row, "preset_core"),
        ]
        for col_btn, lbl, prow, pkey in presets:
            if col_btn.button(lbl, key=pkey, width="stretch", icon=":material/bolt:"):
                p_pos = int(prow["position"]) if pd.notna(prow.get("position")) else 1
                p_mut = str(prow["mutation"])
                p_aa = str(prow["mut_aa"]) if pd.notna(prow.get("mut_aa")) else p_mut[-1]
                st.session_state["ma_pos"] = max(1, min(len(wt_seq), p_pos))
                st.session_state[f"ma_aa_pill_{st.session_state['ma_pos']}"] = p_aa
                st.session_state["ma_custom_input"] = p_mut
                st.session_state["_ma_last_built"] = p_mut
                st.session_state["_ma_user_edited_pos"] = st.session_state["ma_pos"]
                st.session_state["_ma_user_edited_aa"] = p_aa
                st.rerun()

    with st.card("Build or Type a Mutation", icon=":material/tune:", caption="Pick a position and amino acid, or type a code like S1A or A12G:K45R"):
        c_pos, c_txt = st.columns([1, 2], vertical_alignment="bottom")
        default_pos = int(st.session_state.get("_persisted_state", {}).get("last_pos") or min(12, len(wt_seq)))
        default_pos = max(1, min(len(wt_seq), default_pos))
        pos = c_pos.number_input(
            f"Residue position (1–{len(wt_seq)})",
            min_value=1,
            max_value=len(wt_seq),
            value=default_pos,
            step=1,
            key="ma_pos",
        )
        wt_at_pos = wt_seq[int(pos) - 1]
        default_mut_aa = "A" if wt_at_pos != "A" else "G"

        selected_aa = st.pills(
            f"Substitute {wt_at_pos}{int(pos)} with amino acid",
            AA_LIST,
            default=default_mut_aa,
            key=f"ma_aa_pill_{int(pos)}",
        )
        built_code = f"{wt_at_pos}{int(pos)}{selected_aa or default_mut_aa}"
        if (
            not str(st.session_state.get("ma_custom_input") or "").strip()
            or st.session_state.get("_ma_last_built") != built_code
        ):
            if not str(st.session_state.get("ma_custom_input") or "").strip():
                st.session_state["ma_custom_input"] = built_code
            elif st.session_state.get("_ma_user_edited_pos") != int(pos) or st.session_state.get("_ma_user_edited_aa") != selected_aa:
                st.session_state["ma_custom_input"] = built_code
            st.session_state["_ma_last_built"] = built_code
        st.session_state["_ma_user_edited_pos"] = int(pos)
        st.session_state["_ma_user_edited_aa"] = selected_aa

        raw_mut = c_txt.text_input(
            "Mutation identifier (builder syncs automatically, or type custom)",
            key="ma_custom_input",
            help="Single mutation: <WT><pos><MUT>. Multi-mutant: colon-separated (e.g., K12R:D35E).",
        )
        if not str(raw_mut or "").strip():
            raw_mut = built_code

    persisted = st.session_state.get("_persisted_state", {})
    if raw_mut != persisted.get("last_mutation") or int(pos) != persisted.get("last_pos"):
        persist_ui_updates(last_mutation=raw_mut, last_pos=int(pos))

    if model is not None:
        score_res = model.score_mutation(raw_mut)
        is_valid = score_res.is_valid
        errors = score_res.errors
        warnings = score_res.warnings
        norm_mut = score_res.mutation
        pred_score = score_res.predicted_score
        align_score = score_res.alignment_only_score
        mean_burial = score_res.mean_burial
        mean_rsa = score_res.mean_rsa
        n_subs = score_res.num_substitutions
        site_details = score_res.site_details
    else:
        v = validate_mutation(raw_mut, wt_seq)
        is_valid = v.is_valid
        errors = v.errors
        warnings = v.warnings
        norm_mut = v.normalized or raw_mut
        n_subs = len(v.substitutions)
        pred_score = None
        align_score = None
        mean_burial = None
        mean_rsa = None
        site_details = [{"position": s.position, "wt_aa": s.wt, "mut_aa": s.mut} for s in v.substitutions]

    if not is_valid:
        for err in errors:
            st.error(err, title="Mutation validation failed")
    else:
        for w in warnings:
            st.warning(w)

        match_row = ranked_df[ranked_df["mutation"].astype(str).str.upper() == norm_mut.upper()]
        if pred_score is None and not match_row.empty and pd.notna(match_row.iloc[0].get(score_col)):
            pred_score = float(match_row.iloc[0][score_col])
        rank_val = int(match_row.iloc[0]["rank"]) if not match_row.empty and pd.notna(match_row.iloc[0]["rank"]) else None
        dms_val = float(match_row.iloc[0]["dms_score"]) if not match_row.empty and pd.notna(match_row.iloc[0]["dms_score"]) else None
        pct_val = float(match_row.iloc[0]["percentile"]) if not match_row.empty and pd.notna(match_row.iloc[0]["percentile"]) else None

        col_left, col_right = st.columns([3, 2], gap="medium")

        with col_left:
            score_tag = (
                "Predicted favorable / neutral"
                if (pred_score is not None and pred_score >= 0)
                else ("Predicted deleterious" if pred_score is not None else "Validated substitution")
            )
            badge_cls = "mtx-badge-cyan" if (pred_score is None or pred_score >= 0) else "mtx-badge-pink"
            st.html(
                f"""
                <div class="mtx-mut-banner">
                  <span class="mtx-badge {badge_cls}">{score_tag}</span>
                  <span class="mtx-badge mtx-badge-blue">{n_subs} substitution(s)</span>
                  <div class="mtx-mut-code">{norm_mut}</div>
                  <div style="color:#CBD5E1;font-size:0.88rem;">
                    Dataset: <strong>{ws['metadata'].get('virus_short', '')}</strong> ({ws['metadata'].get('dms_id', '')}) &middot;
                    Computational tolerance estimate (not a clinical or pathogenicity rating).
                  </div>
                </div>
                """
            )
            with st.grid(2, min_column_width=165, gap="small"):
                st.metric(
                    "Predicted Score S(m)" if model is not None else "Dataset score",
                    fmt_score(pred_score),
                    f"Sequence-only: {fmt_score(align_score)}" if align_score is not None else f"Mode: {ws['data_mode']}",
                    help="Higher (positive/near 0) = more tolerated; lower (negative) = more disruptive.",
                    border=True,
                    height="stretch",
                )
                st.metric(
                    "Core Burial (0–1)",
                    fmt_metric(mean_burial, 3),
                    f"Surface exposure: {fmt_metric(mean_rsa, 3)}" if mean_rsa is not None else "Requires PDB",
                    help="1.0 = buried inside protein core (higher weight); 0.0 = on the outer surface.",
                    border=True,
                    height="stretch",
                )
                st.metric(
                    "Assay Rank",
                    f"#{rank_val:,}" if rank_val is not None else "Unlisted",
                    f"Top {100-pct_val:.1f}%" if pct_val is not None else "Custom input",
                    help="Position of this mutation among all mutations in the dataset (1 = highest predicted tolerance).",
                    border=True,
                    height="stretch",
                )
                st.metric(
                    "Lab DMS Score",
                    fmt_metric(dms_val, 4) if dms_val is not None else "Not assayed",
                    "Real experiment" if dms_val is not None else "In-silico only",
                    help="Actual experimental fitness measured in the laboratory (when available).",
                    border=True,
                    height="stretch",
                )

            if model is not None and site_details:
                with st.card("Per-site scoring decomposition", icon=":material/functions:"):
                    det_df = pd.DataFrame(site_details)
                    st.dataframe(
                        det_df,
                        hide_index=True,
                        width="stretch",
                        column_config={
                            "f_wt": st.column_config.NumberColumn("f(WT)", format="%.5f"),
                            "f_mut": st.column_config.NumberColumn("f(Mut)", format="%.5f"),
                            "log_odds": st.column_config.NumberColumn("ln f(mut)/f(wt)", format="%+.4f"),
                            "rsa": st.column_config.NumberColumn("RSA", format="%.3f"),
                            "burial_weight": st.column_config.NumberColumn("B = 1-RSA", format="%.3f"),
                            "weighted_contribution": st.column_config.NumberColumn("B × log-odds", format="%+.4f"),
                            "conservation": st.column_config.NumberColumn("Conservation", format="%.3f"),
                            "site_neff": st.column_config.NumberColumn("Site Neff", format="%.1f"),
                        },
                        alt="Exact AminoGrapes calculation breakdown",
                    )

        with col_right:
            if not struct_df.empty:
                color_opt = st.segmented_control(
                    "3D coloring",
                    ["burial_weight", "plddt"],
                    format_func=lambda x: "Burial (1-RSA)" if x == "burial_weight" else "AF2 pLDDT",
                    default="burial_weight",
                    required=True,
                    key="ma_3d_color",
                )
                hl_positions = [d["position"] for d in site_details]
                st.plotly_chart(
                    protein_3d_backbone_plot(
                        struct_df=struct_df,
                        highlight_positions=hl_positions,
                        color_by=color_opt,
                        title=f"3D Cα Backbone — {', '.join(f'Pos {p}' for p in hl_positions)}",
                        height=395,
                    ),
                    width="stretch",
                    alt="Interactive 3D C-alpha protein backbone with selected mutated position highlighted",
                )
                st.caption("Drag to rotate · Scroll to zoom · Bright white marker = selected mutation site.")
            else:
                st.info("Upload a `.pdb` or `.cif` structure to enable interactive 3D Cα backbone visualization.", title="3D structure not uploaded")

        st.space("small")
        first = site_details[0]
        prop_rows = describe_substitution_properties(first["wt_aa"], first["mut_aa"], first["position"])
        rows_html = ""
        for r in prop_rows:
            v = "pink" if r["Tag"] in ("CLASS CHANGE", "LARGE SHIFT", "STERIC SHIFT") else ("blue" if r["Tag"] in ("MODERATE SHIFT", "MODERATE") else "cyan")
            rows_html += (
                f"<tr><td><strong>{r['Parameter']}</strong></td>"
                f"<td>{r['Wild Type']}</td>"
                f"<td>{r['Variant']}</td>"
                f"<td><code>{r['Delta']}</code></td>"
                f"<td>{tag_html(r['Tag'], v)}</td></tr>"
            )
        with st.card("Physical & Chemical Changes", icon=":material/compare:"):
            st.html(
                f"""
                <div class="mtx-table-wrap">
                  <table class="mtx-table">
                    <thead><tr><th>Parameter</th><th>Wild Type</th><th>Variant</th><th>Delta</th><th>Descriptor</th></tr></thead>
                    <tbody>{rows_html}</tbody>
                  </table>
                </div>
                """
            )

        if model is not None:
            c_dist, c_sat = st.columns(2, gap="medium")
            with c_dist.card("Where This Mutation Falls", icon=":material/ssid_chart:"):
                st.plotly_chart(
                    fitness_distribution_plot(
                        ranked_df,
                        highlight_mutation=norm_mut,
                        highlight_score=pred_score,
                        score_col=score_col,
                        title="Score Distribution",
                        height=330,
                    ),
                    width="stretch",
                    alt="Histogram showing where the selected mutation falls relative to wild type",
                )
            with c_sat.card("All 20 Amino-Acid Substitutions", icon=":material/grid_view:"):
                sat_df = model.site_saturation_scores(first["position"])
                st.plotly_chart(
                    site_saturation_bar_chart(sat_df, first["position"], first["wt_aa"], height=330),
                    width="stretch",
                    alt="Bar chart of predicted scores for all 20 amino acids at the selected position",
                )

with tab_batch:
    with st.card("Batch mutation validator & scorer", icon=":material/upload_file:"):
        batch_text = st.text_area(
            "Enter one mutation per line (or comma-separated)",
            value=f"{wt_seq[0]}1A\n{wt_seq[min(4,len(wt_seq)-1)]}{min(5,len(wt_seq))}G\nINVALID999X",
            height=130,
            key="ma_batch_input",
        )
        if st.button("Validate & score batch", type="primary", icon=":material/play_arrow:", key="ma_batch_run"):
            tokens = [t.strip() for line in batch_text.splitlines() for t in line.split(",") if t.strip()]
            vlist = validate_batch(tokens, wt_seq)
            rows = []
            for v in vlist:
                if v.is_valid and model is not None:
                    sr = model.score_mutation(v.normalized or v.raw_input)
                    rows.append(
                        {
                            "Input": v.raw_input,
                            "Status": "Valid",
                            "Normalized": sr.mutation,
                            "AminoGrapes S(m)": sr.predicted_score,
                            "Alignment-Only": sr.alignment_only_score,
                            "Burial (1-RSA)": sr.mean_burial,
                            "Notes": "; ".join(sr.warnings),
                        }
                    )
                elif v.is_valid:
                    rows.append(
                        {
                            "Input": v.raw_input,
                            "Status": "Valid (syntax)",
                            "Normalized": v.normalized or v.raw_input,
                            "AminoGrapes S(m)": None,
                            "Alignment-Only": None,
                            "Burial (1-RSA)": None,
                            "Notes": "Requires MSA + PDB for AminoGrapes score.",
                        }
                    )
                else:
                    rows.append(
                        {
                            "Input": v.raw_input,
                            "Status": "Invalid",
                            "Normalized": "",
                            "AminoGrapes S(m)": None,
                            "Alignment-Only": None,
                            "Burial (1-RSA)": None,
                            "Notes": "; ".join(v.errors),
                        }
                    )
            out_df = pd.DataFrame(rows)
            st.dataframe(out_df, hide_index=True, width="stretch", alt="Batch mutation validation and scoring table")
            st.download_button(
                "Download batch results (CSV)",
                data=out_df.to_csv(index=False).encode("utf-8"),
                file_name=f"{ws['metadata']['dms_id']}_batch_scores.csv",
                mime="text/csv",
                icon=":material/download:",
            )
