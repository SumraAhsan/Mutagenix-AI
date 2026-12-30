"""Datasets & Sequence page — inspect active dataset, WT sequence, conservation, and 31-assay catalog."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from app.shared import render_no_data_onboarding
from src.data.custom_loader import load_viral_catalog
from src.data.preprocessing import compute_amino_acid_composition, inspect_dms_dataframe
from src.utils.config import AA_CLASS, AA_FULL_NAME, KYTE_DOOLITTLE, RESIDUE_MASS_DA
from src.visualization.charts import aa_composition_chart, conservation_burial_track

ws = st.session_state.get("_workspace")

st.caption("Explore the active viral protein, inspect its reference sequence and conservation, or browse all 31 ProteinGym assays.")

tab_seq, tab_audit, tab_catalog = st.tabs([
    ":material/genetics: Sequence & Conservation",
    ":material/fact_check: Dataset Audit & Records",
    ":material/public: 31-Assay Catalog",
])

with tab_seq:
    if ws is None:
        render_no_data_onboarding("Sequence & Conservation")
    else:
        bundle = ws["bundle"]
        evo = ws["evo"]
        evo_df = ws["evo_df"]
        model = ws["model"]
        struct_df = ws["struct_df"]
        seq = bundle.wt_sequence
        comp_df = compute_amino_acid_composition(seq)

        with st.grid(4, min_column_width=180, gap="medium"):
            st.metric("Sequence Length", f"{len(seq)} aa", help="Total number of amino acids in the wild-type protein.", border=True, height="stretch")
            st.metric(
                "Mean Conservation",
                f"{evo.conservation.mean():.3f}" if evo is not None else "No MSA",
                "0 to 1 scale",
                help="1.0 means a position rarely changes across related viruses; 0.0 means it varies freely.",
                border=True,
                height="stretch",
            )
            if model is not None:
                valid_b = model.burial_weights[pd.notna(model.burial_weights)]
                b_disp = f"{valid_b.mean():.3f}" if len(valid_b) else "N/A"
            elif not struct_df.empty:
                b_disp = f"{struct_df['burial_weight'].mean():.3f}"
            else:
                b_disp = "No PDB"
            st.metric("Core Burial (0–1)", b_disp, "1 = buried core", help="How deeply tucked inside the 3D protein the residues are (1 = core, 0 = surface).", border=True, height="stretch")
            st.metric("Amino Acid Types", f"{(comp_df['Count'] > 0).sum()} / 20", help="How many of the 20 standard amino acids appear in this protein.", border=True, height="stretch")

        st.space("small")

        with st.card("Inspect a Single Position", icon=":material/pin_drop:"):
            if evo is not None and not evo_df.empty:
                j1, j2, _ = st.columns([1.2, 1.2, 2.6], gap="small")
                most_cons_pos = int(evo_df.loc[evo_df["conservation"].idxmax(), "position"])
                most_var_pos = int(evo_df.loc[evo_df["conservation"].idxmin(), "position"])
                if j1.button(f"Most Conserved (Pos {most_cons_pos})", key="seq_jump_cons", width="stretch", icon=":material/lock:"):
                    st.session_state["seq_pos_lookup"] = most_cons_pos
                    st.rerun()
                if j2.button(f"Most Variable (Pos {most_var_pos})", key="seq_jump_var", width="stretch", icon=":material/shuffle:"):
                    st.session_state["seq_pos_lookup"] = most_var_pos
                    st.rerun()
            pos = st.slider("Residue position", min_value=1, max_value=len(seq), value=min(15, len(seq)), key="seq_pos_lookup")
            idx = pos - 1
            wt_aa = seq[idx]

            if evo is not None and not evo_df.empty:
                row = evo_df.iloc[idx]
                freq_disp = f"{row['wt_frequency']:.4f}"
                cons_disp = f"Most common: {row['consensus_aa']}"
            else:
                freq_disp = "No MSA"
                cons_disp = "Upload MSA"

            if model is not None:
                b_val = model.burial_weights[idx]
                r_val = model.rsa_values[idx]
                b_str = f"{b_val:.3f}" if pd.notna(b_val) else "Missing"
                r_str = f"Exposed: {r_val:.2f}" if pd.notna(r_val) else "No PDB"
            elif not struct_df.empty and pos in struct_df["position"].values:
                srow = struct_df[struct_df["position"] == pos].iloc[0]
                b_str = f"{srow['burial_weight']:.3f}"
                r_str = f"Exposed: {srow['rsa']:.2f}"
            else:
                b_str = "No PDB"
                r_str = "Upload PDB"

            with st.grid(4, min_column_width=160, gap="small"):
                st.metric("Wild-Type Residue", f"{wt_aa}{pos}", AA_FULL_NAME.get(wt_aa, ""), border=True, height="stretch")
                st.metric("Chemical Group", AA_CLASS.get(wt_aa, ""), f"Hydropathy {KYTE_DOOLITTLE.get(wt_aa, 0):+.1f}", help="Positive hydropathy = water-fearing; negative = water-loving.", border=True, height="stretch")
                st.metric("MSA Frequency", freq_disp, cons_disp, help="How often this amino acid appears at this position in related viruses.", border=True, height="stretch")
                st.metric("Core Burial", b_str, r_str, help="1.0 = deep inside the 3D core; 0.0 = exposed on the outer surface.", border=True, height="stretch")
            st.caption(f"Residue mass: **{RESIDUE_MASS_DA.get(wt_aa, 0):.2f} Da**")

        if evo is not None:
            burial_arr = model.burial_weights if model is not None else np.full(len(seq), np.nan, dtype=float)
            st.plotly_chart(
                conservation_burial_track(
                    positions=evo_df["position"].to_numpy(),
                    conservation=evo.conservation,
                    burial_weights=burial_arr,
                    highlight_pos=pos,
                ),
                width="stretch",
                alt="Sequence conservation and structural burial across residue positions",
            )

        c1, c2 = st.columns([1.35, 1.15], gap="medium")
        with c1.card("Amino-Acid Breakdown", icon=":material/bar_chart:"):
            st.plotly_chart(aa_composition_chart(comp_df), width="stretch", alt="Bar chart of amino-acid counts")
        with c2.card("Composition Table", icon=":material/table_chart:"):
            st.dataframe(
                comp_df,
                hide_index=True,
                height=330,
                width="stretch",
                column_config={
                    "AA": st.column_config.TextColumn("AA", width="small"),
                    "Name": st.column_config.TextColumn("Name", width="small"),
                    "Class": st.column_config.TextColumn("Group", width="small"),
                    "Count": st.column_config.NumberColumn("Count", width="small"),
                    "Percentage": st.column_config.NumberColumn("Share %", format="%.1f%%", width="small"),
                },
                alt="Amino-acid composition table",
            )

with tab_audit:
    if ws is None:
        render_no_data_onboarding("Dataset Audit")
    else:
        bundle = ws["bundle"]
        meta = ws["metadata"]
        dms_raw = ws["dms_raw"]
        audit = inspect_dms_dataframe(dms_raw, bundle.wt_sequence)

        with st.grid(4, min_column_width=180, gap="medium"):
            st.metric("Total Rows", f"{audit['total_rows']:,}", border=True, height="stretch")
            st.metric("Single Mutations", f"{audit['single_mutants']:,}", border=True, height="stretch")
            st.metric("Multi Mutations", f"{audit['multi_mutants']:,}", border=True, height="stretch")
            st.metric("Lab DMS Scores", f"{audit['dms_score_available']:,}", f"{audit['dms_score_missing']:,} missing", border=True, height="stretch")

        st.space("small")

        left, right = st.columns([3, 2], gap="medium")
        with left.card("Dataset Details", icon=":material/description:"):
            info_rows = [
                ("Dataset ID", meta.get("dms_id", "N/A")),
                ("Protein", meta.get("protein_name", "N/A")),
                ("Source", meta.get("source", "N/A")),
                ("License", meta.get("license", "N/A")),
                ("Alignment File", meta.get("msa_file", "N/A")),
                ("3D Structure File", meta.get("structure_file", "N/A")),
            ]
            st.dataframe(pd.DataFrame(info_rows, columns=["Field", "Value"]), hide_index=True, width="stretch")

        with right.card("Data Quality Check", icon=":material/fact_check:"):
            miss_df = pd.DataFrame(
                [{"Column": k, "Missing": v, "Present": audit["total_rows"] - v} for k, v in audit["missing_counts"].items()]
            )
            st.dataframe(miss_df, hide_index=True, width="stretch")
            st.caption(f"Duplicate rows: **{audit['duplicate_mutations']}** · Valid syntax: **{audit['sample_valid']}/{audit['sample_checked']}**")

        with st.card("Reference Sequence", icon=":material/genetics:", caption=f"{len(bundle.wt_sequence)} residues (1-based)"):
            seq = bundle.wt_sequence
            lines = []
            for start in range(0, len(seq), 50):
                chunk = seq[start : start + 50]
                grouped = " ".join(chunk[i : i + 10] for i in range(0, len(chunk), 10))
                lines.append(f"{start + 1:>4d}  {grouped}")
            st.html(f'<div class="mtx-seq-box">{chr(10).join(lines)}</div>')

        with st.card("Mutation Records", icon=":material/table_view:"):
            search = st.text_input("Search mutation", placeholder="e.g., M1, K12, R52", key="ds_explorer_search")
            preview = ws["ranked_df"].copy()
            if search.strip():
                preview = preview[preview["mutation"].astype(str).str.upper().str.contains(search.strip().upper(), na=False)]
            display_cols = [c for c in ["mutation", "dms_score", "predicted_score", "alignment_only_score", "mean_burial"] if c in preview.columns]
            st.caption(f"Showing {min(len(preview), 200):,} of {len(preview):,} records.")
            st.dataframe(preview[display_cols].head(200), hide_index=True, width="stretch")

with tab_catalog:
    catalog_df = load_viral_catalog()
    if catalog_df.empty:
        st.warning("`data/raw/DMS_substitutions.csv` not found.")
    else:
        st.caption(f"All **{len(catalog_df)} viral assays** from ProteinGym v1.3. Three are bundled locally for instant offline use.")
        cat_search = st.text_input("Filter catalog", placeholder="Search by virus, protein, or author...", key="cat_search")
        view_cat = catalog_df
        if cat_search.strip():
            q = cat_search.strip().lower()
            mask = view_cat.astype(str).apply(lambda col: col.str.lower().str.contains(q, na=False)).any(axis=1)
            view_cat = view_cat[mask]
        show_cols = [c for c in ["DMS_id", "Local Status", "UniProt_ID", "seq_len", "DMS_total_number_mutants", "first_author", "year"] if c in view_cat.columns]
        st.dataframe(view_cat[show_cols], hide_index=True, width="stretch", height=440)
