"""Dataset Explorer page — inspect active dataset + full 31-assay ProteinGym v1.3 viral catalog."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app.shared import render_no_data_onboarding
from src.data.custom_loader import load_viral_catalog
from src.data.preprocessing import inspect_dms_dataframe

ws = st.session_state.get("_workspace")

st.caption("Browse the official ProteinGym v1.3 31-assay viral catalog and audit the active dataset's metadata, sequence, missingness, and mutation records.")

tab_active, tab_catalog = st.tabs([":material/fact_check: Active dataset audit", ":material/public: ProteinGym v1.3 Viral Catalog (31 assays)"])

with tab_catalog:
    catalog_df = load_viral_catalog()
    if catalog_df.empty:
        st.warning("`data/raw/DMS_substitutions.csv` not found.")
    else:
        st.caption(
            f"Showing all **{len(catalog_df)} viral DMS assays** from `DMS_substitutions.csv` (ProteinGym v1.3, MIT License). "
            "AminoGrapes Model 01 is specifically validated on these viral assays."
        )
        cat_search = st.text_input("Filter viral catalog (DMS_id, UniProt_ID, author, title)", key="cat_search")
        view_cat = catalog_df
        if cat_search.strip():
            q = cat_search.strip().lower()
            mask = view_cat.astype(str).apply(lambda col: col.str.lower().str.contains(q, na=False)).any(axis=1)
            view_cat = view_cat[mask]
        show_cols = [c for c in ["DMS_id", "Local Status", "UniProt_ID", "seq_len", "DMS_total_number_mutants", "coarse_selection_type", "first_author", "year", "MSA_filename", "pdb_file"] if c in view_cat.columns]
        st.dataframe(view_cat[show_cols], hide_index=True, width="stretch", height=420, alt="Official 31 viral assays in ProteinGym v1.3")

with tab_active:
    if ws is None:
        render_no_data_onboarding("Dataset Explorer")
        st.stop()

    bundle = ws["bundle"]
    meta = ws["metadata"]
    dms_raw = ws["dms_raw"]
    audit = inspect_dms_dataframe(dms_raw, bundle.wt_sequence)

    with st.grid(4, min_column_width=180, gap="medium"):
        st.metric("Total records", f"{audit['total_rows']:,}", border=True, height="stretch")
        st.metric("Single mutants", f"{audit['single_mutants']:,}", border=True, height="stretch")
        st.metric("Multi mutants", f"{audit['multi_mutants']:,}", border=True, height="stretch")
        st.metric(
            "Exp. DMS coverage",
            f"{audit['dms_score_available']:,}",
            f"{audit['dms_score_missing']:,} missing",
            border=True,
            height="stretch",
        )

    st.space("small")

    left, right = st.columns([3, 2], gap="medium")
    with left.card("Dataset metadata & provenance", icon=":material/description:"):
        info_rows = [
            ("Dataset / DMS ID", meta.get("dms_id", "N/A")),
            ("Protein", meta.get("protein_name", "N/A")),
            ("Data mode", ws.get("data_mode", "N/A")),
            ("Source", meta.get("source", "N/A")),
            ("License", meta.get("license", "N/A")),
            ("MSA file", meta.get("msa_file", "N/A")),
            ("Precomputed .npy weights", meta.get("external_weights_file", "Not used")),
            ("Structure PDB", meta.get("structure_file", "N/A")),
        ]
        st.dataframe(
            pd.DataFrame(info_rows, columns=["Field", "Value"]),
            hide_index=True,
            width="stretch",
            alt="Dataset metadata and provenance table",
        )

    with right.card("Data quality & missing values", icon=":material/fact_check:"):
        miss_df = pd.DataFrame(
            [{"Column": k, "Missing": v, "Non-null": audit["total_rows"] - v} for k, v in audit["missing_counts"].items()]
        )
        st.dataframe(miss_df, hide_index=True, width="stretch", alt="Column-level missing value audit")
        st.caption(
            f"Duplicate mutation rows: **{audit['duplicate_mutations']}** · "
            f"Checked valid syntax sample: **{audit['sample_valid']}/{audit['sample_checked']}**"
        )

    with st.card("Wild-type reference sequence", icon=":material/genetics:", caption=f"{len(bundle.wt_sequence)} residues (1-based numbering)"):
        seq = bundle.wt_sequence
        lines = []
        for start in range(0, len(seq), 50):
            chunk = seq[start : start + 50]
            grouped = " ".join(chunk[i : i + 10] for i in range(0, len(chunk), 10))
            lines.append(f"{start + 1:>4d}  {grouped}")
        st.html(f'<div class="mtx-seq-box">{chr(10).join(lines)}</div>')

    st.space("small")

    with st.card("Mutation record explorer (experimental vs. predicted kept separate)", icon=":material/table_view:"):
        search = st.text_input("Filter by mutation identifier", placeholder="e.g., M1, K12, R52", key="ds_explorer_search")
        preview = ws["ranked_df"].copy()
        if search.strip():
            preview = preview[preview["mutation"].astype(str).str.upper().str.contains(search.strip().upper(), na=False)]
        display_cols = [c for c in ["mutation", "dms_score", "predicted_score", "alignment_only_score", "mean_burial", "dms_score_bin"] if c in preview.columns]
        st.caption(f"Showing {min(len(preview), 200):,} of {len(preview):,} records (`dms_score` = experimental, `predicted_score` = AminoGrapes).")
        st.dataframe(preview[display_cols].head(200), hide_index=True, width="stretch", alt="Filtered mutation records")
