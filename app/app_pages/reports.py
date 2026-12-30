"""Reports & Docs page — export CSV/JSON/PNG/PDF and read methodology & citations."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app.shared import render_no_data_onboarding
from src.utils.config import (
    BENCHMARK_LICENSE,
    BENCHMARK_SOURCE,
    CORE_METHOD,
    METHOD_DOI,
    METHOD_ORIGINAL_AUTHOR,
    METHOD_ORIGINAL_ORG,
    METHOD_PAPER_TITLE,
    PROJECT_DEVELOPER,
    PROJECT_NAME,
    PROJECT_OWNER,
    PROJECT_VERSION,
    SCIENTIFIC_DISCLAIMER,
)
from src.utils.helpers import (
    dataframe_to_csv_bytes,
    dict_to_json_bytes,
    generate_pdf_summary,
)
from src.visualization.charts import render_matplotlib_summary_png

ws = st.session_state.get("_workspace")

st.caption("Download publication-ready tables, figures, and PDF summaries, or review how Mutagenix AI works.")

tab_export, tab_docs = st.tabs([":material/download: Export Reports", ":material/menu_book: How It Works & Citations"])

with tab_export:
    if ws is None:
        render_no_data_onboarding("Export Reports")
    else:
        meta = ws["metadata"]
        stats = ws["summary_stats"]
        ev = ws["eval_metrics"]
        ranked_df = ws["ranked_df"]
        evo_df = ws["evo_df"]
        struct_df = ws["struct_df"]
        dms_id = meta.get("dms_id", "assay")
        score_col = ws.get("primary_score_col", "predicted_score")
        eval_json = {k: v for k, v in ev.items() if k != "paired_df"}

        with st.grid(3, min_column_width=230, gap="medium"):
            with st.card("Ranked Mutations (CSV)", icon=":material/table_chart:"):
                st.caption(f"All {len(ranked_df):,} mutations with predicted scores, lab scores, and ranks.")
                st.space("stretch")
                st.download_button(
                    "Download Rankings CSV",
                    data=dataframe_to_csv_bytes(ranked_df),
                    file_name=f"{dms_id}_mutagenix_rankings.csv",
                    mime="text/csv",
                    type="primary",
                    width="stretch",
                    icon=":material/download:",
                )

            with st.card("Position Profile (CSV)", icon=":material/genetics:"):
                if not evo_df.empty and not struct_df.empty:
                    site_merged = evo_df.merge(
                        struct_df[["position", "sasa_A2", "rsa", "burial_weight", "plddt"]],
                        on="position",
                        how="left",
                    )
                elif not evo_df.empty:
                    site_merged = evo_df
                elif not struct_df.empty:
                    site_merged = struct_df
                else:
                    site_merged = pd.DataFrame()

                st.caption(f"{len(site_merged)} residue positions with conservation and burial values.")
                st.space("stretch")
                st.download_button(
                    "Download Site CSV",
                    data=dataframe_to_csv_bytes(site_merged),
                    file_name=f"{dms_id}_site_profile.csv",
                    mime="text/csv",
                    width="stretch",
                    icon=":material/download:",
                    disabled=site_merged.empty,
                )

            with st.card("Run Metadata (JSON)", icon=":material/data_object:"):
                payload = {"metadata": meta, "summary_stats": stats, "evaluation_metrics": eval_json}
                st.caption("Complete settings, sequence counts, structure coverage, and accuracy metrics.")
                st.space("stretch")
                st.download_button(
                    "Download Metadata JSON",
                    data=dict_to_json_bytes(payload),
                    file_name=f"{dms_id}_mutagenix_report.json",
                    mime="application/json",
                    width="stretch",
                    icon=":material/download:",
                )

        st.space("small")

        plot_source = (
            ev["paired_df"].copy()
            if not ev["paired_df"].empty
            else ranked_df.dropna(subset=[score_col]).copy()
        )
        if not plot_source.empty and score_col != "predicted_score":
            plot_source["predicted_score"] = plot_source[score_col]

        c1, c2 = st.columns(2, gap="medium")
        with c1.card("Summary Figure (PNG)", icon=":material/image:"):
            if not plot_source.empty and "dms_score" in plot_source.columns:
                png_bytes = render_matplotlib_summary_png(
                    paired_df=plot_source,
                    spearman_rho=ev.get("spearman_rho"),
                    dms_id=dms_id,
                )
                st.image(png_bytes, alt=f"Summary figure for {dms_id}")
                st.download_button(
                    "Download PNG Figure",
                    data=png_bytes,
                    file_name=f"{dms_id}_mutagenix_figure.png",
                    mime="image/png",
                    width="stretch",
                    icon=":material/download:",
                )
            else:
                st.info("PNG figure requires scored mutations with experimental values.")

        with c2.card("PDF Research Summary", icon=":material/picture_as_pdf:"):
            valid_only = ranked_df[pd.to_numeric(ranked_df[score_col], errors="coerce").notna()].copy()
            if not valid_only.empty and score_col != "predicted_score":
                valid_only["predicted_score"] = valid_only[score_col]
            top10 = valid_only.sort_values("predicted_score", ascending=False).head(10) if not valid_only.empty else valid_only
            bot10 = valid_only.sort_values("predicted_score", ascending=True).head(10) if not valid_only.empty else valid_only
            pdf_bytes = generate_pdf_summary(
                assay_metadata=meta,
                summary_stats=stats,
                eval_metrics=eval_json,
                top_mutations=top10,
                bottom_mutations=bot10,
            )
            st.markdown(
                """
Includes:
- Dataset and model summary
- Accuracy metrics (Spearman, Pearson, MAE/RMSE)
- Top 10 highest and lowest scoring mutations
- Research disclaimer
                """
            )
            st.space("stretch")
            st.download_button(
                "Download PDF Report",
                data=pdf_bytes,
                file_name=f"{dms_id}_mutagenix_summary.pdf",
                mime="application/pdf",
                type="primary",
                width="stretch",
                icon=":material/picture_as_pdf:",
            )

with tab_docs:
    st.subheader("How Mutagenix AI Works (3 Steps)")
    st.markdown(
        """
1. **Load a Viral Protein:** Select one of the 3 bundled ProteinGym v1.3 datasets (or upload your own CSV, sequence alignment, and 3D `.pdb` structure).
2. **Score Every Mutation:** Combine **evolutionary history** (how common each amino acid is across related viruses) with **3D core burial** (mutations deep inside the protein core carry higher weight).
3. **Rank, Inspect & Export:** Explore the 3D structure, compare mutations side by side, validate against lab data, and export CSV/PNG/PDF reports.
        """
    )

    st.subheader("Scoring Formula")
    st.latex(r"S(m) = \sum_{i \in m} (1 - \mathrm{RSA}_i) \left[\ln f_i(a_i^{\mathrm{mut}}) - \ln f_i(a_i^{\mathrm{wt}})\right]")
    st.markdown(
        """
- **$S(m)$**: Predicted fitness score (higher / near `0` = more tolerated; negative = more disruptive).
- **$1 - \\mathrm{RSA}_i$**: **Core Burial (0–1)** — `1` means buried inside the protein core, `0` means on the surface.
- **$f_i(a_{\\text{mut}})$ vs. $f_i(a_{\\text{wt}})$**: How often the mutant vs. original amino acid appears at position $i$ in related viral sequences.
        """
    )

    st.subheader("Credits & Citations")
    st.markdown(
        f"""
- **Application & UI:** {PROJECT_NAME} v{PROJECT_VERSION} — Built and owned by **{PROJECT_OWNER}** ({PROJECT_DEVELOPER}).
- **Scoring Method:** {CORE_METHOD} — *{METHOD_PAPER_TITLE}* ({METHOD_ORIGINAL_AUTHOR}, {METHOD_ORIGINAL_ORG}, DOI: `{METHOD_DOI}`).
- **Benchmark Data:** {BENCHMARK_SOURCE} ({BENCHMARK_LICENSE} License).
        """
    )
    st.info(SCIENTIFIC_DISCLAIMER, title="Research Use Only")
