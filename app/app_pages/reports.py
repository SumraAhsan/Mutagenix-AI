"""Reports and Exports page — CSV, JSON, high-DPI PNG, and PDF research summary."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app.shared import require_workspace
from src.utils.helpers import (
    dataframe_to_csv_bytes,
    dict_to_json_bytes,
    generate_pdf_summary,
)
from src.visualization.charts import render_matplotlib_summary_png

ws = require_workspace("Reports & Exports")
meta = ws["metadata"]
stats = ws["summary_stats"]
ev = ws["eval_metrics"]
ranked_df = ws["ranked_df"]
evo_df = ws["evo_df"]
struct_df = ws["struct_df"]
dms_id = meta.get("dms_id", "assay")
score_col = ws.get("primary_score_col", "predicted_score")

st.caption("Download reproducible outputs derived directly from live computations — ready for academic reports, presentations, and archiving.")

eval_json = {k: v for k, v in ev.items() if k != "paired_df"}

with st.grid(3, min_column_width=240, gap="medium"):
    with st.card("Ranked mutations (CSV)", icon=":material/table_chart:"):
        st.caption(f"{len(ranked_df):,} records including predicted scores, experimental DMS, RSA, burial weight, and rank.")
        st.space("stretch")
        st.download_button(
            "Download rankings CSV",
            data=dataframe_to_csv_bytes(ranked_df),
            file_name=f"{dms_id}_mutagenix_rankings.csv",
            mime="text/csv",
            type="primary",
            width="stretch",
            icon=":material/download:",
        )

    with st.card("Per-site profile (CSV)", icon=":material/genetics:"):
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
            site_merged = pd.DataFrame({"position": [], "note": []})

        st.caption(f"{len(site_merged)} residue positions with available MSA / structural features.")
        st.space("stretch")
        st.download_button(
            "Download site profile CSV",
            data=dataframe_to_csv_bytes(site_merged),
            file_name=f"{dms_id}_site_profile.csv",
            mime="text/csv",
            width="stretch",
            icon=":material/download:",
            disabled=site_merged.empty,
        )

    with st.card("Provenance & metrics (JSON)", icon=":material/data_object:"):
        payload = {"metadata": meta, "summary_stats": stats, "evaluation_metrics": eval_json}
        st.caption("Full reproducibility record: model version, formula, constants, MSA depth, Neff, PDB coverage, and correlations.")
        st.space("stretch")
        st.download_button(
            "Download metadata JSON",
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
with c1.card("Publication figure (PNG)", icon=":material/image:", caption="High-resolution Matplotlib two-panel summary"):
    if not plot_source.empty and "dms_score" in plot_source.columns:
        png_bytes = render_matplotlib_summary_png(
            paired_df=plot_source,
            spearman_rho=ev.get("spearman_rho"),
            dms_id=dms_id,
        )
        st.image(png_bytes, alt=f"Two-panel Matplotlib summary figure for {dms_id}")
        st.download_button(
            "Download summary figure (PNG)",
            data=png_bytes,
            file_name=f"{dms_id}_mutagenix_figure.png",
            mime="image/png",
            width="stretch",
            icon=":material/download:",
        )
    else:
        st.info("PNG two-panel figure requires scored mutations.", title="No scored mutations")

with c2.card("PDF research summary", icon=":material/picture_as_pdf:", caption="Formatted academic report snapshot"):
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
- Dataset & AminoGrapes Model 01 metadata
- Summary fitness statistics
- Spearman, Pearson, MAE/RMSE (z-standardized) evaluation
- Top 10 highest-scoring & lowest-scoring mutations
- Scientific & academic disclaimer
        """
    )
    st.space("stretch")
    st.download_button(
        "Download PDF research summary",
        data=pdf_bytes,
        file_name=f"{dms_id}_mutagenix_summary.pdf",
        mime="application/pdf",
        type="primary",
        width="stretch",
        icon=":material/picture_as_pdf:",
    )

with st.expander("Preview live metadata JSON", expanded=False):
    st.json({"metadata": meta, "summary_stats": stats, "evaluation_metrics": eval_json})
