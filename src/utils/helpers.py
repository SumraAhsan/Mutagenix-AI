"""Formatting, biochemical annotation, and export helper functions for Mutagenix AI."""
from __future__ import annotations

import io
import json
import math
from typing import Any, Dict, List

import pandas as pd

from src.utils.config import (
    AA_CLASS,
    AA_FULL_NAME,
    AA_THREE_LETTER,
    KYTE_DOOLITTLE,
    METHOD_DOI,
    PROJECT_NAME,
    PROJECT_OWNER,
    PROJECT_SUBTITLE,
    PROJECT_VERSION,
    RESIDUE_MASS_DA,
    SCIENTIFIC_DISCLAIMER,
)


def fmt_score(val: float | None, digits: int = 4) -> str:
    if val is None:
        return "N/A"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return "N/A"
    if not math.isfinite(f):
        return "N/A"
    return f"{f:+.{digits}f}" if digits >= 3 else f"{f:.{digits}f}"


def fmt_metric(val: float | None, digits: int = 4) -> str:
    if val is None:
        return "N/A"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return "N/A"
    if not math.isfinite(f):
        return "N/A"
    return f"{f:.{digits}f}"


def describe_substitution_properties(wt: str, mut: str, position: int) -> List[Dict[str, str]]:
    wt_u = wt.upper()
    mut_u = mut.upper()
    wt_class = AA_CLASS.get(wt_u, "Unknown")
    mut_class = AA_CLASS.get(mut_u, "Unknown")
    wt_kd = KYTE_DOOLITTLE.get(wt_u)
    mut_kd = KYTE_DOOLITTLE.get(mut_u)
    wt_mass = RESIDUE_MASS_DA.get(wt_u)
    mut_mass = RESIDUE_MASS_DA.get(mut_u)

    rows: List[Dict[str, str]] = [
        {
            "Parameter": "Residue Identity",
            "Wild Type": f"{AA_THREE_LETTER.get(wt_u, wt_u)} ({wt_u}) — {AA_FULL_NAME.get(wt_u, 'Unknown')}",
            "Variant": f"{AA_THREE_LETTER.get(mut_u, mut_u)} ({mut_u}) — {AA_FULL_NAME.get(mut_u, 'Unknown')}",
            "Delta": f"Position {position}",
            "Tag": "SYNONYMOUS" if wt_u == mut_u else "SUBSTITUTION",
        },
        {
            "Parameter": "Amino-Acid Class",
            "Wild Type": f"{wt_u} ({wt_class})",
            "Variant": f"{mut_u} ({mut_class})",
            "Delta": "Unchanged" if wt_class == mut_class else f"{wt_class} -> {mut_class}",
            "Tag": "CONSERVED" if wt_class == mut_class else "CLASS CHANGE",
        },
    ]

    if wt_kd is not None and mut_kd is not None:
        dkd = mut_kd - wt_kd
        tag = "MILD SHIFT" if abs(dkd) < 1.0 else ("MODERATE SHIFT" if abs(dkd) < 3.0 else "LARGE SHIFT")
        rows.append(
            {
                "Parameter": "Hydropathy (Kyte-Doolittle)",
                "Wild Type": f"{wt_kd:+.1f}",
                "Variant": f"{mut_kd:+.1f}",
                "Delta": f"{dkd:+.1f}",
                "Tag": tag,
            }
        )

    if wt_mass is not None and mut_mass is not None:
        dm = mut_mass - wt_mass
        tag = "MINIMAL" if abs(dm) < 10.0 else ("MODERATE" if abs(dm) < 40.0 else "STERIC SHIFT")
        rows.append(
            {
                "Parameter": "Residue Mass (Da)",
                "Wild Type": f"{wt_mass:.2f} Da",
                "Variant": f"{mut_mass:.2f} Da",
                "Delta": f"{dm:+.2f} Da",
                "Tag": tag,
            }
        )

    return rows


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def dict_to_json_bytes(payload: Dict[str, Any]) -> bytes:
    return json.dumps(payload, indent=2, default=str).encode("utf-8")


def generate_pdf_summary(
    assay_metadata: Dict[str, Any],
    summary_stats: Dict[str, Any],
    eval_metrics: Dict[str, Any],
    top_mutations: pd.DataFrame,
    bottom_mutations: pd.DataFrame,
) -> bytes:
    from fpdf import FPDF

    def _ascii(text: Any) -> str:
        return str(text).encode("latin-1", errors="replace").decode("latin-1")

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_fill_color(6, 14, 31)
    pdf.rect(0, 0, 210, 32, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_xy(12, 7)
    pdf.cell(0, 9, _ascii(f"{PROJECT_NAME}  |  Research Summary Report"), ln=True)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(6, 182, 212)
    pdf.set_x(12)
    pdf.cell(0, 5, _ascii(PROJECT_SUBTITLE), ln=True)
    pdf.set_text_color(200, 214, 230)
    pdf.set_x(12)
    pdf.cell(
        0,
        5,
        _ascii(f"Owner & Developer: {PROJECT_OWNER}   |   Version {PROJECT_VERSION}   |   DOI: {METHOD_DOI}"),
        ln=True,
    )

    pdf.ln(10)
    pdf.set_text_color(8, 20, 38)

    def _section(title: str) -> None:
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(16, 36, 66)
        pdf.cell(0, 7, _ascii(title), ln=True)
        pdf.set_draw_color(6, 182, 212)
        pdf.line(10, pdf.get_y(), 200, pdf.get_y())
        pdf.ln(3)
        pdf.set_text_color(30, 41, 59)
        pdf.set_font("Helvetica", "", 9.5)

    def _kv_table(items: List[tuple[str, Any]]) -> None:
        for k, v in items:
            pdf.set_font("Helvetica", "B", 9.5)
            pdf.cell(62, 6, _ascii(k), border=0)
            pdf.set_font("Helvetica", "", 9.5)
            pdf.multi_cell(128, 6, _ascii(v))
        pdf.ln(2)

    _section("1. Dataset & Assay Metadata")
    _kv_table(
        [
            ("DMS Assay ID:", assay_metadata.get("dms_id", "N/A")),
            ("Protein / Virus:", assay_metadata.get("protein_name", "N/A")),
            ("Source Benchmark:", assay_metadata.get("source", "ProteinGym v1.3 (MIT)")),
            ("WT Sequence Length:", f"{assay_metadata.get('sequence_length', 'N/A')} residues"),
            ("MSA Sequences (M):", assay_metadata.get("msa_num_seqs", "N/A")),
            ("Effective Sequences (Neff):", fmt_metric(assay_metadata.get("msa_neff"), 2)),
            ("PDB Structure Source:", assay_metadata.get("structure_source", "N/A")),
            ("Scoring Formula:", "S(m) = sum_i (1 - RSA_i) [ln f_i(a_mut) - ln f_i(a_wt)]"),
            ("Parameters:", f"theta={assay_metadata.get('theta', 0.2)}, epsilon={assay_metadata.get('epsilon', 0.01)}"),
        ]
    )

    _section("2. Summary Statistics")
    _kv_table(
        [
            ("Total Dataset Records:", summary_stats.get("total_records", "N/A")),
            ("Valid Mutations:", summary_stats.get("valid_mutations", "N/A")),
            ("Scored Mutations:", summary_stats.get("scored_mutations", "N/A")),
            ("Mean / Median Score:", f"{fmt_score(summary_stats.get('mean_score'))} / {fmt_score(summary_stats.get('median_score'))}"),
            ("Min / Max Score:", f"{fmt_score(summary_stats.get('min_score'))} / {fmt_score(summary_stats.get('max_score'))}"),
            ("Std Deviation:", fmt_metric(summary_stats.get("std_score"), 4)),
        ]
    )

    _section("3. Evaluation Against Experimental DMS Measurements")
    _kv_table(
        [
            ("Evaluated Pairs (n):", eval_metrics.get("n_samples", 0)),
            ("Spearman rho (p-value):", f"{fmt_metric(eval_metrics.get('spearman_rho'))} (p={fmt_metric(eval_metrics.get('spearman_p'), 4)})"),
            ("Pearson r (p-value):", f"{fmt_metric(eval_metrics.get('pearson_r'))} (p={fmt_metric(eval_metrics.get('pearson_p'), 4)})"),
            ("Alignment-only Spearman:", fmt_metric(eval_metrics.get("alignment_only_spearman"))),
            ("MAE (z-standardized):", fmt_metric(eval_metrics.get("mae_z"))),
            ("RMSE (z-standardized):", fmt_metric(eval_metrics.get("rmse_z"))),
        ]
    )

    def _mutation_table(title: str, df: pd.DataFrame) -> None:
        _section(title)
        if df.empty:
            pdf.cell(0, 6, "No rows available.", ln=True)
            return
        headers = ["Rank", "Mutation", "AminoGrapes", "Exp. DMS", "Burial (1-RSA)"]
        widths = [18, 42, 42, 42, 42]
        pdf.set_fill_color(14, 29, 56)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Helvetica", "B", 9)
        for h, w in zip(headers, widths):
            pdf.cell(w, 6.5, _ascii(h), border=1, fill=True, align="C")
        pdf.ln()
        pdf.set_text_color(30, 41, 59)
        pdf.set_font("Helvetica", "", 8.5)
        for _, row in df.head(10).iterrows():
            vals = [
                str(int(row["rank"])) if pd.notna(row.get("rank")) else "-",
                str(row.get("mutation", "-")),
                fmt_score(row.get("predicted_score")),
                fmt_metric(row.get("dms_score"), 4) if pd.notna(row.get("dms_score")) else "N/A",
                fmt_metric(row.get("mean_burial"), 3) if pd.notna(row.get("mean_burial")) else "N/A",
            ]
            for v, w in zip(vals, widths):
                pdf.cell(w, 5.8, _ascii(v), border=1, align="C")
            pdf.ln()
        pdf.ln(3)

    _mutation_table("4. Top 10 Highest-Scoring Mutations", top_mutations)
    _mutation_table("5. Bottom 10 Lowest-Scoring Mutations", bottom_mutations)

    _section("6. Scientific Disclaimer")
    pdf.set_font("Helvetica", "I", 8.5)
    pdf.multi_cell(0, 5, _ascii(SCIENTIFIC_DISCLAIMER))

    buffer = io.BytesIO()
    out = pdf.output()
    if isinstance(out, (bytes, bytearray)):
        return bytes(out)
    buffer.write(out.encode("latin-1"))
    return buffer.getvalue()
