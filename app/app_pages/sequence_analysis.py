"""Sequence Analysis page — wild-type composition, lookup, and conservation/burial tracks."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from app.shared import require_workspace
from src.aminograpes.validation import validate_sequence
from src.data.preprocessing import compute_amino_acid_composition
from src.utils.config import AA_CLASS, AA_FULL_NAME, KYTE_DOOLITTLE, RESIDUE_MASS_DA
from src.visualization.charts import aa_composition_chart, conservation_burial_track

ws = require_workspace("Sequence Analysis")
bundle = ws["bundle"]
evo = ws["evo"]
evo_df = ws["evo_df"]
model = ws["model"]
struct_df = ws["struct_df"]

st.caption("Inspect wild-type sequence statistics, amino-acid composition, evolutionary conservation, and AlphaFold2 burial weights.")

mode = st.segmented_control(
    "Sequence source",
    ["Active dataset", "Validate custom sequence"],
    default="Active dataset",
    required=True,
    key="seq_mode",
)

if mode == "Validate custom sequence":
    custom_raw = st.text_area(
        "Paste FASTA or raw protein sequence",
        height=120,
        placeholder=">example_protein\nMKTLLVFAGP...",
        key="seq_custom_input",
    )
    if custom_raw.strip():
        vres = validate_sequence(custom_raw)
        if vres.is_valid:
            st.success(f"Valid standard protein sequence ({vres.length} residues).", title="Sequence valid")
            comp_df = compute_amino_acid_composition(vres.cleaned_sequence)
            st.plotly_chart(aa_composition_chart(comp_df), width="stretch", alt="Amino-acid composition of custom sequence")
            st.dataframe(comp_df, hide_index=True, width="stretch", alt="Amino-acid counts and percentages")
        else:
            for err in vres.errors:
                st.error(err, title="Invalid sequence")
        for w in vres.warnings:
            st.warning(w)
    st.stop()

seq = bundle.wt_sequence
comp_df = compute_amino_acid_composition(seq)

with st.grid(4, min_column_width=180, gap="medium"):
    st.metric("Sequence length", f"{len(seq)} aa", border=True, height="stretch")
    st.metric(
        "Mean conservation",
        f"{evo.conservation.mean():.3f}" if evo is not None else "No MSA",
        "0–1 scale" if evo is not None else "Upload MSA",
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
    st.metric("Mean burial (1-RSA)", b_disp, border=True, height="stretch")
    st.metric("Unique AA types", f"{(comp_df['Count'] > 0).sum()}/20", border=True, height="stretch")

st.space("small")

with st.card("Interactive residue lookup", icon=":material/pin_drop:"):
    pos = st.slider("Select 1-based residue position", min_value=1, max_value=len(seq), value=min(15, len(seq)), key="seq_pos_lookup")
    idx = pos - 1
    wt_aa = seq[idx]

    if evo is not None and not evo_df.empty:
        row = evo_df.iloc[idx]
        freq_disp = f"{row['wt_frequency']:.4f}"
        cons_disp = f"Consensus: {row['consensus_aa']}"
        extra_evo = f" · Shannon entropy: **{row['shannon_entropy_bits']:.3f} bits** · Effective site weight: **{row['site_neff']:.2f}**"
    else:
        freq_disp = "No MSA"
        cons_disp = "Upload MSA"
        extra_evo = ""

    if model is not None:
        b_val = model.burial_weights[idx]
        r_val = model.rsa_values[idx]
        b_str = f"{b_val:.3f}" if pd.notna(b_val) else "Missing"
        r_str = f"RSA {r_val:.3f}" if pd.notna(r_val) else "No PDB"
    elif not struct_df.empty and pos in struct_df["position"].values:
        srow = struct_df[struct_df["position"] == pos].iloc[0]
        b_str = f"{srow['burial_weight']:.3f}"
        r_str = f"RSA {srow['rsa']:.3f}"
    else:
        b_str = "No PDB"
        r_str = "Upload PDB"

    with st.grid(4, min_column_width=160, gap="small"):
        st.metric("WT residue", f"{wt_aa}{pos}", AA_FULL_NAME.get(wt_aa, ""), border=True, height="stretch")
        st.metric("Class / Hydropathy", AA_CLASS.get(wt_aa, ""), f"KD {KYTE_DOOLITTLE.get(wt_aa, 0):+.1f}", border=True, height="stretch")
        st.metric("MSA frequency", freq_disp, cons_disp, border=True, height="stretch")
        st.metric("Burial weight (1-RSA)", b_str, r_str, border=True, height="stretch")
    st.caption(f"Residue mass: **{RESIDUE_MASS_DA.get(wt_aa, 0):.2f} Da**{extra_evo}")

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
        alt="Sequence conservation and structural burial weight across residue positions",
    )

c1, c2 = st.columns([3, 2], gap="medium")
with c1.card("Amino-acid composition", icon=":material/bar_chart:"):
    st.plotly_chart(aa_composition_chart(comp_df), width="stretch", alt="Bar chart of amino-acid counts")
with c2.card("Composition table", icon=":material/table_chart:"):
    st.dataframe(comp_df, hide_index=True, height=330, width="stretch", alt="Amino-acid composition table")

st.caption("Descriptive sequence statistics only — no unsupported biological or functional claims are inferred from residue counts alone.")
