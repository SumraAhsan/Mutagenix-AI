"""Mutagenix AI v1.2.0 — Responsive Streamlit Multipage Entrypoint.

Owner & Developer: Sumra Ahsan
Methodology: AminoGrapes Model 01 (DOI: 10.21203/rs.3.rs-11236060/v1)
Launch: streamlit run app/main.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.shared import inject_responsive_css, render_footer, render_sidebar_controls
from src.utils.config import PROJECT_NAME, PROJECT_SUBTITLE

st.set_page_config(
    page_title=f"{PROJECT_NAME} — {PROJECT_SUBTITLE}",
    page_icon=":material/biotech:",
    layout="wide",
    initial_sidebar_state="auto",
)

inject_responsive_css()

pages = {
    "Overview": [
        st.Page(
            "app_pages/home.py",
            title="Home",
            icon=":material/home:",
            help="Overview of Mutagenix AI, active viral assay summary, and AminoGrapes workflow.",
        ),
        st.Page(
            "app_pages/dataset_explorer.py",
            title="Dataset Explorer",
            icon=":material/database:",
            help="Inspect authentic ProteinGym v1.3 viral DMS dataset metadata, quality audit, and records.",
        ),
    ],
    "Analysis": [
        st.Page(
            "app_pages/sequence_analysis.py",
            title="Sequence Analysis",
            icon=":material/genetics:",
            help="Inspect wild-type sequence composition, residue lookup, and conservation/burial tracks.",
        ),
        st.Page(
            "app_pages/mutation_analysis.py",
            title="Mutation Analysis",
            icon=":material/science:",
            help="Validate and score single or multi-site mutations with AminoGrapes, 3D backbone view, and site scan.",
        ),
        st.Page(
            "app_pages/mutation_rankings.py",
            title="Mutation Rankings",
            icon=":material/leaderboard:",
            help="Sort, filter, search, and export mutations ranked by predicted AminoGrapes fitness score.",
        ),
        st.Page(
            "app_pages/mutation_comparison.py",
            title="Mutation Comparison",
            icon=":material/compare_arrows:",
            help="Compare multiple selected mutations side by side across scores, ranks, and experimental values.",
        ),
    ],
    "Evaluation & Output": [
        st.Page(
            "app_pages/analytics.py",
            title="Analytics",
            icon=":material/analytics:",
            help="Summary statistics, score distributions, ranking charts, and conservation/burial landscape.",
        ),
        st.Page(
            "app_pages/model_evaluation.py",
            title="Model Evaluation",
            icon=":material/monitoring:",
            help="Evaluate predictions against experimental DMS data with Spearman, Pearson, MAE, RMSE, and ablations.",
        ),
        st.Page(
            "app_pages/reports.py",
            title="Reports & Exports",
            icon=":material/download:",
            help="Export CSV tables, JSON metadata, high-resolution PNG figures, and PDF research summaries.",
        ),
        st.Page(
            "app_pages/documentation.py",
            title="Documentation",
            icon=":material/menu_book:",
            help="AminoGrapes mathematics, system architecture, citations, limitations, and ownership notice.",
        ),
    ],
}

workspace = render_sidebar_controls()
st.session_state["_workspace"] = workspace

nav = st.navigation(pages, position="sidebar")

if nav.url_path != "":
    st.title(nav.title, icon=nav.icon, anchor=False)

nav.run()
render_footer()
