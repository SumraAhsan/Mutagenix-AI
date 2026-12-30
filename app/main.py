"""Mutagenix AI v1.2.0 — Clean Monochrome Streamlit Entrypoint.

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
            help="Overview, 3D helix, top mutations, and live accuracy summary.",
        ),
        st.Page(
            "app_pages/dataset_explorer.py",
            title="Datasets & Sequence",
            icon=":material/database:",
            help="Browse viral datasets, inspect the reference sequence, and explore residue conservation.",
        ),
    ],
    "Analysis": [
        st.Page(
            "app_pages/mutation_analysis.py",
            title="Mutation Analysis",
            icon=":material/science:",
            help="Score single or multi-site mutations, inspect the 3D structure, and scan all 20 amino acids.",
        ),
        st.Page(
            "app_pages/mutation_rankings.py",
            title="Rankings & Compare",
            icon=":material/leaderboard:",
            help="Filter, rank, export, and compare mutations side by side.",
        ),
    ],
    "Results & Export": [
        st.Page(
            "app_pages/model_evaluation.py",
            title="Evaluation & Analytics",
            icon=":material/monitoring:",
            help="Compare predictions against lab data and inspect score distributions.",
        ),
        st.Page(
            "app_pages/reports.py",
            title="Reports & Docs",
            icon=":material/download:",
            help="Download CSV, JSON, PNG, and PDF reports, plus methodology and citations.",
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
