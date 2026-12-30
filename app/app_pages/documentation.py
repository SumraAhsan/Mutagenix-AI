"""Documentation, methodology, citations, limitations, and ownership notice."""
from __future__ import annotations

import streamlit as st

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
    PROJECT_REPO,
    PROJECT_VERSION,
    SCIENTIFIC_DISCLAIMER,
)

st.caption("Scientific foundation, mathematical formulation, system architecture, ownership attribution, and research limitations.")

tab_method, tab_arch, tab_cite, tab_owner = st.tabs([
    ":material/functions: Methodology",
    ":material/architecture: Architecture",
    ":material/menu_book: Citations & Limits",
    ":material/verified_user: Ownership & License",
])

with tab_method:
    st.subheader(f"{CORE_METHOD} — Mathematical Foundation")
    st.markdown(
        """
Mutagenix AI implements the published closed-form, training-free **AminoGrapes Model 01** zero-shot scoring framework.
Zero parameters are fitted or tuned on experimental viral DMS fitness measurements.
        """
    )
    st.markdown("**1. Sequence weighting** (reduces phylogenetic/sampling redundancy, default $\\theta = 0.20$):")
    st.latex(r"w_k = \frac{1}{\left|\{l : \mathrm{id}(x_k, x_l) \ge 1 - \theta\}\right|}")
    st.markdown("**2. Pseudocount-smoothed site frequencies** (default $\\varepsilon = 0.01$):")
    st.latex(r"f_i(a) = (1 - \varepsilon)\frac{\sum_k w_k \mathbf{1}[x_{k,i}=a]}{\sum_b \sum_k w_k \mathbf{1}[x_{k,i}=b]} + \frac{\varepsilon}{20}")
    st.markdown("**3. Relative Solvent Accessibility (RSA) & burial weight** (Shrake-Rupley SASA with $1.4\\,\\text{\\AA}$ probe normalized by Tien et al. 2013 Gly-X-Gly MaxASA):")
    st.latex(r"\mathrm{RSA}_i = \min\!\left(1,\; \frac{\mathrm{SASA}_i}{\mathrm{MaxASA}(a_i)}\right), \qquad B_i = 1 - \mathrm{RSA}_i")
    st.markdown("**4. Additive mutation fitness score:**")
    st.latex(r"S(m) = \sum_{i \in m} B_i \left[\ln f_i(a_i^{\mathrm{mut}}) - \ln f_i(a_i^{\mathrm{wt}})\right]")

with tab_arch:
    st.subheader("System Architecture & Technology Stack")
    st.markdown(
        """
```text
┌─────────────────────────────────────────────────────────────┐
│  Frontend (Streamlit · Glassmorphic Responsive CSS · Plotly)│
│  Home · Dataset Explorer · Sequence · Mutation · Rankings   │
│  Comparison · Analytics · Evaluation · Reports · Docs       │
└──────────────────────────────┬──────────────────────────────┘
                               ▼
┌─────────────────────────────────────────────────────────────┐
│  Application & Persistence Layer (src/data · src/analysis)  │
│  SQLite Workspace · Custom Upload · Ranking · Evaluation    │
└──────────────────────────────┬──────────────────────────────┘
                               ▼
┌─────────────────────────────────────────────────────────────┐
│  AminoGrapes Model 01 Engine (src/aminograpes)              │
│  evolutionary.py (.a2m/.a2m.gz) · structural.py · scoring   │
└──────────────────────────────┬──────────────────────────────┘
                               ▼
┌─────────────────────────────────────────────────────────────┐
│  Authentic Research Data (data/sample/)                     │
│  ProteinGym v1.3 DMS CSVs · A2M/A2M.GZ · AlphaFold2 PDBs    │
└─────────────────────────────────────────────────────────────┘
```
        """
    )

with tab_cite:
    st.subheader("References & Citations")
    st.markdown(
        f"""
1. **AminoGrapes Model 01 Methodology:** *{METHOD_PAPER_TITLE}*. Original author: {METHOD_ORIGINAL_AUTHOR} ({METHOD_ORIGINAL_ORG}). DOI: `{METHOD_DOI}`.
2. **ProteinGym v1.3 Benchmark:** Notin, P., et al. (2023). *ProteinGym: Large-Scale Benchmarks for Protein Fitness Prediction and Design*. NeurIPS 2023. License: {BENCHMARK_LICENSE}.
3. **MaxASA Reference Scale:** Tien, M. Z., et al. (2013). *Maximum Allowed Solvent Accessibilities of Residues in Proteins*. PLOS ONE, 8(11), e80635.
        """
    )
    st.subheader("Research Limitations")
    st.markdown(
        """
- **Viral validation scope:** AminoGrapes Model 01 is validated on viral protein DMS assays; performance is not established for all non-viral proteins.
- **Independent closed-form reproduction:** Line-by-line parity against the original source notebook should be verified once supplied.
- **Additive site assumption & static monomer PDB:** Does not model pairwise epistasis or multimeric conformational dynamics.
- **Not a clinical tool:** Predictions must never be interpreted as viral pathogenicity, transmission, or clinical risk.
        """
    )
    st.warning(SCIENTIFIC_DISCLAIMER, title="Important disclaimer")

with tab_owner:
    st.subheader("Project Identity & Attribution")
    st.markdown(
        f"""
- **Project Name:** {PROJECT_NAME} (v{PROJECT_VERSION})
- **Project Owner & Developer:** {PROJECT_OWNER} ({PROJECT_DEVELOPER})
- **Repository:** `{PROJECT_REPO}`
- **Core Methodology:** {CORE_METHOD} (`DOI: {METHOD_DOI}`)
- **Benchmark Data Source:** {BENCHMARK_SOURCE} ({BENCHMARK_LICENSE} License)

Mutagenix AI is developed independently under the name of **{PROJECT_OWNER}**. Rights to AminoGrapes have been transferred to {PROJECT_OWNER}; exact legal scope should be recorded in `docs/ownership.md` against the executed written transfer agreement.
        """
    )
