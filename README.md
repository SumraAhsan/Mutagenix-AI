# Mutagenix AI (v1.2.0)

**Intelligent Viral Protein Mutation Fitness Analysis & Ranking System**  
*Decoding Mutations. Understanding Protein Fitness.*

- **Project Owner & Developer:** Sumra Ahsan
- **Core Methodology:** AminoGrapes Model 01 (`DOI: 10.21203/rs.3.rs-11236060/v1`)
- **Benchmark Source:** ProteinGym v1.3 (`MIT License`)

## What's New in v1.2.0
- **GitHub-ready sample data (< 25 MB per file):** All 3 authentic ProteinGym v1.3 viral assays (`HIV-1 Tat`, `HIV-1 Rev`, `SARS-CoV-2 Mpro`) are included locally with `R1AB_SARS2_02-19-2022_b07.a2m.gz` gzip-compressed (`~1.3 MB`) so every file stays well below GitHub's 25 MB limit.
- **Responsive Bento UI:** Glowing dark-navy glassmorphic hero banner, custom DNA/protein SVG artwork, top-5 ranking tier badges, live distribution & scatter previews, and tablet/mobile breakpoints.
- **Start Empty + Sample/Upload Switcher + SQLite Persistence:** Opens cleanly with 1-click sample loading or custom dataset upload (CSV, WT FASTA, `.a2m`/`.a2m.gz`, `.npy` weights, `.pdb`/`.cif`), and remembers your workspace in `results/workspace.db`.

## Quick Start
```powershell
cd Mutagenix-AI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest tests -v
streamlit run app/main.py
```

## Scientific Disclaimer
Mutagenix AI is an academic bioinformatics research application. Predicted fitness scores estimate relative evolutionary and structural tolerance only and do **not** indicate viral pathogenicity, infectivity, transmissibility, or clinical risk.
