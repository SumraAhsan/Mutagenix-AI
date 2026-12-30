"""Configuration, identity metadata, brand palette, and biochemical constants for Mutagenix AI."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
SAMPLE_DATA_DIR: Path = DATA_DIR / "sample"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
DOCS_DIR: Path = PROJECT_ROOT / "docs"
ASSETS_DIR: Path = PROJECT_ROOT / "assets"
WORKSPACE_DB_PATH: Path = RESULTS_DIR / "workspace.db"
CUSTOM_UPLOADS_DIR: Path = PROCESSED_DATA_DIR / "custom_uploads"

PROJECT_NAME = "Mutagenix AI"
PROJECT_SUBTITLE = "Intelligent Viral Protein Mutation Fitness Analysis & Ranking System"
PROJECT_TAGLINE = "Decoding Mutations. Understanding Protein Fitness."
PROJECT_OWNER = "Sumra Ahsan"
PROJECT_DEVELOPER = "Sumra Ahsan"
PROJECT_VERSION = "1.2.0"
PROJECT_REPO = "Mutagenix-AI"
CORE_METHOD = "AminoGrapes Model 01"
METHOD_PAPER_TITLE = (
    "Structure Weighted Evolutionary Scoring for Viral Protein Fitness Prediction"
)
METHOD_DOI = "10.21203/rs.3.rs-11236060/v1"
METHOD_ORIGINAL_AUTHOR = "Muhammad Saad"
METHOD_ORIGINAL_ORG = "Afrium BioIntelligence Lab"
BENCHMARK_SOURCE = "ProteinGym v1.3"
BENCHMARK_LICENSE = "MIT"

COLORS: Dict[str, str] = {
    "deep_navy": "#060E1F",
    "midnight_blue": "#0E1D38",
    "electric_blue": "#2563EB",
    "cyan": "#06B6D4",
    "violet": "#8B5CF6",
    "flamingo_pink": "#F48FB1",
    "white": "#FFFFFF",
    "light_bg": "#F4F7FB",
    "slate_muted": "#94A3B8",
    "slate_border": "#1E3A5F",
    "emerald": "#10B981",
    "amber": "#F59E0B",
    "rose": "#F43F5E",
}

STANDARD_AA: str = "ACDEFGHIKLMNPQRSTVWY"
AA_LIST: List[str] = list(STANDARD_AA)
AA_TO_IDX: Dict[str, int] = {aa: idx for idx, aa in enumerate(STANDARD_AA)}

DEFAULT_THETA: float = 0.2
DEFAULT_EPSILON: float = 0.01
DEFAULT_PROBE_RADIUS: float = 1.4
DEFAULT_SASA_POINTS: int = 100

MAX_ASA_TIEN_2013: Dict[str, float] = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "E": 223.0, "Q": 225.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}

AA_THREE_LETTER: Dict[str, str] = {
    "A": "Ala", "C": "Cys", "D": "Asp", "E": "Glu", "F": "Phe",
    "G": "Gly", "H": "His", "I": "Ile", "K": "Lys", "L": "Leu",
    "M": "Met", "N": "Asn", "P": "Pro", "Q": "Gln", "R": "Arg",
    "S": "Ser", "T": "Thr", "V": "Val", "W": "Trp", "Y": "Tyr",
}

AA_FULL_NAME: Dict[str, str] = {
    "A": "Alanine", "C": "Cysteine", "D": "Aspartate", "E": "Glutamate",
    "F": "Phenylalanine", "G": "Glycine", "H": "Histidine", "I": "Isoleucine",
    "K": "Lysine", "L": "Leucine", "M": "Methionine", "N": "Asparagine",
    "P": "Proline", "Q": "Glutamine", "R": "Arginine", "S": "Serine",
    "T": "Threonine", "V": "Valine", "W": "Tryptophan", "Y": "Tyrosine",
}

AA_CLASS: Dict[str, str] = {
    "A": "Hydrophobic", "V": "Hydrophobic", "I": "Hydrophobic",
    "L": "Hydrophobic", "M": "Hydrophobic",
    "F": "Aromatic", "W": "Aromatic", "Y": "Aromatic",
    "S": "Polar", "T": "Polar", "N": "Polar", "Q": "Polar",
    "K": "Positive", "R": "Positive", "H": "Positive",
    "D": "Negative", "E": "Negative",
    "C": "Special", "G": "Special", "P": "Special",
}

KYTE_DOOLITTLE: Dict[str, float] = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5,
    "M": 1.9, "A": 1.8, "G": -0.4, "T": -0.7, "S": -0.8,
    "W": -0.9, "Y": -1.3, "P": -1.6, "H": -3.2, "E": -3.5,
    "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}

RESIDUE_MASS_DA: Dict[str, float] = {
    "A": 89.09, "R": 174.20, "N": 132.12, "D": 133.10, "C": 121.16,
    "E": 147.13, "Q": 146.15, "G": 75.07, "H": 155.16, "I": 131.17,
    "L": 131.17, "K": 146.19, "M": 149.21, "F": 165.19, "P": 115.13,
    "S": 105.09, "T": 119.12, "W": 204.23, "Y": 181.19, "V": 117.15,
}

PUBLISHED_BENCHMARKS: List[Dict[str, object]] = [
    {
        "Method": "Public ensemble Step 10",
        "Mean_Spearman": 0.5732,
        "Scope": "ProteinGym v1.3 (31 viral assays)",
        "Source": "Published reference summary",
        "Type": "Multi-model ensemble",
    },
    {
        "Method": "AminoGrapes Model 01",
        "Mean_Spearman": 0.4304,
        "Scope": "ProteinGym v1.3 (31 viral assays)",
        "Source": "DOI: 10.21203/rs.3.rs-11236060/v1",
        "Type": "Structure-weighted MSA (zero-shot)",
    },
    {
        "Method": "Alignment only",
        "Mean_Spearman": 0.3926,
        "Scope": "ProteinGym v1.3 (31 viral assays)",
        "Source": "DOI: 10.21203/rs.3.rs-11236060/v1",
        "Type": "Unweighted MSA baseline",
    },
    {
        "Method": "AminoGrapes + ESM2 blend",
        "Mean_Spearman": 0.3764,
        "Scope": "ProteinGym v1.3 (31 viral assays)",
        "Source": "DOI: 10.21203/rs.3.rs-11236060/v1",
        "Type": "Blended zero-shot",
    },
    {
        "Method": "Meta ESM2-650M",
        "Mean_Spearman": 0.2687,
        "Scope": "ProteinGym v1.3 (31 viral assays)",
        "Source": "ProteinGym v1.3 baseline",
        "Type": "Protein language model",
    },
]

SCIENTIFIC_DISCLAIMER = (
    "Mutagenix AI is an academic bioinformatics research application. "
    "Predicted fitness scores represent computational estimates of relative "
    "evolutionary and structural tolerance for a protein sequence. A high or "
    "low predicted score does NOT indicate viral pathogenicity, infectivity, "
    "transmissibility, disease severity, or clinical risk."
)
