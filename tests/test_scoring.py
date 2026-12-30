"""Automated tests for AminoGrapes Model 01 evolutionary, structural, and scoring logic."""
import gzip
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.aminograpes.evolutionary import (
    compute_evolutionary_profile,
    compute_sequence_weights,
    encode_alignment,
    read_a2m_or_fasta,
)
from src.aminograpes.scoring import AminoGrapesModel
from src.aminograpes.structural import StructuralProfile
from src.utils.config import AA_TO_IDX


def _make_dummy_struct(length: int, burial_values: list[float]) -> StructuralProfile:
    burial = np.array(burial_values, dtype=float)
    rsa = 1.0 - burial
    return StructuralProfile(
        positions=np.arange(1, length + 1, dtype=np.int32),
        residues=["A"] * length,
        sasa=rsa * 129.0,
        rsa=rsa,
        burial_weight=burial,
        plddt=np.full(length, 90.0),
        ca_coords=np.zeros((length, 3)),
        structure_source="unit_test.pdb",
        chain_id="A",
        probe_radius=1.4,
        n_points=100,
        wt_sequence_length=length,
        coverage_fraction=1.0,
    )


def test_sequence_weights_downweight_duplicates():
    seqs = ["ACDE", "ACDE", "ACDE", "WYHK"]
    mat, _ = encode_alignment(seqs)
    w = compute_sequence_weights(mat, theta=0.2)
    assert np.isclose(w[0], 1.0 / 3.0)
    assert np.isclose(w[3], 1.0)
    assert np.isclose(w.sum(), 2.0)


def test_pseudocount_frequencies_sum_to_one_and_nonzero():
    seqs = ["ACDE", "ACDE", "ACDF"]
    mat, _ = encode_alignment(seqs)
    profile = compute_evolutionary_profile(mat, wt_sequence="ACDE", theta=0.2, epsilon=0.01)
    assert profile.frequencies.shape == (4, 20)
    assert np.allclose(profile.frequencies.sum(axis=1), 1.0)
    assert np.all(profile.frequencies > 0.0)


def test_closed_form_aminograpes_exact_math():
    seqs = ["AAAA", "AAAA", "AAGA", "AAGA"]
    mat, _ = encode_alignment(seqs)
    profile = compute_evolutionary_profile(mat, wt_sequence="AAAA", theta=0.2, epsilon=0.01)
    model = AminoGrapesModel(profile, _make_dummy_struct(4, [1.0, 0.5, 0.25, 0.0]))

    assert math.isclose(model.score_mutation("A1A").predicted_score, 0.0, abs_tol=1e-12)
    exp = model.score_mutation("A4W")
    assert math.isclose(exp.predicted_score, 0.0, abs_tol=1e-12)
    assert exp.alignment_only_score < 0.0

    res = model.score_mutation("A3G")
    f_wt = profile.frequencies[2, AA_TO_IDX["A"]]
    f_mut = profile.frequencies[2, AA_TO_IDX["G"]]
    assert math.isclose(res.predicted_score, 0.25 * (math.log(f_mut) - math.log(f_wt)), rel_tol=1e-9)

    combo = model.score_mutation("A2W:A3G")
    assert math.isclose(
        combo.predicted_score,
        model.score_mutation("A2W").predicted_score + res.predicted_score,
        rel_tol=1e-9,
    )


def test_missing_burial_weight_returns_none_not_fabricated():
    seqs = ["AAAA", "ACDA"]
    mat, _ = encode_alignment(seqs)
    profile = compute_evolutionary_profile(mat, wt_sequence="AAAA", theta=0.2, epsilon=0.01)
    model = AminoGrapesModel(profile, _make_dummy_struct(2, [0.8, 0.4]), missing_burial_strategy="nan")
    res = model.score_mutation("A4G")
    assert res.is_valid is True and res.predicted_score is None


def test_a2m_preserves_lowercase_and_reads_gzip(tmp_path):
    msa = tmp_path / "mini.a2m"
    msa.write_text(">q/1-6\nmaGSDk\n>h1/1-6\nmaGTDk\n", encoding="utf-8")
    _, seqs = read_a2m_or_fasta(msa, drop_lowercase_insertions=True, expected_length=6)
    assert seqs == ["MAGSDK", "MAGTDK"]

    gz_msa = tmp_path / "mini.a2m.gz"
    with gzip.open(gz_msa, "wt", encoding="utf-8") as fz:
        fz.write(">q/1-6\nmaGSDk\n>h1/1-6\nmaGTDk\n")
    _, gz_seqs = read_a2m_or_fasta(gz_msa, drop_lowercase_insertions=True, expected_length=6)
    assert gz_seqs == ["MAGSDK", "MAGTDK"]
