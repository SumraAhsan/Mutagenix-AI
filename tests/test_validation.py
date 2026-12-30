"""Automated tests for sequence and mutation validation."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.aminograpes.validation import (
    clean_sequence,
    parse_mutation_string,
    validate_batch,
    validate_mutation,
    validate_sequence,
)


def test_clean_sequence_strips_fasta_header_and_whitespace():
    raw = ">sp|P00001|TEST\n mktll \n vfag \n"
    assert clean_sequence(raw) == "MKTLLVFAG"


def test_validate_sequence_accepts_standard_residues():
    res = validate_sequence("ACDEFGHIKLMNPQRSTVWY")
    assert res.is_valid is True
    assert res.length == 20


def test_validate_sequence_rejects_non_standard_chars():
    res = validate_sequence("MKTXZ*123")
    assert res.is_valid is False
    assert set(res.invalid_chars) == {"X", "Z", "*", "1", "2", "3"}


def test_parse_single_and_multi_mutation():
    subs, errs = parse_mutation_string("A12G")
    assert not errs and len(subs) == 1
    subs_m, errs_m = parse_mutation_string("A12G:K45R")
    assert not errs_m and len(subs_m) == 2


def test_validate_mutation_matches_wt_and_bounds():
    wt_seq = "MKTLLVFAGP"
    assert validate_mutation("K2R", wt_seq).is_valid is True
    assert validate_mutation("A2R", wt_seq).is_valid is False
    assert validate_mutation("P11A", wt_seq).is_valid is False


def test_validate_mutation_synonymous_and_duplicate_site():
    wt_seq = "MKTLLVFAGP"
    syn = validate_mutation("M1M", wt_seq)
    assert syn.is_valid is True and any("synonymous" in w.lower() for w in syn.warnings)
    dup = validate_mutation("K2R:K2E", wt_seq)
    assert dup.is_valid is False


def test_validate_batch():
    wt_seq = "MKTLLVFAGP"
    results = validate_batch(["M1L", "K2R", "Z99X", "G9W"], wt_seq)
    assert [r.is_valid for r in results] == [True, True, False, True]
