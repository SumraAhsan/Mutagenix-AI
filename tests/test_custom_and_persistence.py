"""Tests for SQLite workspace persistence, .npy MSA weights, and custom uploads."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.aminograpes.evolutionary import compute_evolutionary_profile, encode_alignment
from src.data.custom_loader import (
    build_custom_workspace,
    load_viral_catalog,
    parse_all_models_csv,
    parse_benchmark_per_assay_csv,
)
from src.utils.persistence import (
    load_persisted_custom_manifest,
    load_workspace_state,
    persist_custom_upload_files,
    reset_workspace_state,
    save_workspace_state,
)


def test_sqlite_persistence_roundtrip_and_reset(tmp_path):
    db = tmp_path / "workspace.db"
    assert load_workspace_state(db)["mode"] == "none"

    save_workspace_state(
        {"mode": "sample", "sample_assay_dir": "/tmp/tat", "last_mutation": "E2D"},
        db_path=db,
    )
    reloaded = load_workspace_state(db)
    assert reloaded["sample_assay_dir"] == "/tmp/tat"
    assert reloaded["last_mutation"] == "E2D"

    reset_workspace_state(db)
    assert load_workspace_state(db)["mode"] == "none"


def test_external_npy_weights_override():
    seqs = ["ACDE", "ACDE", "WYHK"]
    mat, _ = encode_alignment(seqs)
    prof = compute_evolutionary_profile(
        mat, wt_sequence="ACDE", theta=0.2, epsilon=0.01, external_weights=np.array([0.25, 0.25, 0.50])
    )
    assert np.isclose(prof.neff, 1.0)


def test_custom_upload_modes_and_persisted_manifest(tmp_path):
    df = pd.DataFrame({"mutant": ["A1G", "C2S", "D3E"], "DMS_score": [-0.5, 0.2, -0.8]})
    msa_bytes = b">wt\nACDE\n>h1\nACDE\n>h2\nGCDE\n"

    ws_csv, errs = build_custom_workspace(dataset_name="Test CSV", dms_df=df, wt_sequence_input="ACDE")
    assert not errs and ws_csv["data_mode"] == "csv_only"

    ws_msa, errs_msa = build_custom_workspace(
        dataset_name="Test MSA", dms_df=df, wt_sequence_input="ACDE", msa_bytes=msa_bytes, msa_filename="test.a2m"
    )
    assert not errs_msa and ws_msa["data_mode"] == "msa_only"
    assert ws_msa["ranked_df"]["predicted_score"].isna().all()

    cdir = persist_custom_upload_files(
        dataset_name="Test Persisted",
        dms_bytes=df.to_csv(index=False).encode("utf-8"),
        dms_filename="muts.csv",
        wt_sequence_input="ACDE",
        msa_bytes=msa_bytes,
        msa_filename="test.a2m",
        base_dir=tmp_path,
    )
    manifest = load_persisted_custom_manifest(cdir)
    assert manifest is not None and manifest["msa_bytes"] == msa_bytes


def test_benchmark_csv_parsers_and_github_size_limit():
    pa_df = pd.DataFrame({"DMS_id": ["A", "B"], "aminograpes": [0.45, 0.55], "plain": [0.35, 0.45]})
    assert np.isclose(parse_benchmark_per_assay_csv(pa_df)["means"]["aminograpes"], 0.50)

    am_df = pd.DataFrame({"DMS_id": ["A", "B"], "ModelA": [0.6, 0.4], "ModelB": [0.2, 0.3]})
    assert parse_all_models_csv(am_df).iloc[0]["Model"] == "ModelA"

    # Guardrail: every tracked file in data/ must stay under GitHub's 25 MB browser limit
    data_root = Path(__file__).resolve().parents[1] / "data"
    if data_root.exists():
        for p in data_root.rglob("*"):
            if p.is_file():
                assert p.stat().st_size < 25 * 1024 * 1024, f"{p.name} exceeds 25 MB GitHub limit"
