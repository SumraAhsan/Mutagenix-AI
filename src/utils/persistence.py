"""SQLite workspace persistence for Mutagenix AI."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from src.utils.config import CUSTOM_UPLOADS_DIR, WORKSPACE_DB_PATH

DEFAULT_STATE: Dict[str, Any] = {
    "mode": "none",
    "sample_assay_dir": "",
    "custom_dir": "",
    "custom_name": "",
    "theta": 0.2,
    "epsilon": 0.01,
    "missing_burial": "nan",
    "last_mutation": "",
    "last_pos": 1,
    "comparison_mutations": [],
    "ranking_search": "",
    "ranking_sort": "Highest first",
    "updated_at": "",
}


def _connect(db_path: Path = WORKSPACE_DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=10)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS workspace_state (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            payload TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def load_workspace_state(db_path: Path = WORKSPACE_DB_PATH) -> Dict[str, Any]:
    if not db_path.exists():
        return dict(DEFAULT_STATE)
    try:
        with _connect(db_path) as conn:
            row = conn.execute("SELECT payload FROM workspace_state WHERE id = 1").fetchone()
        if not row:
            return dict(DEFAULT_STATE)
        parsed = json.loads(row[0])
        merged = dict(DEFAULT_STATE)
        if isinstance(parsed, dict):
            merged.update(parsed)
        return merged
    except Exception:
        return dict(DEFAULT_STATE)


def save_workspace_state(updates: Dict[str, Any], db_path: Path = WORKSPACE_DB_PATH) -> Dict[str, Any]:
    current = load_workspace_state(db_path)
    current.update(updates)
    now = datetime.now(timezone.utc).isoformat()
    current["updated_at"] = now
    payload = json.dumps(current, default=str)
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO workspace_state (id, payload, updated_at)
            VALUES (1, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                payload = excluded.payload,
                updated_at = excluded.updated_at
            """,
            (payload, now),
        )
        conn.commit()
    return current


def reset_workspace_state(db_path: Path = WORKSPACE_DB_PATH) -> Dict[str, Any]:
    fresh = dict(DEFAULT_STATE)
    if db_path.exists():
        with _connect(db_path) as conn:
            conn.execute("DELETE FROM workspace_state WHERE id = 1")
            conn.commit()
    return fresh


def persist_custom_upload_files(
    dataset_name: str,
    dms_bytes: bytes,
    dms_filename: str,
    wt_sequence_input: str = "",
    msa_bytes: Optional[bytes] = None,
    msa_filename: str = "",
    weights_bytes: Optional[bytes] = None,
    weights_filename: str = "",
    pdb_bytes: Optional[bytes] = None,
    pdb_filename: str = "",
    base_dir: Path = CUSTOM_UPLOADS_DIR,
) -> Path:
    safe_id = (
        "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in dataset_name).strip("_")
        or "custom_dataset"
    )
    target_dir = base_dir / safe_id
    target_dir.mkdir(parents=True, exist_ok=True)

    dms_name = Path(dms_filename).name or "mutations.csv"
    (target_dir / dms_name).write_bytes(dms_bytes)

    msa_name = ""
    if msa_bytes is not None:
        msa_name = Path(msa_filename).name or "alignment.a2m"
        (target_dir / msa_name).write_bytes(msa_bytes)

    weights_name = ""
    if weights_bytes is not None:
        weights_name = Path(weights_filename).name or "msa_weights.npy"
        (target_dir / weights_name).write_bytes(weights_bytes)

    pdb_name = ""
    if pdb_bytes is not None:
        pdb_name = Path(pdb_filename).name or "structure.pdb"
        (target_dir / pdb_name).write_bytes(pdb_bytes)

    manifest = {
        "dataset_name": dataset_name,
        "dms_file": dms_name,
        "wt_sequence_input": wt_sequence_input,
        "msa_file": msa_name,
        "weights_file": weights_name,
        "pdb_file": pdb_name,
    }
    (target_dir / "custom_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return target_dir


def load_persisted_custom_manifest(custom_dir: str | Path) -> Optional[Dict[str, Any]]:
    cdir = Path(custom_dir)
    manifest_path = cdir / "custom_manifest.json"
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dms_path = cdir / manifest["dms_file"]
    if not dms_path.exists():
        return None

    out: Dict[str, Any] = {
        "dataset_name": manifest.get("dataset_name", cdir.name),
        "dms_bytes": dms_path.read_bytes(),
        "dms_filename": manifest["dms_file"],
        "wt_sequence_input": manifest.get("wt_sequence_input", ""),
        "msa_bytes": None,
        "msa_filename": "",
        "weights_bytes": None,
        "weights_filename": "",
        "pdb_bytes": None,
        "pdb_filename": "",
    }
    if manifest.get("msa_file") and (cdir / manifest["msa_file"]).exists():
        out["msa_bytes"] = (cdir / manifest["msa_file"]).read_bytes()
        out["msa_filename"] = manifest["msa_file"]
    if manifest.get("weights_file") and (cdir / manifest["weights_file"]).exists():
        out["weights_bytes"] = (cdir / manifest["weights_file"]).read_bytes()
        out["weights_filename"] = manifest["weights_file"]
    if manifest.get("pdb_file") and (cdir / manifest["pdb_file"]).exists():
        out["pdb_bytes"] = (cdir / manifest["pdb_file"]).read_bytes()
        out["pdb_filename"] = manifest["pdb_file"]
    return out
