"""Evolutionary MSA frequency and sequence-weighting module for AminoGrapes Model 01.

Supports plain .a2m/.fasta and gzip-compressed .a2m.gz/.fasta.gz files natively
so large alignments stay well below GitHub's 25 MB file-size limit.
"""
from __future__ import annotations

import gzip
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from src.utils.config import AA_LIST, AA_TO_IDX, DEFAULT_EPSILON, DEFAULT_THETA


@dataclass
class EvolutionaryProfile:
    wt_sequence: str
    frequencies: np.ndarray
    log_frequencies: np.ndarray
    raw_weighted_counts: np.ndarray
    site_neff: np.ndarray
    shannon_entropy: np.ndarray
    conservation: np.ndarray
    num_sequences_total: int
    num_sequences_used: int
    neff: float
    theta: float
    epsilon: float
    msa_source: str
    wt_matches_query: bool
    subsampled: bool = False


def read_a2m_or_fasta(
    path: str | Path,
    drop_lowercase_insertions: bool = True,
    expected_length: Optional[int] = None,
) -> Tuple[List[str], List[str]]:
    """Read an A2M, FASTA, or gzip-compressed (.gz) MSA file."""
    p = Path(path)
    headers: List[str] = []
    raw_sequences: List[str] = []
    current_chunks: List[str] = []

    opener = (
        gzip.open(p, "rt", encoding="utf-8", errors="replace")
        if p.suffix.lower() == ".gz"
        else open(p, "r", encoding="utf-8", errors="replace")
    )
    with opener as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_chunks:
                    raw_sequences.append("".join(current_chunks))
                    current_chunks = []
                headers.append(line[1:])
            else:
                current_chunks.append(line)

    if current_chunks:
        raw_sequences.append("".join(current_chunks))

    if not raw_sequences:
        raise ValueError(f"No sequences found in MSA file: {path}")

    if not drop_lowercase_insertions:
        return headers, [s.upper() for s in raw_sequences]

    stripped = [
        "".join(ch for ch in s if ch.isupper() or ch in "-.")
        for s in raw_sequences
    ]
    if expected_length is None or len(stripped[0]) == expected_length:
        return headers, stripped

    query_no_dot = raw_sequences[0].replace(".", "")
    if len(query_no_dot) == expected_length:
        keep_mask = [ch != "." for ch in raw_sequences[0]]
        q_len = len(raw_sequences[0])
        preserved: List[str] = []
        for s in raw_sequences:
            if len(s) == q_len:
                preserved.append("".join(ch.upper() for ch, keep in zip(s, keep_mask) if keep))
            elif len(s.replace(".", "")) == expected_length:
                preserved.append(s.replace(".", "").upper())
        if preserved:
            return headers, preserved

    exact = [s.upper() for s in raw_sequences if len(s) == expected_length]
    if exact:
        return headers, exact

    return headers, stripped


def encode_alignment(sequences: List[str]) -> Tuple[np.ndarray, int]:
    target_len = len(sequences[0])
    aligned = [s for s in sequences if len(s) == target_len]
    if not aligned:
        raise ValueError("No aligned sequences match the query sequence length.")

    n_seqs = len(aligned)
    matrix = np.full((n_seqs, target_len), -1, dtype=np.int8)

    lut = np.full(128, -1, dtype=np.int8)
    for aa, idx in AA_TO_IDX.items():
        lut[ord(aa)] = idx

    for row_idx, seq in enumerate(aligned):
        arr = np.frombuffer(seq.encode("ascii", errors="replace"), dtype=np.uint8)
        arr = np.where(arr < 128, arr, 0)
        matrix[row_idx] = lut[arr]

    return matrix, target_len


def compute_sequence_weights(
    msa_matrix: np.ndarray,
    theta: float = DEFAULT_THETA,
    block_size: int = 512,
) -> np.ndarray:
    n_seqs, seq_len = msa_matrix.shape
    if n_seqs == 0:
        raise ValueError("MSA matrix is empty.")
    if n_seqs == 1:
        return np.ones(1, dtype=np.float64)

    cutoff = 1.0 - float(theta)
    valid_mask = msa_matrix >= 0
    n_cols = seq_len * 20

    if n_cols <= 12000:
        one_hot = np.zeros((n_seqs, n_cols), dtype=np.float32)
        rows = np.arange(n_seqs)[:, None]
        cols = np.arange(seq_len)[None, :]
        flat_cols = cols * 20 + np.clip(msa_matrix, 0, 19)
        one_hot[rows.repeat(seq_len, axis=1)[valid_mask], flat_cols[valid_mask]] = 1.0

        valid_counts = valid_mask.astype(np.float32).sum(axis=1)
        cluster_sizes = np.zeros(n_seqs, dtype=np.float64)

        for start in range(0, n_seqs, block_size):
            end = min(start + block_size, n_seqs)
            matches = one_hot[start:end] @ one_hot.T
            denom = np.maximum(valid_counts[start:end, None], 1.0)
            ident = matches / denom
            cluster_sizes[start:end] = (ident >= cutoff).sum(axis=1)

        return 1.0 / np.maximum(cluster_sizes, 1.0)

    valid_counts = valid_mask.sum(axis=1).astype(np.float64)
    cluster_sizes = np.zeros(n_seqs, dtype=np.float64)
    for k in range(n_seqs):
        matches = ((msa_matrix == msa_matrix[k]) & valid_mask[k]).sum(axis=1)
        denom = max(valid_counts[k], 1.0)
        cluster_sizes[k] = float((matches / denom >= cutoff).sum())
    return 1.0 / np.maximum(cluster_sizes, 1.0)


def compute_evolutionary_profile(
    msa_matrix: np.ndarray,
    wt_sequence: str,
    theta: float = DEFAULT_THETA,
    epsilon: float = DEFAULT_EPSILON,
    msa_source: str = "MSA",
    max_sequences: Optional[int] = 4000,
    seed: int = 42,
    num_sequences_total: Optional[int] = None,
    external_weights: Optional[np.ndarray] = None,
) -> EvolutionaryProfile:
    total_seqs = num_sequences_total if num_sequences_total is not None else int(msa_matrix.shape[0])
    subsampled = False
    working = msa_matrix
    weights: Optional[np.ndarray] = None

    if external_weights is not None:
        ext = np.asarray(external_weights, dtype=np.float64).reshape(-1)
        if ext.shape[0] != working.shape[0]:
            raise ValueError(
                f"MSA weights length ({ext.shape[0]}) does not match aligned sequence count ({working.shape[0]})."
            )
        if not np.all(np.isfinite(ext)) or np.any(ext < 0) or ext.sum() <= 0:
            raise ValueError("MSA weights file contains invalid or zero-sum values.")
        weights = ext
        if max_sequences is not None and working.shape[0] > max(max_sequences, 25000):
            rng = np.random.default_rng(seed)
            rest = rng.choice(np.arange(1, working.shape[0]), size=24999, replace=False)
            rest.sort()
            indices = np.concatenate(([0], rest))
            working = working[indices]
            weights = weights[indices]
            subsampled = True
    elif max_sequences is not None and working.shape[0] > max_sequences:
        rng = np.random.default_rng(seed)
        rest = rng.choice(np.arange(1, working.shape[0]), size=max_sequences - 1, replace=False)
        rest.sort()
        indices = np.concatenate(([0], rest))
        working = working[indices]
        subsampled = True

    n_used, seq_len = working.shape
    if weights is None:
        weights = compute_sequence_weights(working, theta=theta)
    neff = float(weights.sum())

    counts = np.zeros((seq_len, 20), dtype=np.float64)
    for aa_idx in range(20):
        mask = (working == aa_idx).astype(np.float64)
        counts[:, aa_idx] = weights @ mask

    site_neff = counts.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        emp_freq = np.where(
            site_neff[:, None] > 0.0,
            counts / np.where(site_neff[:, None] > 0.0, site_neff[:, None], 1.0),
            1.0 / 20.0,
        )

    frequencies = (1.0 - float(epsilon)) * emp_freq + (float(epsilon) / 20.0)
    frequencies = frequencies / frequencies.sum(axis=1, keepdims=True)
    log_frequencies = np.log(frequencies)

    shannon_entropy = -np.sum(frequencies * np.log2(frequencies), axis=1)
    max_entropy = float(np.log2(20.0))
    conservation = np.clip(1.0 - shannon_entropy / max_entropy, 0.0, 1.0)

    query_chars = "".join(AA_LIST[idx] if idx >= 0 else "-" for idx in working[0])
    wt_matches_query = query_chars == wt_sequence.upper()

    return EvolutionaryProfile(
        wt_sequence=wt_sequence.upper(),
        frequencies=frequencies,
        log_frequencies=log_frequencies,
        raw_weighted_counts=counts,
        site_neff=site_neff,
        shannon_entropy=shannon_entropy,
        conservation=conservation,
        num_sequences_total=total_seqs,
        num_sequences_used=n_used,
        neff=neff,
        theta=float(theta),
        epsilon=float(epsilon),
        msa_source=msa_source,
        wt_matches_query=wt_matches_query,
        subsampled=subsampled,
    )


def load_evolutionary_profile_from_msa(
    msa_path: str | Path,
    wt_sequence: str,
    theta: float = DEFAULT_THETA,
    epsilon: float = DEFAULT_EPSILON,
    max_sequences: Optional[int] = 4000,
    seed: int = 42,
    external_weights: Optional[np.ndarray] = None,
) -> EvolutionaryProfile:
    msa_path = Path(msa_path)
    _, sequences = read_a2m_or_fasta(
        msa_path,
        drop_lowercase_insertions=True,
        expected_length=len(wt_sequence),
    )
    total_seqs = len(sequences)
    msa_matrix, msa_len = encode_alignment(sequences)

    if msa_len != len(wt_sequence):
        raise ValueError(
            f"MSA column length ({msa_len}) does not match wild-type sequence length ({len(wt_sequence)})."
        )

    return compute_evolutionary_profile(
        msa_matrix=msa_matrix,
        wt_sequence=wt_sequence,
        theta=theta,
        epsilon=epsilon,
        msa_source=msa_path.name,
        max_sequences=max_sequences,
        seed=seed,
        num_sequences_total=total_seqs,
        external_weights=external_weights,
    )


def profile_to_dataframe(profile: EvolutionaryProfile) -> "pd.DataFrame":
    import pandas as pd

    rows = []
    for i, aa in enumerate(profile.wt_sequence):
        wt_idx = AA_TO_IDX.get(aa)
        wt_freq = float(profile.frequencies[i, wt_idx]) if wt_idx is not None else float("nan")
        consensus_idx = int(np.argmax(profile.frequencies[i]))
        rows.append(
            {
                "position": i + 1,
                "wt_aa": aa,
                "consensus_aa": AA_LIST[consensus_idx],
                "wt_frequency": wt_freq,
                "consensus_frequency": float(profile.frequencies[i, consensus_idx]),
                "site_neff": float(profile.site_neff[i]),
                "shannon_entropy_bits": float(profile.shannon_entropy[i]),
                "conservation": float(profile.conservation[i]),
            }
        )
    return pd.DataFrame(rows)
