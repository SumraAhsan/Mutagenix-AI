"""Core AminoGrapes Model 01 scoring engine for Mutagenix AI."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.aminograpes.evolutionary import EvolutionaryProfile
from src.aminograpes.structural import StructuralProfile, build_burial_array
from src.aminograpes.validation import ParsedSubstitution, validate_mutation
from src.utils.config import (
    AA_TO_IDX,
    CORE_METHOD,
    METHOD_DOI,
    PROJECT_NAME,
    PROJECT_OWNER,
    PROJECT_VERSION,
)


@dataclass
class MutationScoreResult:
    mutation: str
    is_valid: bool
    predicted_score: Optional[float]
    alignment_only_score: Optional[float]
    mean_burial: Optional[float]
    mean_rsa: Optional[float]
    num_substitutions: int
    site_details: List[Dict[str, Any]]
    errors: List[str]
    warnings: List[str]


class AminoGrapesModel:
    def __init__(
        self,
        evolutionary_profile: EvolutionaryProfile,
        structural_profile: StructuralProfile,
        missing_burial_strategy: str = "nan",
    ) -> None:
        self.evo = evolutionary_profile
        self.struct = structural_profile
        self.wt_sequence = evolutionary_profile.wt_sequence
        self.seq_len = len(self.wt_sequence)
        if missing_burial_strategy not in ("nan", "unit"):
            raise ValueError("missing_burial_strategy must be 'nan' or 'unit'.")
        self.missing_burial_strategy = missing_burial_strategy
        self.burial_weights = build_burial_array(
            structural_profile, self.seq_len, missing_strategy=missing_burial_strategy
        )
        self.rsa_values = np.where(
            np.isfinite(self.burial_weights), 1.0 - self.burial_weights, np.nan
        )
        self.created_at = datetime.now(timezone.utc).isoformat()

    def get_metadata(self) -> Dict[str, Any]:
        covered_sites = int(np.isfinite(self.burial_weights).sum())
        return {
            "application": PROJECT_NAME,
            "owner": PROJECT_OWNER,
            "app_version": PROJECT_VERSION,
            "method": CORE_METHOD,
            "methodology_doi": METHOD_DOI,
            "implementation_note": (
                "Closed-form Model 01 reproduction from published equations "
                "(pending cross-check against original source notebook)."
            ),
            "formula": "S(m) = sum_i (1 - RSA_i) * [ln f_i(a_mut) - ln f_i(a_wt)]",
            "theta": self.evo.theta,
            "epsilon": self.evo.epsilon,
            "msa_source": self.evo.msa_source,
            "msa_num_seqs": self.evo.num_sequences_total,
            "msa_num_seqs_used": self.evo.num_sequences_used,
            "msa_subsampled": self.evo.subsampled,
            "msa_neff": round(self.evo.neff, 4),
            "wt_matches_msa_query": self.evo.wt_matches_query,
            "structure_source": self.struct.structure_source,
            "chain_id": self.struct.chain_id,
            "probe_radius_A": self.struct.probe_radius,
            "sasa_points": self.struct.n_points,
            "max_asa_scale": "Tien et al. (2013) theoretical Gly-X-Gly",
            "sequence_length": self.seq_len,
            "structural_covered_sites": covered_sites,
            "structural_coverage_pct": round(100.0 * covered_sites / max(self.seq_len, 1), 2),
            "missing_burial_strategy": self.missing_burial_strategy,
            "computed_at_utc": self.created_at,
        }

    def _score_substitutions(
        self, subs: List[ParsedSubstitution]
    ) -> tuple[Optional[float], Optional[float], Optional[float], Optional[float], List[Dict[str, Any]], List[str]]:
        total_weighted = 0.0
        total_unweighted = 0.0
        has_missing_burial = False
        burial_list: List[float] = []
        rsa_list: List[float] = []
        site_details: List[Dict[str, Any]] = []
        warnings: List[str] = []

        for sub in subs:
            idx = sub.position - 1
            wt_idx = AA_TO_IDX[sub.wt]
            mut_idx = AA_TO_IDX[sub.mut]

            f_wt = float(self.evo.frequencies[idx, wt_idx])
            f_mut = float(self.evo.frequencies[idx, mut_idx])
            log_odds = float(self.evo.log_frequencies[idx, mut_idx] - self.evo.log_frequencies[idx, wt_idx])

            burial = float(self.burial_weights[idx])
            rsa = float(self.rsa_values[idx])
            if not np.isfinite(burial):
                has_missing_burial = True
                weighted = float("nan")
                warnings.append(
                    f"Missing structural burial weight (PDB coverage gap) at position {sub.position}."
                )
            else:
                weighted = burial * log_odds
                total_weighted += weighted
                burial_list.append(burial)
                rsa_list.append(rsa)

            total_unweighted += log_odds

            site_details.append(
                {
                    "position": sub.position,
                    "wt_aa": sub.wt,
                    "mut_aa": sub.mut,
                    "f_wt": f_wt,
                    "f_mut": f_mut,
                    "log_odds": log_odds,
                    "rsa": rsa if np.isfinite(rsa) else None,
                    "burial_weight": burial if np.isfinite(burial) else None,
                    "weighted_contribution": weighted if np.isfinite(weighted) else None,
                    "site_neff": float(self.evo.site_neff[idx]),
                    "conservation": float(self.evo.conservation[idx]),
                }
            )

        pred = None if has_missing_burial else float(total_weighted)
        mean_burial = float(np.mean(burial_list)) if burial_list else None
        mean_rsa = float(np.mean(rsa_list)) if rsa_list else None
        return pred, float(total_unweighted), mean_burial, mean_rsa, site_details, warnings

    def score_mutation(self, raw_mutation: str) -> MutationScoreResult:
        val = validate_mutation(raw_mutation, self.wt_sequence)
        if not val.is_valid:
            return MutationScoreResult(
                mutation=raw_mutation,
                is_valid=False,
                predicted_score=None,
                alignment_only_score=None,
                mean_burial=None,
                mean_rsa=None,
                num_substitutions=0,
                site_details=[],
                errors=val.errors,
                warnings=val.warnings,
            )

        pred, unwt, mean_b, mean_r, details, warn = self._score_substitutions(val.substitutions)
        return MutationScoreResult(
            mutation=val.normalized or raw_mutation,
            is_valid=True,
            predicted_score=pred,
            alignment_only_score=unwt,
            mean_burial=mean_b,
            mean_rsa=mean_r,
            num_substitutions=len(val.substitutions),
            site_details=details,
            errors=[],
            warnings=val.warnings + warn,
        )

    def score_dataframe(
        self,
        df: pd.DataFrame,
        mutation_col: str = "mutant",
        dms_score_col: Optional[str] = "DMS_score",
        dms_bin_col: Optional[str] = "DMS_score_bin",
    ) -> pd.DataFrame:
        records: List[Dict[str, Any]] = []
        for _, row in df.iterrows():
            raw_mut = str(row[mutation_col])
            res = self.score_mutation(raw_mut)
            first_pos = res.site_details[0]["position"] if res.site_details else None
            first_wt = res.site_details[0]["wt_aa"] if res.site_details else None
            first_mut = res.site_details[0]["mut_aa"] if res.site_details else None
            mean_log_odds = sum(d["log_odds"] for d in res.site_details) if res.site_details else None
            mean_cons = float(np.mean([d["conservation"] for d in res.site_details])) if res.site_details else None

            rec: Dict[str, Any] = {
                "mutation": res.mutation if res.is_valid else raw_mut,
                "is_valid": res.is_valid,
                "num_substitutions": res.num_substitutions,
                "position": first_pos,
                "wt_aa": first_wt,
                "mut_aa": first_mut,
                "predicted_score": res.predicted_score,
                "alignment_only_score": res.alignment_only_score,
                "log_odds_sum": mean_log_odds,
                "mean_rsa": res.mean_rsa,
                "mean_burial": res.mean_burial,
                "mean_conservation": mean_cons,
                "validation_error": "; ".join(res.errors) if res.errors else "",
                "validation_warning": "; ".join(res.warnings) if res.warnings else "",
            }
            if dms_score_col and dms_score_col in df.columns:
                rec["dms_score"] = pd.to_numeric(row[dms_score_col], errors="coerce")
            else:
                rec["dms_score"] = np.nan

            if dms_bin_col and dms_bin_col in df.columns:
                rec["dms_score_bin"] = row[dms_bin_col]

            records.append(rec)

        return pd.DataFrame(records)

    def site_saturation_scores(self, position: int) -> pd.DataFrame:
        if position < 1 or position > self.seq_len:
            raise ValueError(f"Position {position} out of bounds (1..{self.seq_len}).")
        wt_aa = self.wt_sequence[position - 1]
        rows = []
        for aa in sorted(AA_TO_IDX.keys()):
            res = self.score_mutation(f"{wt_aa}{position}{aa}")
            rows.append(
                {
                    "mutation": f"{wt_aa}{position}{aa}",
                    "wt_aa": wt_aa,
                    "mut_aa": aa,
                    "position": position,
                    "predicted_score": res.predicted_score,
                    "alignment_only_score": res.alignment_only_score,
                    "burial_weight": res.mean_burial,
                    "rsa": res.mean_rsa,
                    "f_mut": res.site_details[0]["f_mut"] if res.site_details else None,
                    "is_wt": aa == wt_aa,
                }
            )
        return pd.DataFrame(rows)
