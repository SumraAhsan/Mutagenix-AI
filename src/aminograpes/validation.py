"""Protein sequence and mutation record validation for Mutagenix AI."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from src.utils.config import STANDARD_AA

SINGLE_MUTATION_RE = re.compile(r"^([A-Za-z])(\d+)([A-Za-z])$")
STANDARD_AA_SET = set(STANDARD_AA)


@dataclass(frozen=True)
class ParsedSubstitution:
    wt: str
    position: int
    mut: str

    def __str__(self) -> str:
        return f"{self.wt}{self.position}{self.mut}"


@dataclass
class ValidationResult:
    raw_input: str
    is_valid: bool
    normalized: Optional[str] = None
    substitutions: List[ParsedSubstitution] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass
class SequenceValidationResult:
    is_valid: bool
    cleaned_sequence: str
    length: int
    invalid_chars: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def clean_sequence(raw_sequence: str) -> str:
    lines = [
        line.strip()
        for line in (raw_sequence or "").splitlines()
        if line.strip() and not line.strip().startswith(">")
    ]
    return re.sub(r"\s+", "", "".join(lines)).upper()


def validate_sequence(raw_sequence: str) -> SequenceValidationResult:
    cleaned = clean_sequence(raw_sequence)
    errors: List[str] = []
    warnings: List[str] = []

    if not cleaned:
        errors.append("Sequence is empty. Provide an amino-acid sequence using standard 1-letter codes.")
        return SequenceValidationResult(is_valid=False, cleaned_sequence="", length=0, errors=errors)

    invalid_chars = sorted(set(cleaned) - STANDARD_AA_SET)
    if invalid_chars:
        errors.append(
            f"Sequence contains non-standard amino-acid symbol(s): {', '.join(invalid_chars)}. "
            f"Allowed symbols: {STANDARD_AA}."
        )
    if len(cleaned) < 10:
        warnings.append(f"Sequence is very short ({len(cleaned)} residues); verify this is intentional.")

    return SequenceValidationResult(
        is_valid=len(errors) == 0,
        cleaned_sequence=cleaned,
        length=len(cleaned),
        invalid_chars=invalid_chars,
        errors=errors,
        warnings=warnings,
    )


def parse_mutation_string(raw_mutation: str) -> Tuple[List[ParsedSubstitution], List[str]]:
    text = (raw_mutation or "").strip()
    if not text:
        return [], ["Mutation input is empty. Example format: A123G or A123G:K45R."]

    tokens = [tok.strip() for tok in re.split(r"[:;,/\s]+", text) if tok.strip()]
    subs: List[ParsedSubstitution] = []
    errors: List[str] = []

    for tok in tokens:
        match = SINGLE_MUTATION_RE.match(tok)
        if not match:
            errors.append(
                f"Invalid mutation token '{tok}'. Expected format '<WT><pos><MUT>' (e.g., A123G)."
            )
            continue
        wt, pos_str, mut = match.group(1).upper(), match.group(2), match.group(3).upper()
        pos = int(pos_str)
        if pos < 1:
            errors.append(f"Position in '{tok}' must be >= 1 (1-based protein indexing).")
        if wt not in STANDARD_AA_SET:
            errors.append(f"Wild-type residue '{wt}' in '{tok}' is not a standard amino acid.")
        if mut not in STANDARD_AA_SET:
            errors.append(f"Mutant residue '{mut}' in '{tok}' is not a standard amino acid.")
        subs.append(ParsedSubstitution(wt=wt, position=pos, mut=mut))

    return subs, errors


def validate_mutation(raw_mutation: str, wt_sequence: str, offset: int = 0) -> ValidationResult:
    seq = clean_sequence(wt_sequence)
    subs, errors = parse_mutation_string(raw_mutation)
    warnings: List[str] = []

    if errors:
        return ValidationResult(
            raw_input=raw_mutation, is_valid=False, substitutions=subs, errors=errors, warnings=warnings
        )

    seen_positions = set()
    for sub in subs:
        idx = sub.position - 1 - offset
        if idx < 0 or idx >= len(seq):
            errors.append(
                f"Position {sub.position} in '{sub}' is out of bounds for sequence length "
                f"{len(seq)} (valid range: {1 + offset}–{len(seq) + offset})."
            )
            continue
        expected_wt = seq[idx]
        if sub.wt != expected_wt:
            errors.append(
                f"Wild-type mismatch at position {sub.position}: input specifies '{sub.wt}', "
                f"but the reference sequence has '{expected_wt}'."
            )
        if sub.position in seen_positions:
            errors.append(
                f"Duplicate substitution at position {sub.position}. Provide at most one substitution per site."
            )
        seen_positions.add(sub.position)
        if sub.wt == sub.mut:
            warnings.append(
                f"'{sub}' is a synonymous substitution (WT equals mutant); AminoGrapes score is 0.0."
            )

    normalized = ":".join(str(s) for s in subs) if not errors else None
    return ValidationResult(
        raw_input=raw_mutation,
        is_valid=len(errors) == 0,
        normalized=normalized,
        substitutions=subs,
        errors=errors,
        warnings=warnings,
    )


def validate_batch(raw_mutations: List[str], wt_sequence: str, offset: int = 0) -> List[ValidationResult]:
    return [validate_mutation(m, wt_sequence, offset=offset) for m in raw_mutations]
