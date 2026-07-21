"""TRANSPARENT labelling function: configuration -> five sub-scores.

This is the ground-truth generator for the SYNTHETIC dataset only. It encodes
domain knowledge as an explicit, auditable additive model so a reader of the
academic report can see exactly why a configuration earns its labels.

    sub_score = base(architecture) + sum(bounded contributions) + noise
    then clamped to [floor, 100].

IMPORTANT ARCHITECTURAL BOUNDARY
--------------------------------
This module is imported ONLY by `datagen.py` (to build the CSV) and by the unit
tests. It is NEVER imported by `scoring.py` or the API. At inference time the
trained ML model must reproduce this mapping from features alone — it does not
call the labeller. This keeps "the rules we believe" (here) cleanly separated
from "the rules the model learned" (model.py / scoring.py).

All coefficients below are on the 0-100 risk scale and are documented inline.
"""

from __future__ import annotations

import numpy as np

from .aggregation import apply_floor
from .schema import DEFAULT_FLOOR, DIMENSIONS, RANDOM_SEED

# --------------------------------------------------------------------------- #
# 1. Architecture base risk (before any mitigation / context adjustment)
# --------------------------------------------------------------------------- #
# Rationale:
#   public_llm  data leaves the org boundary to a shared external service ->
#               high DCR/PLR/RCR/TDR.
#   private_llm self-hosted, data stays inside -> low across the board; IPR
#               still depends on whether proprietary data is used.
#   rag         retrieval can surface confidential documents into prompts ->
#               moderate DCR/IPR, strongly modulated by access control.
#   federated   raw data stays local (lower DCR) but federation partners and
#               gradient/inference leakage raise TDR and PLR notably.
ARCH_BASE: dict[str, dict[str, float]] = {
    #                DCR   IPR   PLR   RCR   TDR
    "public_llm":  {"DCR": 55, "IPR": 45, "PLR": 55, "RCR": 50, "TDR": 60},
    "private_llm": {"DCR": 18, "IPR": 20, "PLR": 18, "RCR": 20, "TDR": 15},
    "rag":         {"DCR": 40, "IPR": 42, "PLR": 35, "RCR": 35, "TDR": 38},
    "federated":   {"DCR": 30, "IPR": 32, "PLR": 45, "RCR": 38, "TDR": 58},
}

# --------------------------------------------------------------------------- #
# 2. Context / exposure modifiers (raise risk)
# --------------------------------------------------------------------------- #
# Data sensitivity: raises confidentiality, privacy and compliance risk.
SENSITIVITY_ADD: dict[str, dict[str, float]] = {
    "public":       {"DCR": 0,  "PLR": 0,  "RCR": 0},
    "internal":     {"DCR": 8,  "PLR": 6,  "RCR": 6},
    "confidential": {"DCR": 18, "PLR": 14, "RCR": 14},
    "regulated":    {"DCR": 26, "PLR": 24, "RCR": 28},
}

# Provider data-retention posture: longer / unknown retention raises the chance
# that data lingers outside the org -> DCR/PLR/TDR.
RETENTION_ADD: dict[str, dict[str, float]] = {
    "none":    {"DCR": 0,  "PLR": 0,  "TDR": 0},
    "short":   {"DCR": 5,  "PLR": 5,  "TDR": 4},
    "long":    {"DCR": 14, "PLR": 14, "TDR": 10},
    "unknown": {"DCR": 18, "PLR": 18, "TDR": 14},  # unknown treated as worst-ish
}

# Regulatory exposure: raises compliance risk and (for personal data) privacy.
REGULATORY_ADD: dict[str, dict[str, float]] = {
    "none":        {"RCR": 0,  "PLR": 0},
    "gdpr":        {"RCR": 16, "PLR": 8},
    "gdpr_sector": {"RCR": 26, "PLR": 12},  # GDPR + sector rules (e.g. health)
}

# Third-party dependency degree: raises TDR (and a little DCR via more surface).
THIRD_PARTY_ADD: dict[str, dict[str, float]] = {
    "none":               {"TDR": 0,  "DCR": 0},
    "single":             {"TDR": 8,  "DCR": 3},
    "multiple":           {"TDR": 18, "DCR": 7},
    "federated_partners": {"TDR": 26, "DCR": 9},
}

# RAG document-level access control (only meaningful for rag). Weak/no control
# lets retrieval surface confidential docs -> DCR/IPR.
RAG_ACCESS_ADD: dict[str, dict[str, float]] = {
    "n/a":    {"DCR": 0,  "IPR": 0},   # non-RAG architectures
    "fine":   {"DCR": 2,  "IPR": 2},   # fine-grained per-doc ACLs (best)
    "coarse": {"DCR": 12, "IPR": 12},
    "none":   {"DCR": 22, "IPR": 22},  # no retrieval access control (worst)
}

# --------------------------------------------------------------------------- #
# 3. Mitigations (lower risk) and IP-specific raisers
# --------------------------------------------------------------------------- #
# Each entry maps dimension -> delta (negative == mitigation).
PSEUDONYMISATION_DELTA = {"PLR": -18, "DCR": -6}
ENCRYPTION_TRANSIT_DELTA = {"DCR": -6, "TDR": -4}
ENCRYPTION_REST_DELTA = {"DCR": -8, "TDR": -3}
RESIDENCY_DELTA = {"RCR": -10, "TDR": -6}
HUMAN_REVIEW_DELTA = {"DCR": -3, "PLR": -3, "IPR": -3, "RCR": -3}

# IP exposure raisers.
FINETUNE_IP_DELTA = {"IPR": 24}         # proprietary data baked into weights
PROMPT_IP_DELTA = {"IPR": 18, "DCR": 6}  # IP routinely present in prompts


def _add(acc: dict[str, float], deltas: dict[str, float]) -> None:
    """In-place accumulate deltas into the per-dimension accumulator."""
    for dim, d in deltas.items():
        acc[dim] += d


def label_config(config: dict, floor: float = DEFAULT_FLOOR,
                 rng: np.random.Generator | None = None,
                 noise_sigma: float = 4.0) -> dict[str, float]:
    """Map a (normalised) configuration to five sub-scores in [floor, 100].

    Parameters
    ----------
    config : dict
        A configuration containing at least the schema feature columns.
    floor : float
        Residual-risk floor applied to every label (labels never reach 0).
    rng : np.random.Generator | None
        Source of controlled Gaussian noise. If None, no noise is added
        (deterministic mode, used by tests for exact reasoning).
    noise_sigma : float
        Standard deviation of the additive noise (0-100 scale).

    Returns
    -------
    dict {dimension: score} with each score in [floor, 100].
    """
    arch = config["architecture"]

    # Start from the architecture base risk profile.
    acc: dict[str, float] = {dim: float(ARCH_BASE[arch].get(dim, 0.0))
                             for dim in DIMENSIONS}

    # Exposure modifiers.
    _add(acc, SENSITIVITY_ADD[config["data_sensitivity"]])
    _add(acc, RETENTION_ADD[config["provider_retention"]])
    _add(acc, REGULATORY_ADD[config["regulatory_exposure"]])
    _add(acc, THIRD_PARTY_ADD[config["third_party_degree"]])

    # RAG access control only bites for the RAG architecture.
    if arch == "rag":
        _add(acc, RAG_ACCESS_ADD[config["rag_doc_access_control"]])

    # IP raisers.
    if config["finetune_proprietary"]:
        _add(acc, FINETUNE_IP_DELTA)
    if config["prompt_contains_ip"]:
        _add(acc, PROMPT_IP_DELTA)

    # Mitigations.
    if config["pseudonymisation"]:
        _add(acc, PSEUDONYMISATION_DELTA)
    if config["encryption_in_transit"]:
        _add(acc, ENCRYPTION_TRANSIT_DELTA)
    if config["encryption_at_rest"]:
        _add(acc, ENCRYPTION_REST_DELTA)
    if config["data_residency_controlled"]:
        _add(acc, RESIDENCY_DELTA)
    if config["human_review"]:
        _add(acc, HUMAN_REVIEW_DELTA)

    # Controlled noise so the ML model has a non-trivial mapping to learn.
    if rng is not None:
        for dim in DIMENSIONS:
            acc[dim] += rng.normal(0.0, noise_sigma)

    # Residual floor + ceiling on every label.
    return {dim: apply_floor(acc[dim], floor) for dim in DIMENSIONS}


def new_rng(seed: int = RANDOM_SEED) -> np.random.Generator:
    """Return a seeded NumPy Generator for reproducible labelling noise."""
    return np.random.default_rng(seed)
