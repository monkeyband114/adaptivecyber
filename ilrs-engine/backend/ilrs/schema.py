"""Feature schema for ILRS deployment configurations.

This module is the single source of truth for:
  * the input feature names, types and allowed values,
  * the five risk dimensions and their default aggregation weights,
  * validation and normalisation of an incoming configuration,
  * the residual-risk floor constant.

Everything downstream (data generation, model preprocessing, the scoring
service and the API) imports its field definitions from here so the schema can
never drift between layers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# --------------------------------------------------------------------------- #
# Global constants
# --------------------------------------------------------------------------- #

RANDOM_SEED = 42

# Residual-risk floor: no combination of mitigations may drive any sub-score
# (or the overall ILRS) to zero. Configurable; this is the default.
DEFAULT_FLOOR = 5.0

SCORE_MIN = 0.0
SCORE_MAX = 100.0

# The five risk dimensions (order matters: it fixes the model's output columns).
DIMENSIONS = ["DCR", "IPR", "PLR", "RCR", "TDR"]

DIMENSION_NAMES = {
    "DCR": "Data Confidentiality Risk",
    "IPR": "Intellectual Property Exposure Risk",
    "PLR": "Privacy Leakage Risk",
    "RCR": "Regulatory Compliance Risk",
    "TDR": "Third-Party Dependency Risk",
}

# Default weight profile (must sum to 1 after normalisation).
DEFAULT_WEIGHTS = {
    "DCR": 0.25,
    "IPR": 0.20,
    "PLR": 0.25,
    "RCR": 0.20,
    "TDR": 0.10,
}

# --------------------------------------------------------------------------- #
# Feature definitions
# --------------------------------------------------------------------------- #

# The four candidate deployment architectures that must be scorable.
ARCHITECTURES = ["public_llm", "private_llm", "rag", "federated"]

# Ordinal features: value -> integer rank (higher rank = more exposure, so the
# ordering is meaningful to both the labeller and an ordinal encoder).
ORDINAL_FEATURES: dict[str, list[str]] = {
    "data_sensitivity": ["public", "internal", "confidential", "regulated"],
    "third_party_degree": ["none", "single", "multiple", "federated_partners"],
    "rag_doc_access_control": ["n/a", "fine", "coarse", "none"],
}

# Nominal (unordered) categorical features: name -> allowed values.
NOMINAL_FEATURES: dict[str, list[str]] = {
    "architecture": ARCHITECTURES,
    "provider_retention": ["none", "short", "long", "unknown"],
    "regulatory_exposure": ["none", "gdpr", "gdpr_sector"],
}

# Boolean features (encoded as 0/1).
BOOLEAN_FEATURES: list[str] = [
    "pseudonymisation",
    "encryption_in_transit",
    "encryption_at_rest",
    "finetune_proprietary",
    "prompt_contains_ip",
    "data_residency_controlled",
    "human_review",
]

# Convenience groupings used by the preprocessing pipeline.
ORDINAL_COLUMNS = list(ORDINAL_FEATURES.keys())
NOMINAL_COLUMNS = list(NOMINAL_FEATURES.keys())
BOOLEAN_COLUMNS = list(BOOLEAN_FEATURES)

# Full ordered list of input feature columns.
FEATURE_COLUMNS = NOMINAL_COLUMNS + ORDINAL_COLUMNS + BOOLEAN_COLUMNS

# Sensible defaults for an "unspecified" configuration. A caller may send only a
# subset of fields; missing fields fall back to these low-to-moderate defaults.
DEFAULT_CONFIG: dict[str, Any] = {
    "architecture": "public_llm",
    "data_sensitivity": "internal",
    "third_party_degree": "single",
    "rag_doc_access_control": "n/a",
    "provider_retention": "unknown",
    "regulatory_exposure": "none",
    "pseudonymisation": False,
    "encryption_in_transit": True,
    "encryption_at_rest": True,
    "finetune_proprietary": False,
    "prompt_contains_ip": False,
    "data_residency_controlled": False,
    "human_review": False,
}


@dataclass(frozen=True)
class FieldSpec:
    """Describes one input field for documentation / API introspection."""

    name: str
    kind: str  # "nominal" | "ordinal" | "boolean"
    values: list[str] | None  # allowed values, or None for booleans
    description: str


# Human-readable field catalogue (feeds the data dictionary and the API's
# /api/health schema echo, and keeps documentation in lock-step with code).
FIELD_CATALOGUE: list[FieldSpec] = [
    FieldSpec("architecture", "nominal", ARCHITECTURES,
              "Deployment architecture being assessed."),
    FieldSpec("data_sensitivity", "ordinal", ORDINAL_FEATURES["data_sensitivity"],
              "Sensitivity class of the data the model is exposed to."),
    FieldSpec("third_party_degree", "ordinal", ORDINAL_FEATURES["third_party_degree"],
              "Degree of reliance on external providers / federation partners."),
    FieldSpec("rag_doc_access_control", "ordinal", ORDINAL_FEATURES["rag_doc_access_control"],
              "Document-level access control enforced on retrieval (RAG). "
              "'n/a' for non-RAG architectures."),
    FieldSpec("provider_retention", "nominal", NOMINAL_FEATURES["provider_retention"],
              "External provider's data-retention posture."),
    FieldSpec("regulatory_exposure", "nominal", NOMINAL_FEATURES["regulatory_exposure"],
              "Applicable data-protection / AI regulatory regime."),
    FieldSpec("pseudonymisation", "boolean", None,
              "Pseudonymisation applied to personal data before processing."),
    FieldSpec("encryption_in_transit", "boolean", None,
              "Encryption of data in transit (e.g. TLS)."),
    FieldSpec("encryption_at_rest", "boolean", None,
              "Encryption of data at rest."),
    FieldSpec("finetune_proprietary", "boolean", None,
              "Model fine-tuned on proprietary / confidential data."),
    FieldSpec("prompt_contains_ip", "boolean", None,
              "Prompts routinely contain intellectual property."),
    FieldSpec("data_residency_controlled", "boolean", None,
              "Data residency / locality is contractually controlled."),
    FieldSpec("human_review", "boolean", None,
              "Human review / oversight of outputs is in place."),
]


# --------------------------------------------------------------------------- #
# Validation / normalisation
# --------------------------------------------------------------------------- #

_TRUE = {"1", "true", "yes", "y", "on"}
_FALSE = {"0", "false", "no", "n", "off"}


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in _TRUE:
            return True
        if v in _FALSE:
            return False
    raise ValueError(f"cannot interpret {value!r} as boolean")


def normalise_config(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalise a raw configuration dict.

    Unknown keys are ignored; missing keys fall back to DEFAULT_CONFIG. Returns
    a new dict containing exactly FEATURE_COLUMNS with validated values.

    Raises ValueError on an out-of-range categorical/ordinal value.
    """
    cfg: dict[str, Any] = dict(DEFAULT_CONFIG)
    for key, value in (raw or {}).items():
        if key not in FEATURE_COLUMNS:
            continue  # ignore extras (e.g. metadata sent by the UI)
        cfg[key] = value

    # Coerce and validate each field.
    for col in NOMINAL_COLUMNS:
        val = str(cfg[col])
        if val not in NOMINAL_FEATURES[col]:
            raise ValueError(
                f"{col}={val!r} not in allowed values {NOMINAL_FEATURES[col]}")
        cfg[col] = val

    for col in ORDINAL_COLUMNS:
        val = str(cfg[col])
        if val not in ORDINAL_FEATURES[col]:
            raise ValueError(
                f"{col}={val!r} not in allowed values {ORDINAL_FEATURES[col]}")
        cfg[col] = val

    for col in BOOLEAN_COLUMNS:
        cfg[col] = _coerce_bool(cfg[col])

    return {col: cfg[col] for col in FEATURE_COLUMNS}


def normalise_weights(weights: dict[str, float] | None) -> dict[str, float]:
    """Return a weight dict over the five dimensions that sums to exactly 1.

    * None -> the default profile (already normalised here).
    * Missing dimensions default to 0.
    * Negative weights are rejected.
    * All-zero (or empty) input falls back to the default profile.
    """
    if weights is None:
        source = dict(DEFAULT_WEIGHTS)
    else:
        source = {}
        for dim in DIMENSIONS:
            w = float(weights.get(dim, 0.0))
            if w < 0:
                raise ValueError(f"weight for {dim} must be non-negative, got {w}")
            source[dim] = w

    total = sum(source.values())
    if total <= 0:
        source = dict(DEFAULT_WEIGHTS)
        total = sum(source.values())

    return {dim: source[dim] / total for dim in DIMENSIONS}
