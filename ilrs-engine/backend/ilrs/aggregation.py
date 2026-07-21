"""Aggregation logic: residual floor + weighted sum.

Pure functions, no ML and no I/O, so this is trivially unit-testable and is the
mathematical heart of the ILRS:

    ILRS = sum_i ( w_i * R_i )     for i in {DCR, IPR, PLR, RCR, TDR}

with weights w_i normalised to sum to 1, and every sub-score (and therefore the
overall score) held at or above a configurable non-zero residual floor.
"""

from __future__ import annotations

from .schema import (
    DEFAULT_FLOOR,
    DIMENSIONS,
    DIMENSION_NAMES,
    SCORE_MAX,
    SCORE_MIN,
    normalise_weights,
)


def apply_floor(value: float, floor: float = DEFAULT_FLOOR) -> float:
    """Clamp a single score into [floor, SCORE_MAX].

    Enforces the residual-risk floor: no mitigation combination can push a
    score below `floor`, and scores never exceed 100.
    """
    return float(min(SCORE_MAX, max(floor, value)))


def floor_subscores(subscores: dict[str, float],
                    floor: float = DEFAULT_FLOOR) -> dict[str, float]:
    """Apply the residual floor (and 100 ceiling) to all five sub-scores."""
    return {dim: apply_floor(subscores[dim], floor) for dim in DIMENSIONS}


def aggregate(subscores: dict[str, float],
              weights: dict[str, float] | None = None,
              floor: float = DEFAULT_FLOOR) -> dict:
    """Aggregate five sub-scores into an overall ILRS with a breakdown.

    Parameters
    ----------
    subscores : dict
        Raw predicted sub-scores keyed by dimension (DCR, IPR, PLR, RCR, TDR).
    weights : dict | None
        Weight per dimension. Auto-normalised to sum to 1; None uses defaults.
    floor : float
        Residual-risk floor applied to every sub-score and the overall score.

    Returns
    -------
    dict with keys:
        subscores      floored sub-scores {dim: value}
        weights        normalised weights {dim: w} (sum to 1)
        ilrs           overall score in [floor, 100]
        breakdown      per-dimension detail for explainability
    """
    norm_weights = normalise_weights(weights)
    floored = floor_subscores(subscores, floor)

    # ILRS = sum_i w_i * R_i. Since each R_i >= floor and sum(w_i) == 1, the
    # weighted sum is itself >= floor; apply_floor guards against rounding.
    overall = sum(norm_weights[dim] * floored[dim] for dim in DIMENSIONS)
    overall = apply_floor(overall, floor)

    breakdown = []
    for dim in DIMENSIONS:
        contribution = norm_weights[dim] * floored[dim]
        breakdown.append({
            "dimension": dim,
            "name": DIMENSION_NAMES[dim],
            "subscore": round(floored[dim], 2),
            # Weights are NOT rounded: rounding would let the reported profile
            # drift off sum-to-1 (e.g. 0.1667*3 + 0.5 = 1.0001). Formatting for
            # display is the presentation layer's job.
            "weight": norm_weights[dim],
            "weighted_contribution": round(contribution, 2),
            # Share of the final ILRS attributable to this dimension (%).
            "contribution_pct": round(100.0 * contribution / overall, 1)
            if overall > 0 else 0.0,
        })

    return {
        "subscores": {dim: round(floored[dim], 2) for dim in DIMENSIONS},
        # Full precision: the profile must satisfy sum(w) == 1 exactly.
        "weights": dict(norm_weights),
        "ilrs": round(overall, 2),
        "breakdown": breakdown,
    }


__all__ = [
    "apply_floor",
    "floor_subscores",
    "aggregate",
    "SCORE_MIN",
    "SCORE_MAX",
]
