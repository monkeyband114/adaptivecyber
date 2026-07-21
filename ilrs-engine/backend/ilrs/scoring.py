"""Scoring service: config -> predicted sub-scores + aggregated ILRS.

This is the ONLY inference path used by the API. It loads the trained ML model
(NOT the labeller) and combines its predictions with the aggregation logic:

    raw sub-scores  = model.predict(config)
    floored         = residual floor applied
    ILRS            = sum_i w_i * R_i     (weights auto-normalised to sum 1)

Keeping this separate from labeller.py enforces the design rule that inference
relies on the *learned* mapping, never the hand-written one.
"""

from __future__ import annotations

import os

from .aggregation import aggregate
from .model import IlrsModel
from .schema import (
    DEFAULT_FLOOR,
    DIMENSION_NAMES,
    normalise_config,
    normalise_weights,
)

_HERE = os.path.dirname(__file__)
DEFAULT_MODEL_PATH = os.path.abspath(
    os.path.join(_HERE, "..", "..", "models", "ilrs_model.joblib"))


class ScoringService:
    """Stateful scorer that holds a loaded model in memory."""

    def __init__(self, model: IlrsModel, floor: float = DEFAULT_FLOOR):
        self.model = model
        self.floor = floor

    @classmethod
    def from_path(cls, path: str = DEFAULT_MODEL_PATH,
                  floor: float = DEFAULT_FLOOR) -> "ScoringService":
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"model artefact not found at {path}; run `python -m ilrs.train` "
                "first.")
        return cls(IlrsModel.load(path), floor=floor)

    def score(self, raw_config: dict, weights: dict | None = None,
              floor: float | None = None) -> dict:
        """Score one configuration.

        Returns a dict:
            config     the normalised configuration used
            subscores  floored sub-scores {dim: value}
            weights    normalised weights actually applied
            ilrs       overall score
            breakdown  per-dimension explainability rows
        """
        cfg = normalise_config(raw_config)
        use_floor = self.floor if floor is None else floor

        # 1) LEARNED mapping — the model predicts raw sub-scores.
        raw_subscores = self.model.predict_one(cfg)

        # 2) Aggregate: floor + normalise weights + weighted sum + breakdown.
        result = aggregate(raw_subscores, weights=weights, floor=use_floor)

        return {
            "config": cfg,
            "subscores": result["subscores"],
            "subscore_names": DIMENSION_NAMES,
            "weights": result["weights"],
            "ilrs": result["ilrs"],
            "floor": use_floor,
            "breakdown": result["breakdown"],
        }

    def default_weights(self) -> dict:
        return normalise_weights(None)
