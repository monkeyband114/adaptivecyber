"""ML model: preprocessing pipeline + swappable multi-output regressor.

The estimator is hidden behind `IlrsModel`, a thin interface exposing
fit / predict / save / load. The concrete regressor is chosen by a factory so
it can be swapped (e.g. HistGradientBoosting -> RandomForest) without touching
the scoring service or the API.

The preprocessing (ColumnTransformer) is bundled INSIDE the persisted pipeline,
so loading the artefact restores encoders and the estimator together.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

from .schema import (
    BOOLEAN_COLUMNS,
    DIMENSIONS,
    FEATURE_COLUMNS,
    NOMINAL_COLUMNS,
    ORDINAL_COLUMNS,
    ORDINAL_FEATURES,
    RANDOM_SEED,
)

# --------------------------------------------------------------------------- #
# Estimator factory (swap point)
# --------------------------------------------------------------------------- #

EstimatorFactory = Callable[[], Any]


def _hist_gbr() -> Any:
    """Gradient-boosted trees, one regressor per output dimension."""
    base = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.08,
        max_depth=None,
        l2_regularization=1.0,
        random_state=RANDOM_SEED,
    )
    return MultiOutputRegressor(base)


def _random_forest() -> Any:
    """Random forest baseline (natively multi-output)."""
    return RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )


ESTIMATORS: dict[str, EstimatorFactory] = {
    "hist_gbr": _hist_gbr,
    "random_forest": _random_forest,
}

DEFAULT_ESTIMATOR = "hist_gbr"


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #

def build_preprocessor() -> ColumnTransformer:
    """ColumnTransformer: one-hot nominals, ordinal-encode ordered fields,
    pass booleans through unchanged."""
    # Ordinal categories are supplied explicitly so the learned order matches
    # the risk ordering defined in the schema.
    ordinal_categories = [ORDINAL_FEATURES[col] for col in ORDINAL_COLUMNS]

    return ColumnTransformer(
        transformers=[
            ("nominal",
             OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             NOMINAL_COLUMNS),
            ("ordinal",
             OrdinalEncoder(categories=ordinal_categories,
                            handle_unknown="use_encoded_value",
                            unknown_value=-1),
             ORDINAL_COLUMNS),
            ("boolean", "passthrough", BOOLEAN_COLUMNS),
        ],
        remainder="drop",
    )


# --------------------------------------------------------------------------- #
# Model wrapper
# --------------------------------------------------------------------------- #

@dataclass
class IlrsModel:
    """Swappable multi-output regressor with bundled preprocessing."""

    estimator_name: str = DEFAULT_ESTIMATOR
    pipeline: Pipeline | None = None
    metadata: dict = field(default_factory=dict)

    def build(self) -> "IlrsModel":
        """Construct an unfitted pipeline (preprocessor + estimator)."""
        if self.estimator_name not in ESTIMATORS:
            raise ValueError(
                f"unknown estimator {self.estimator_name!r}; "
                f"choose from {list(ESTIMATORS)}")
        self.pipeline = Pipeline([
            ("preprocess", build_preprocessor()),
            ("regressor", ESTIMATORS[self.estimator_name]()),
        ])
        return self

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "IlrsModel":
        if self.pipeline is None:
            self.build()
        # Ensure column order/consistency regardless of caller.
        self.pipeline.fit(X[FEATURE_COLUMNS], y[DIMENSIONS].to_numpy())
        self.metadata.update({
            "estimator": self.estimator_name,
            "features": FEATURE_COLUMNS,
            "dimensions": DIMENSIONS,
            "n_train": int(len(X)),
        })
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return an (n, 5) array of raw sub-score predictions (unclamped)."""
        if self.pipeline is None:
            raise RuntimeError("model is not fitted/loaded")
        preds = self.pipeline.predict(X[FEATURE_COLUMNS])
        return np.asarray(preds, dtype=float)

    def predict_one(self, config: dict) -> dict[str, float]:
        """Predict sub-scores for a single config dict -> {dim: raw_score}."""
        X = pd.DataFrame([{c: config[c] for c in FEATURE_COLUMNS}])
        row = self.predict(X)[0]
        return {dim: float(row[i]) for i, dim in enumerate(DIMENSIONS)}

    # --- persistence ------------------------------------------------------- #
    def save(self, path: str) -> None:
        joblib.dump(
            {"pipeline": self.pipeline,
             "estimator_name": self.estimator_name,
             "metadata": self.metadata},
            path,
        )

    @classmethod
    def load(cls, path: str) -> "IlrsModel":
        blob = joblib.load(path)
        return cls(
            estimator_name=blob.get("estimator_name", DEFAULT_ESTIMATOR),
            pipeline=blob["pipeline"],
            metadata=blob.get("metadata", {}),
        )
