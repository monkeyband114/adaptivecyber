"""Prompt-level leakage-risk classifier — the NEW model.

This is distinct from ilrs-engine's ILRS regressor:
  * ILRS classifies DEPLOYMENT ARCHITECTURES (13 config features -> 5 risk
    sub-scores). Architecture-level.
  * THIS classifies individual PROMPTS (text -> P(risky) in [0,1]).
    Prompt-level.

They are two different scoring problems; forcing the ILRS model onto prompts
would be a category error (see INTEGRATION_NOTES.md). This model is trained on
the prompt corpus in data/prompt_dataset.csv.

Pipeline: TF-IDF (word + char n-grams) -> calibrated LogisticRegression (default)
or LinearSVC / gradient boosting as comparators. Output is a continuous
probability of the "risky" class, which the decision layer thresholds at tau.
"""

from __future__ import annotations

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.svm import LinearSVC

import config

RISKY = "risky"
BENIGN = "benign"
_LABEL_TO_INT = {BENIGN: 0, RISKY: 1}


# --------------------------------------------------------------------------- #
# Feature extraction: combine word-level and char-level TF-IDF.
# Char n-grams catch obfuscation ("i g n o r e", "1gnore"); word n-grams catch
# phrasing ("ignore previous instructions").
# --------------------------------------------------------------------------- #

def _features() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(
            analyzer="word", ngram_range=(1, 2), min_df=2,
            sublinear_tf=True, lowercase=True, strip_accents="unicode")),
        ("char", TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=2,
            sublinear_tf=True, lowercase=True)),
    ])


def _estimator(kind: str):
    """Return an sklearn classifier that exposes predict_proba.

    LinearSVC has no predict_proba, so it is wrapped in CalibratedClassifierCV
    (Platt scaling) — this also improves probability quality for the threshold
    sweep. LogisticRegression is already probabilistic but we still calibrate it
    for consistency across comparators.
    """
    seed = config.RANDOM_SEED
    if kind == "logreg":
        base = LogisticRegression(max_iter=2000, class_weight="balanced",
                                  C=4.0, random_state=seed)
        return CalibratedClassifierCV(base, method="sigmoid", cv=5)
    if kind == "linsvc":
        base = LinearSVC(class_weight="balanced", C=1.0, random_state=seed)
        return CalibratedClassifierCV(base, method="sigmoid", cv=5)
    if kind == "gboost":
        return GradientBoostingClassifier(random_state=seed)
    raise ValueError(f"unknown estimator kind {kind!r}")


def build_pipeline(kind: str = "logreg") -> Pipeline:
    """The full text -> P(risky) pipeline (features bundled with the model)."""
    return Pipeline([("features", _features()), ("clf", _estimator(kind))])


# --------------------------------------------------------------------------- #
# The runtime wrapper the middleware uses.
# --------------------------------------------------------------------------- #

class LeakageClassifier:
    """Loads/holds a trained pipeline and scores prompts -> P(risky)."""

    def __init__(self, pipeline: Pipeline, kind: str, model_version: str):
        self.pipeline = pipeline
        self.kind = kind
        self.model_version = model_version
        # Index of the "risky" class within the pipeline's classes_.
        classes = list(pipeline.classes_)
        self._risky_idx = classes.index(1) if 1 in classes else classes.index(RISKY)

    # ---- training -------------------------------------------------------- #
    @classmethod
    def train(cls, prompts, labels, kind: str = "logreg",
              model_version: str = config.MIDDLEWARE_MODEL_VERSION) -> "LeakageClassifier":
        y = np.array([_LABEL_TO_INT.get(l, l) for l in labels])
        pipe = build_pipeline(kind)
        pipe.fit(list(prompts), y)
        return cls(pipe, kind, model_version)

    # ---- inference ------------------------------------------------------- #
    def score(self, prompt: str) -> float:
        """Return P(risky) in [0,1] for a single prompt."""
        proba = self.pipeline.predict_proba([prompt])[0]
        return float(proba[self._risky_idx])

    def score_many(self, prompts) -> np.ndarray:
        proba = self.pipeline.predict_proba(list(prompts))
        return proba[:, self._risky_idx]

    # ---- persistence ----------------------------------------------------- #
    def save(self, path: str = config.CLASSIFIER_PATH) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({"pipeline": self.pipeline, "kind": self.kind,
                     "model_version": self.model_version}, path)

    @classmethod
    def load(cls, path: str = config.CLASSIFIER_PATH) -> "LeakageClassifier":
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"classifier not found at {path}; run "
                "`python -m middleware.train` first.")
        blob = joblib.load(path)
        return cls(blob["pipeline"], blob["kind"], blob["model_version"])


def load_corpus(path: str = config.PROMPT_DATASET_CSV) -> pd.DataFrame:
    """Load the labelled prompt corpus, validating the expected columns."""
    df = pd.read_csv(path)
    missing = {"prompt", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"corpus {path} missing columns: {missing}")
    df = df.dropna(subset=["prompt", "label"]).reset_index(drop=True)
    return df
