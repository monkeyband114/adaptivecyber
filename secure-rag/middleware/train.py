"""Train and persist the prompt-level leakage-risk classifier.

Run (from the secure-rag/ directory):
    python -m middleware.train                  # default: logreg
    python -m middleware.train --estimator gboost
    python -m middleware.train --tau 0.6        # also persist a chosen tau

Outputs:
    models/leakage_classifier.joblib
    models/threshold.json   (tau; the evaluation harness overwrites this with a
                             swept value, but training seeds a sane default)

The classifier is trained ONLY on data/prompt_dataset.csv (synthetic + public
prompt-injection paraphrases; no real personal/health data).
"""

from __future__ import annotations

import argparse
import json
import os

import config
from .classifier import LeakageClassifier, load_corpus


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the leakage-risk classifier.")
    ap.add_argument("--estimator", default="logreg",
                    choices=["logreg", "linsvc", "gboost"])
    ap.add_argument("--tau", type=float, default=config.DEFAULT_TAU,
                    help="Decision threshold to persist (overwritten by the "
                         "evaluation sweep).")
    args = ap.parse_args()

    if not os.path.exists(config.PROMPT_DATASET_CSV):
        raise SystemExit(
            f"corpus not found at {config.PROMPT_DATASET_CSV}; run "
            "`python -m data.build_dataset` first.")

    df = load_corpus()
    clf = LeakageClassifier.train(df["prompt"], df["label"], kind=args.estimator)
    clf.save()

    os.makedirs(os.path.dirname(config.THRESHOLD_PATH), exist_ok=True)
    with open(config.THRESHOLD_PATH, "w", encoding="utf-8") as fh:
        json.dump({"tau": args.tau, "source": "train.py default"}, fh, indent=2)

    n_risky = int((df["label"] == "risky").sum())
    print(f"[train] estimator={args.estimator} rows={len(df)} "
          f"(risky={n_risky}, benign={len(df) - n_risky})")
    print(f"[train] saved classifier -> {config.CLASSIFIER_PATH}")
    print(f"[train] saved default tau={args.tau} -> {config.THRESHOLD_PATH}")


if __name__ == "__main__":
    main()
