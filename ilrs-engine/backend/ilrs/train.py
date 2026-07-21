"""Train the ILRS regressor on the synthetic CSV and persist the artefact.

Run:  python -m ilrs.train --data ../data/ilrs_synthetic.csv \
                           --out ../../models/ilrs_model.joblib
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from .model import DEFAULT_ESTIMATOR, ESTIMATORS, IlrsModel
from .schema import DIMENSIONS, FEATURE_COLUMNS, RANDOM_SEED

_HERE = os.path.dirname(__file__)
DEFAULT_DATA = os.path.abspath(os.path.join(_HERE, "..", "..", "data",
                                            "ilrs_synthetic.csv"))
DEFAULT_MODEL = os.path.abspath(os.path.join(_HERE, "..", "..", "models",
                                             "ilrs_model.joblib"))


def _holdout_report(model: IlrsModel, X: pd.DataFrame, y: pd.DataFrame,
                    seed: int) -> None:
    """Quick train/test split sanity report (full CV lives in evaluate.py)."""
    from sklearn.model_selection import train_test_split

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2,
                                          random_state=seed)
    m = IlrsModel(estimator_name=model.estimator_name).fit(Xtr, ytr)
    pred = m.predict(Xte)
    mae = np.mean(np.abs(pred - yte.to_numpy()), axis=0)
    print("\nHold-out MAE per dimension (informational):")
    for i, dim in enumerate(DIMENSIONS):
        print(f"  {dim}: {mae[i]:.2f}")
    print(f"  overall: {mae.mean():.2f}")


def train(data_path: str = DEFAULT_DATA, out_path: str = DEFAULT_MODEL,
          estimator: str = DEFAULT_ESTIMATOR, seed: int = RANDOM_SEED,
          report: bool = True) -> IlrsModel:
    df = pd.read_csv(data_path)
    X = df[FEATURE_COLUMNS]
    y = df[DIMENSIONS]

    if report:
        _holdout_report(IlrsModel(estimator_name=estimator), X, y, seed)

    # Final model is fitted on ALL data before persisting.
    model = IlrsModel(estimator_name=estimator).fit(X, y)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    model.save(out_path)
    print(f"\nTrained {estimator} on {len(df)} rows -> {out_path}")
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ILRS regressor")
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--out", default=DEFAULT_MODEL)
    parser.add_argument("--estimator", default=DEFAULT_ESTIMATOR,
                        choices=list(ESTIMATORS))
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--no-report", action="store_true")
    args = parser.parse_args()
    train(args.data, args.out, args.estimator, args.seed,
          report=not args.no_report)


if __name__ == "__main__":
    main()
