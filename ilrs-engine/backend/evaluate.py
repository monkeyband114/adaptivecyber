"""Standalone evaluation of the ILRS regressor with 5-fold cross-validation.

Reports MAE, RMSE and R2 per sub-score and overall (macro-averaged across the
five dimensions), and writes a results table to data/evaluation_results.csv and
data/evaluation_results.md.

Metric formulas (n = number of samples in the fold's test set):
    MAE  = (1/n) * sum_i |y_i - yhat_i|
    RMSE = sqrt( (1/n) * sum_i (y_i - yhat_i)^2 )
    R2   = 1 - sum_i (y_i - yhat_i)^2 / sum_i (y_i - ybar)^2
           where ybar is the mean of the true values in that test set.

Run:  python evaluate.py [--data ...] [--folds 5] [--estimator hist_gbr]
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from ilrs.model import DEFAULT_ESTIMATOR, ESTIMATORS, IlrsModel
from ilrs.schema import DIMENSIONS, FEATURE_COLUMNS, RANDOM_SEED

_HERE = os.path.dirname(__file__)
DEFAULT_DATA = os.path.abspath(os.path.join(_HERE, "..", "data",
                                            "ilrs_synthetic.csv"))
OUT_CSV = os.path.abspath(os.path.join(_HERE, "..", "data",
                                       "evaluation_results.csv"))
OUT_MD = os.path.abspath(os.path.join(_HERE, "..", "data",
                                      "evaluation_results.md"))


# --- metric primitives (explicit, matching the formulas above) ------------- #

def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    # MAE = (1/n) * sum |y - yhat|
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    # RMSE = sqrt( (1/n) * sum (y - yhat)^2 )
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    # R2 = 1 - SS_res / SS_tot,  SS_tot relative to the mean of y_true.
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def cross_validate(data_path: str = DEFAULT_DATA, folds: int = 5,
                   estimator: str = DEFAULT_ESTIMATOR,
                   seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Run k-fold CV and return a tidy metrics DataFrame."""
    df = pd.read_csv(data_path)
    X = df[FEATURE_COLUMNS].reset_index(drop=True)
    y = df[DIMENSIONS].reset_index(drop=True)

    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)

    # Accumulate per-dimension metrics across folds.
    per_dim = {dim: {"MAE": [], "RMSE": [], "R2": []} for dim in DIMENSIONS}
    overall = {"MAE": [], "RMSE": [], "R2": []}

    for fold, (tr, te) in enumerate(kf.split(X), start=1):
        model = IlrsModel(estimator_name=estimator).fit(
            X.iloc[tr], y.iloc[tr])
        pred = model.predict(X.iloc[te])
        true = y.iloc[te].to_numpy()

        for j, dim in enumerate(DIMENSIONS):
            per_dim[dim]["MAE"].append(mae(true[:, j], pred[:, j]))
            per_dim[dim]["RMSE"].append(rmse(true[:, j], pred[:, j]))
            per_dim[dim]["R2"].append(r2(true[:, j], pred[:, j]))

        # Overall = macro-average across dimensions (flattened for MAE/RMSE,
        # per-dimension mean for R2 to avoid mixing scales).
        overall["MAE"].append(mae(true.ravel(), pred.ravel()))
        overall["RMSE"].append(rmse(true.ravel(), pred.ravel()))
        overall["R2"].append(np.mean(
            [r2(true[:, j], pred[:, j]) for j in range(len(DIMENSIONS))]))
        print(f"fold {fold}/{folds} done  "
              f"(MAE={overall['MAE'][-1]:.3f}, R2={overall['R2'][-1]:.3f})")

    rows = []
    for dim in DIMENSIONS:
        rows.append({
            "target": dim,
            "MAE": np.mean(per_dim[dim]["MAE"]),
            "RMSE": np.mean(per_dim[dim]["RMSE"]),
            "R2": np.mean(per_dim[dim]["R2"]),
        })
    rows.append({
        "target": "OVERALL",
        "MAE": np.mean(overall["MAE"]),
        "RMSE": np.mean(overall["RMSE"]),
        "R2": np.mean(overall["R2"]),
    })
    out = pd.DataFrame(rows)
    out[["MAE", "RMSE", "R2"]] = out[["MAE", "RMSE", "R2"]].round(3)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ILRS regressor (k-fold)")
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--estimator", default=DEFAULT_ESTIMATOR,
                        choices=list(ESTIMATORS))
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    results = cross_validate(args.data, args.folds, args.estimator, args.seed)

    print(f"\n{args.folds}-fold cross-validation ({args.estimator}):\n")
    print(results.to_string(index=False))

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    results.to_csv(OUT_CSV, index=False)
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write(f"# ILRS evaluation — {args.folds}-fold CV "
                 f"({args.estimator})\n\n")
        fh.write("MAE = (1/n)Σ|yᵢ−ŷᵢ|  ·  "
                 "RMSE = √((1/n)Σ(yᵢ−ŷᵢ)²)  ·  "
                 "R² = 1 − Σ(yᵢ−ŷᵢ)²/Σ(yᵢ−ȳ)²\n\n")
        fh.write(results.to_markdown(index=False))
        fh.write("\n")
    print(f"\nWrote {OUT_CSV}\n      {OUT_MD}")


if __name__ == "__main__":
    main()
