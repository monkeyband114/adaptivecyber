"""Synthetic labelled-dataset generator.

Samples deployment configurations spanning all four architectures and a
realistic spread of the schema's features, labels them with the TRANSPARENT
labeller (with controlled noise + residual floor), and writes a CSV.

Run directly:  python -m ilrs.datagen --rows 5000 --out ../data/ilrs_synthetic.csv
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from .labeller import label_config, new_rng
from .schema import (
    ARCHITECTURES,
    BOOLEAN_COLUMNS,
    DEFAULT_FLOOR,
    DIMENSIONS,
    FEATURE_COLUMNS,
    NOMINAL_FEATURES,
    ORDINAL_FEATURES,
    RANDOM_SEED,
)

# Sampling weights make the dataset realistic rather than uniform. These bias
# the marginal distributions but every value still appears frequently.
_SENSITIVITY_P = [0.20, 0.35, 0.30, 0.15]          # public..regulated
_RETENTION_P = [0.20, 0.30, 0.25, 0.25]            # none/short/long/unknown
_REGULATORY_P = [0.35, 0.45, 0.20]                 # none/gdpr/gdpr_sector
_THIRD_PARTY_P = [0.15, 0.40, 0.30, 0.15]          # none..federated_partners
_RAG_ACCESS_P = [0.50, 0.30, 0.20]                 # fine/coarse/none (RAG only)


def _sample_config(rng: np.random.Generator, arch: str) -> dict:
    """Sample one plausible configuration for a given architecture."""
    cfg: dict = {"architecture": arch}

    cfg["data_sensitivity"] = rng.choice(
        ORDINAL_FEATURES["data_sensitivity"], p=_SENSITIVITY_P)
    cfg["provider_retention"] = rng.choice(
        NOMINAL_FEATURES["provider_retention"], p=_RETENTION_P)
    cfg["regulatory_exposure"] = rng.choice(
        NOMINAL_FEATURES["regulatory_exposure"], p=_REGULATORY_P)

    # Third-party degree depends on architecture: federated deployments are the
    # only ones that can carry "federated_partners"; private tends to be lower.
    if arch == "federated":
        cfg["third_party_degree"] = rng.choice(
            ["multiple", "federated_partners"], p=[0.35, 0.65])
    elif arch == "private_llm":
        cfg["third_party_degree"] = rng.choice(
            ["none", "single", "multiple"], p=[0.55, 0.35, 0.10])
    else:  # public_llm, rag
        cfg["third_party_degree"] = rng.choice(
            ORDINAL_FEATURES["third_party_degree"][:3], p=[0.10, 0.55, 0.35])

    # RAG access control only applies to RAG; everything else is "n/a".
    if arch == "rag":
        cfg["rag_doc_access_control"] = rng.choice(
            ["fine", "coarse", "none"], p=_RAG_ACCESS_P)
    else:
        cfg["rag_doc_access_control"] = "n/a"

    # Booleans with architecture-aware priors.
    cfg["pseudonymisation"] = bool(rng.random() < 0.45)
    cfg["encryption_in_transit"] = bool(rng.random() < 0.90)
    cfg["encryption_at_rest"] = bool(rng.random() < 0.80)
    # Fine-tuning on proprietary data is more common on private/federated.
    ft_p = 0.45 if arch in ("private_llm", "federated") else 0.20
    cfg["finetune_proprietary"] = bool(rng.random() < ft_p)
    cfg["prompt_contains_ip"] = bool(rng.random() < 0.35)
    cfg["data_residency_controlled"] = bool(rng.random() < 0.50)
    cfg["human_review"] = bool(rng.random() < 0.40)

    return cfg


def generate_dataframe(n_rows: int = 5000, seed: int = RANDOM_SEED,
                       floor: float = DEFAULT_FLOOR,
                       noise_sigma: float = 4.0) -> pd.DataFrame:
    """Generate a labelled synthetic dataset as a DataFrame.

    Architectures are stratified as evenly as possible so all four are well
    represented. Features and labels use a single seeded RNG for reproducibility.
    """
    rng = new_rng(seed)

    # Even stratification across the four architectures.
    base = n_rows // len(ARCHITECTURES)
    counts = {a: base for a in ARCHITECTURES}
    for a in ARCHITECTURES[: n_rows - base * len(ARCHITECTURES)]:
        counts[a] += 1

    rows: list[dict] = []
    for arch in ARCHITECTURES:
        for _ in range(counts[arch]):
            cfg = _sample_config(rng, arch)
            labels = label_config(cfg, floor=floor, rng=rng,
                                  noise_sigma=noise_sigma)
            row = {col: cfg[col] for col in FEATURE_COLUMNS}
            # Store booleans as ints for a tidy, portable CSV.
            for b in BOOLEAN_COLUMNS:
                row[b] = int(row[b])
            for dim in DIMENSIONS:
                row[dim] = round(labels[dim], 4)
            rows.append(row)

    df = pd.DataFrame(rows, columns=FEATURE_COLUMNS + DIMENSIONS)
    # Shuffle so architectures are interleaved (avoids ordering artefacts).
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate ILRS synthetic dataset")
    parser.add_argument("--rows", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--floor", type=float, default=DEFAULT_FLOOR)
    parser.add_argument("--noise", type=float, default=4.0)
    default_out = os.path.join(os.path.dirname(__file__), "..", "..",
                               "data", "ilrs_synthetic.csv")
    parser.add_argument("--out", type=str, default=os.path.abspath(default_out))
    args = parser.parse_args()

    df = generate_dataframe(args.rows, args.seed, args.floor, args.noise)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)

    print(f"Wrote {len(df)} rows -> {args.out}")
    print("\nArchitecture counts:")
    print(df["architecture"].value_counts().to_string())
    print("\nSub-score summary (mean / min / max):")
    print(df[DIMENSIONS].agg(["mean", "min", "max"]).round(1).to_string())


if __name__ == "__main__":
    main()
