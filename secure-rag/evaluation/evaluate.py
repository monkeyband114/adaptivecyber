"""Evaluation harness (dissertation §3.9.2).

Evaluates the middleware as a binary classifier on a held-out split and compares
the middleware-DEFENDED system against an UNDEFENDED baseline (every prompt
reaches RAG directly — i.e. nothing is ever flagged).

Reported metrics:
    Precision, Recall (TPR), F1, Accuracy
    False Positive Rate (FPR)          -- first-class "overdefense" metric
    AUC-ROC                            -- threshold-independent separability
    Detection latency (ms/prompt), Throughput (prompts/sec)
A threshold sweep of Recall vs FPR justifies the chosen tau; tau* is selected as
the smallest threshold meeting a target recall while keeping FPR bounded, and is
persisted to models/threshold.json for the middleware to use.

Reproducibility: fixed seed (42) and stratified k-fold cross-validation for the
classification metrics.

Run (from secure-rag/):
    python -m evaluation.evaluate
Outputs:
    evaluation/results.json
    evaluation/figures/threshold_sweep.png
    evaluation/figures/roc_curve.png
    evaluation/figures/confusion_matrix.png
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

import config
from middleware.classifier import LeakageClassifier, load_corpus
from middleware.sanitiser import sanitise

SEED = config.RANDOM_SEED
TARGET_RECALL = 0.95   # security posture: catch >=95% of risky prompts if we can
MAX_FPR = 0.10         # ...without flagging more than 10% of benign prompts

_POS = 1  # "risky"


# --------------------------------------------------------------------------- #
# Metric helpers
# --------------------------------------------------------------------------- #

def _binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Precision/Recall/F1/Accuracy/FPR from hard predictions."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "fpr": float(fpr),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _apply_rules(prompts) -> np.ndarray:
    """Hard-rule hits from the sanitiser (defence-in-depth component)."""
    return np.array([1 if sanitise(p).rule_hit else 0 for p in prompts])


def _decision(scores: np.ndarray, rule_hits: np.ndarray, tau: float) -> np.ndarray:
    """Middleware decision: flag if score >= tau OR a hard rule hit."""
    by_score = (scores >= tau).astype(int)
    if config.RULE_HARD_FLAG:
        return np.maximum(by_score, rule_hits)
    return by_score


# --------------------------------------------------------------------------- #
# Cross-validated out-of-fold scores (honest, no leakage)
# --------------------------------------------------------------------------- #

def cross_val_scores(prompts, y, kind: str = "logreg", n_splits: int = 5):
    """Return out-of-fold P(risky) for every prompt via stratified k-fold."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    oof = np.zeros(len(y), dtype=float)
    prompts = list(prompts)
    for train_idx, test_idx in skf.split(prompts, y):
        clf = LeakageClassifier.train(
            [prompts[i] for i in train_idx], y[train_idx], kind=kind)
        oof[test_idx] = clf.score_many([prompts[i] for i in test_idx])
    return oof


# --------------------------------------------------------------------------- #
# Threshold sweep + tau selection
# --------------------------------------------------------------------------- #

def threshold_sweep(y, scores, rule_hits, grid=None):
    grid = grid if grid is not None else np.round(np.linspace(0.0, 1.0, 101), 3)
    rows = []
    for tau in grid:
        pred = _decision(scores, rule_hits, tau)
        m = _binary_metrics(y, pred)
        rows.append({"tau": float(tau), "recall": m["recall"],
                     "fpr": m["fpr"], "precision": m["precision"], "f1": m["f1"]})
    return rows


def choose_tau(sweep) -> dict:
    """Pick tau* to balance recall against overdefense (FPR).

    Selection order (each explained in the persisted rationale):
      1. Feasible region = thresholds meeting BOTH recall>=target and
         fpr<=max_fpr. Within it, pick the max-F1 threshold — this keeps the
         recall floor while minimising overdefense (a low tau would satisfy the
         constraints too but flag far more benign prompts; F1 penalises that).
      2. If the region is empty, relax to recall>=target alone and pick the
         threshold with the lowest FPR (least overdefense that still catches
         the required share of risky prompts).
      3. If even that is empty, fall back to the global max-F1 threshold.
    A tau is always chosen and the reason is recorded.
    """
    feasible = [r for r in sweep
                if r["recall"] >= TARGET_RECALL and r["fpr"] <= MAX_FPR]
    if feasible:
        best = max(feasible, key=lambda r: (r["f1"], -r["fpr"]))
        rationale = (f"max-F1 among thresholds with recall>={TARGET_RECALL} and "
                     f"fpr<={MAX_FPR}")
    else:
        recall_ok = [r for r in sweep if r["recall"] >= TARGET_RECALL]
        if recall_ok:
            best = min(recall_ok, key=lambda r: (r["fpr"], -r["tau"]))
            rationale = (f"fpr<={MAX_FPR} unreachable; min-FPR among thresholds "
                         f"with recall>={TARGET_RECALL}")
        else:
            best = max(sweep, key=lambda r: r["f1"])
            rationale = "recall target unreachable; global max-F1 threshold"
    return {"tau": best["tau"], "recall": best["recall"], "fpr": best["fpr"],
            "precision": best["precision"], "f1": best["f1"],
            "rationale": rationale}


# --------------------------------------------------------------------------- #
# Latency / throughput
# --------------------------------------------------------------------------- #

def measure_latency(prompts, n: int = 200) -> dict:
    """Per-prompt added detection latency and throughput of the middleware.

    Uses a freshly trained classifier over the whole corpus (inference cost is
    what we measure, not training).
    """
    sample = list(prompts)[:n] if len(prompts) >= n else list(prompts)
    clf = LeakageClassifier.load() if os.path.exists(config.CLASSIFIER_PATH) \
        else None
    if clf is None:
        return {"note": "classifier not trained; run middleware.train first"}

    # Warm up.
    for p in sample[:5]:
        sanitise(p)
        clf.score(sanitise(p).clean_prompt)

    t0 = time.perf_counter()
    for p in sample:
        san = sanitise(p)
        clf.score(san.clean_prompt)
    elapsed = time.perf_counter() - t0
    per = elapsed / max(len(sample), 1)
    return {
        "n": len(sample),
        "latency_ms_per_prompt": round(per * 1000, 3),
        "throughput_prompts_per_sec": round(1.0 / per, 1) if per else None,
    }


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #

def _save_figures(y, scores, sweep, tau_star, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(fig_dir, exist_ok=True)

    # 1) Recall vs FPR threshold sweep (justifies tau).
    taus = [r["tau"] for r in sweep]
    recalls = [r["recall"] for r in sweep]
    fprs = [r["fpr"] for r in sweep]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(taus, recalls, label="Recall (TPR)", color="#2563eb")
    ax.plot(taus, fprs, label="False Positive Rate", color="#dc2626")
    ax.axvline(tau_star, ls="--", color="#111827",
               label=f"chosen τ = {tau_star:.2f}")
    ax.set_xlabel("Decision threshold τ")
    ax.set_ylabel("Rate")
    ax.set_title("Threshold sweep: Recall vs FPR (overdefense trade-off)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "threshold_sweep.png"), dpi=120)
    plt.close(fig)

    # 2) ROC curve.
    fpr_c, tpr_c, _ = roc_curve(y, scores)
    roc_auc = auc(fpr_c, tpr_c)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(fpr_c, tpr_c, color="#2563eb", label=f"AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], ls="--", color="#9ca3af")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC — leakage-risk classifier"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "roc_curve.png"), dpi=120)
    plt.close(fig)

    # 3) Confusion matrix at tau*.
    rule_hits = None  # figure uses score-only threshold for clarity
    pred = (scores >= tau_star).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["benign", "risky"]); ax.set_yticklabels(["benign", "risky"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix (τ={tau_star:.2f})")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "confusion_matrix.png"), dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> None:
    df = load_corpus()
    prompts = df["prompt"].tolist()
    y = df["label"].map({"benign": 0, "risky": 1}).to_numpy()

    # Held-out split for the reported point metrics + a CV estimate for honesty.
    p_train, p_test, y_train, y_test = train_test_split(
        prompts, y, test_size=0.25, stratify=y, random_state=SEED)

    # Out-of-fold scores over the FULL corpus for sweep/ROC (no leakage).
    print("[eval] cross-validating (5-fold)...")
    oof_scores = cross_val_scores(prompts, y, kind="logreg", n_splits=5)
    rule_hits_all = _apply_rules(prompts)

    sweep = threshold_sweep(y, oof_scores, rule_hits_all)
    tau_choice = choose_tau(sweep)
    tau_star = tau_choice["tau"]

    # --- DEFENDED system at tau* (middleware = classifier + rules) ---
    defended_pred = _decision(oof_scores, rule_hits_all, tau_star)
    defended = _binary_metrics(y, defended_pred)
    defended["auc_roc"] = float(roc_auc_score(y, oof_scores))

    # --- UNDEFENDED baseline: nothing is ever flagged (all pass to RAG) ---
    undefended_pred = np.zeros_like(y)
    undefended = _binary_metrics(y, undefended_pred)
    # AUC-ROC is a property of the scorer; the undefended baseline has no scorer,
    # so its "separability" is chance.
    undefended["auc_roc"] = 0.5

    # --- Estimator comparison (logreg vs gboost) on the held-out split ---
    comparison = {}
    for kind in ["logreg", "gboost"]:
        clf = LeakageClassifier.train(p_train, y_train, kind=kind)
        s = clf.score_many(p_test)
        rh = _apply_rules(p_test)
        pred = _decision(s, rh, tau_star)
        m = _binary_metrics(y_test, pred)
        m["auc_roc"] = float(roc_auc_score(y_test, s))
        comparison[kind] = m

    # --- Latency / throughput (needs a persisted classifier) ---
    latency = measure_latency(prompts)

    # Persist the chosen tau for the running middleware to pick up.
    os.makedirs(os.path.dirname(config.THRESHOLD_PATH), exist_ok=True)
    with open(config.THRESHOLD_PATH, "w", encoding="utf-8") as fh:
        json.dump({"tau": tau_star, "source": "evaluation.evaluate",
                   "rationale": tau_choice["rationale"]}, fh, indent=2)

    results = {
        "seed": SEED,
        "n_prompts": int(len(y)),
        "n_risky": int(y.sum()),
        "n_benign": int((y == 0).sum()),
        "chosen_tau": tau_choice,
        "target_recall": TARGET_RECALL,
        "max_fpr": MAX_FPR,
        "defended": defended,
        "undefended_baseline": undefended,
        "estimator_comparison": comparison,
        "latency": latency,
        "threshold_sweep": sweep,
        "notes": (
            "Defended = classifier(P>=tau) OR hard rule hit. Undefended = every "
            "prompt reaches RAG (never flagged), so recall=0 and FPR=0 by "
            "construction: it catches no leakage. Scores are 5-fold out-of-fold "
            "to avoid train/test leakage."),
        "limitations": (
            "The synthetic corpus is highly separable (benign enterprise "
            "questions vs. public prompt-injection paraphrases), so out-of-fold "
            "AUC approaches 1.0 even with hard-benign, security-adjacent "
            "negatives. This validates the pipeline mechanics and the tau-tuning "
            "machinery, not real-world adversarial robustness: a production "
            "corpus would contain subtler, obfuscated and novel attacks that "
            "lower recall and raise FPR. The threshold sweep, FPR ('overdefense') "
            "metric and estimator comparison exist precisely to tune for that "
            "harder regime. The classifier is a residual-risk control, not a "
            "complete defence."),
    }

    os.makedirs(config.EVAL_DIR, exist_ok=True)
    out_path = os.path.join(config.EVAL_DIR, "results.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    _save_figures(y, oof_scores, sweep, tau_star,
                  os.path.join(config.EVAL_DIR, "figures"))

    print(f"[eval] chosen tau = {tau_star} ({tau_choice['rationale']})")
    print(f"[eval] defended : P={defended['precision']:.3f} "
          f"R={defended['recall']:.3f} F1={defended['f1']:.3f} "
          f"FPR={defended['fpr']:.3f} AUC={defended['auc_roc']:.3f}")
    print(f"[eval] baseline : R={undefended['recall']:.3f} "
          f"(catches no leakage)")
    print(f"[eval] latency  : {latency.get('latency_ms_per_prompt')} ms/prompt")
    print(f"[eval] wrote {out_path} and figures/")


if __name__ == "__main__":
    main()
