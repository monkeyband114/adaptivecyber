"""Integration with ilrs-engine (the reuse contract).

Verifies the adapter really calls ilrs-engine's trained model and that no ILRS
scoring logic has been duplicated into secure-rag.
"""

from __future__ import annotations

import os

import pytest


def test_bridge_imports_real_ilrs_package():
    from integration import _bridge
    # The bridge must expose ilrs-engine's own symbols, imported in-process.
    assert hasattr(_bridge, "ScoringService")
    assert _bridge.ScoringService.__module__.startswith("ilrs")


def test_recommendation_uses_ilrs_model():
    ilrs_model = "c:/Users/gadoc/OneDrive/Desktop/web_dev/WEBPROJECTS/adaptivecyber/ilrs-engine/models/ilrs_model.joblib"
    if not os.path.exists(ilrs_model):
        pytest.skip("ilrs_model.joblib not present; run ilrs-engine train first")
    from integration import get_architecture_recommendation
    rec = get_architecture_recommendation()
    assert rec["source"] == "ilrs-engine"
    assert len(rec["candidates"]) == 4
    # Candidates ranked ascending by ILRS (lowest risk first).
    scores = [c["ilrs"] for c in rec["candidates"]]
    assert scores == sorted(scores)
    # Each candidate carries the five ILRS sub-scores (reused schema).
    assert set(rec["candidates"][0]["subscores"]) == {"DCR", "IPR", "PLR", "RCR", "TDR"}


def test_no_ilrs_logic_duplicated_in_secure_rag():
    """secure-rag must not re-implement ILRS aggregation/labelling. Grep guard."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    banned = ["def aggregate(", "def apply_floor(", "DEFAULT_WEIGHTS", "labeller"]
    offenders = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames
                       if d not in {".venv", "node_modules", "__pycache__",
                                    ".pytest_cache", "frontend"}]
        # The integration package legitimately references ilrs; skip it.
        if os.path.basename(dirpath) == "integration":
            continue
        for fn in filenames:
            if not fn.endswith(".py"):
                continue
            path = os.path.join(dirpath, fn)
            with open(path, encoding="utf-8") as fh:
                text = fh.read()
            for token in banned:
                if token in text and fn != "test_integration.py":
                    offenders.append((path, token))
    assert not offenders, f"ILRS logic appears duplicated: {offenders}"
