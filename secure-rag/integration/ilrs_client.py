"""ILRS integration client: the assessment -> runtime link.

Calls the reused ilrs-engine ScoringService (imported in-process via _bridge)
to score an organisation's deployment options across the four candidate
architectures and recommend the lowest-risk one. secure-rag is the realisation
of that recommendation (a secured private RAG deployment), so the API surfaces
this via GET /recommendation.

No ILRS logic lives here — this module only calls ilrs-engine and shapes the
response. (See INTEGRATION_NOTES.md §4.)
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import config

from ._bridge import (
    ARCHITECTURES,
    DEFAULT_MODEL_PATH,
    DIMENSION_NAMES,
    ScoringService,
    normalise_config,
)


@lru_cache(maxsize=1)
def _scorer() -> ScoringService:
    """Load ilrs-engine's trained model once (read-only reuse)."""
    return ScoringService.from_path(DEFAULT_MODEL_PATH)


def _candidate_config(org_config: dict[str, Any], architecture: str) -> dict:
    """Build the per-architecture config to score.

    The org config describes the organisation's data/regulatory posture; the
    architecture field is what varies between candidates. For the 'rag'
    candidate we assert fine-grained document access control because that is
    precisely what secure-rag implements (role-filtered retrieval).
    """
    cfg = dict(org_config or {})
    cfg["architecture"] = architecture
    cfg["rag_doc_access_control"] = "fine" if architecture == "rag" else "n/a"
    return cfg


def get_architecture_recommendation(
        org_config: dict[str, Any] | None = None) -> dict:
    """Score all four architectures for one organisation and recommend.

    Returns
    -------
    dict with keys:
        org_config       the normalised org posture actually scored
        candidates       [{architecture, ilrs, subscores, breakdown}] ranked
                         ascending by ILRS (lowest risk first)
        recommended      architecture name with the lowest ILRS
        recommendation   human-readable one-liner for the UI
        dimension_names  ILRS dimension glossary (reused, not copied)
        source           provenance marker ("ilrs-engine")
    """
    org = org_config or config.ILRS_DEMO_ORG_CONFIG
    svc = _scorer()

    candidates = []
    for arch in ARCHITECTURES:
        result = svc.score(_candidate_config(org, arch))
        candidates.append({
            "architecture": arch,
            "ilrs": result["ilrs"],
            "subscores": result["subscores"],
            "weights": result["weights"],
            "breakdown": result["breakdown"],
        })
    candidates.sort(key=lambda c: c["ilrs"])

    best = candidates[0]
    # Normalise the org posture once for the response (validated echo).
    norm_org = normalise_config(_candidate_config(org, best["architecture"]))

    return {
        "org_config": norm_org,
        "candidates": candidates,
        "recommended": best["architecture"],
        "recommendation": (
            f"ILRS recommends '{best['architecture']}' (score "
            f"{best['ilrs']:.1f}/100, lowest of {len(candidates)} candidates). "
            "secure-rag realises this recommendation as a private, "
            "middleware-protected RAG deployment."),
        "dimension_names": DIMENSION_NAMES,
        "source": "ilrs-engine",
    }
