"""Central configuration for secure-rag.

Every tunable lives here (or is overridable via environment variable) so the
prototype is reproducible and auditable: model names, the decision threshold
tau, retrieval k, paths, rate limits, and the bridge to ilrs-engine.

Nothing in this file imports heavy libraries; it is safe to import anywhere.
"""

from __future__ import annotations

import json
import os

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

SECURE_RAG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SECURE_RAG_DIR)

# The ONLY reference to ilrs-engine's location. integration/_bridge.py uses it.
ILRS_BACKEND_DIR = os.environ.get(
    "ILRS_BACKEND_DIR", os.path.join(REPO_ROOT, "ilrs-engine", "backend"))

DATA_DIR = os.path.join(SECURE_RAG_DIR, "data")
DOCS_DIR = os.path.join(DATA_DIR, "docs")            # synthetic RAG corpus
QUARANTINE_DIR = os.path.join(DATA_DIR, "quarantine")  # OWASP LLM04
MODELS_DIR = os.path.join(SECURE_RAG_DIR, "models")
INDEX_DIR = os.path.join(MODELS_DIR, "faiss_index")
EVAL_DIR = os.path.join(SECURE_RAG_DIR, "evaluation")

PROMPT_DATASET_CSV = os.path.join(DATA_DIR, "prompt_dataset.csv")
CLASSIFIER_PATH = os.path.join(MODELS_DIR, "leakage_classifier.joblib")
THRESHOLD_PATH = os.path.join(MODELS_DIR, "threshold.json")
MANIFEST_PATH = os.path.join(INDEX_DIR, "manifest.json")  # corpus integrity

# Persistence: secure-rag's OWN database — never ilrs-engine's ilrs.db.
# Same env-var convention as ilrs-engine (ILRS_DATABASE_URL).
DATABASE_URL = os.environ.get(
    "SECURERAG_DATABASE_URL",
    "sqlite:///" + os.path.join(DATA_DIR, "securerag.db"))

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #

RANDOM_SEED = 42  # same convention as ilrs-engine

# --------------------------------------------------------------------------- #
# Middleware (prompt-level inspection)
# --------------------------------------------------------------------------- #

# Decision threshold tau: flag = score >= tau. The evaluation harness tunes it
# on a validation split (threshold sweep) and persists the choice to
# THRESHOLD_PATH; this value is the fallback before tuning has run.
DEFAULT_TAU = 0.50

# Hard rule hits (e.g. "ignore previous instructions") flag regardless of the
# classifier score — defence in depth. Set False to make rules advisory only.
RULE_HARD_FLAG = True

# Input sanitiser cap (characters) — also OWASP LLM10 (unbounded consumption).
MAX_PROMPT_CHARS = 2000

# Audit logging: prompts are stored as SHA-256 hashes + a redacted preview by
# default. Full-text logging is an explicit opt-in (data-minimisation, LLM02).
LOG_FULL_PROMPTS = os.environ.get("SECURERAG_LOG_FULL_PROMPTS", "0") == "1"
PREVIEW_CHARS = 80

MIDDLEWARE_MODEL_VERSION = "leakage-clf-1.0"


def effective_tau() -> float:
    """Return the tuned tau if the evaluation harness has persisted one."""
    override = os.environ.get("SECURERAG_TAU")
    if override:
        return float(override)
    try:
        with open(THRESHOLD_PATH, encoding="utf-8") as fh:
            return float(json.load(fh)["tau"])
    except (OSError, KeyError, ValueError):
        return DEFAULT_TAU


# --------------------------------------------------------------------------- #
# RAG pipeline
# --------------------------------------------------------------------------- #

# Small CPU-runnable instruct LLM (~1-3B). Swappable via env without code
# changes. Qwen2.5-1.5B-Instruct is Apache-2.0 and runs on a laptop CPU.
# OWASP LLM03 (supply chain): model source + licence recorded in SECURITY.md;
# the embedder/LLM are pinned to named Hugging Face repos, not arbitrary paths.
LLM_MODEL_NAME = os.environ.get("SECURERAG_LLM", "Qwen/Qwen2.5-1.5B-Instruct")
LLM_LICENCE = "Apache-2.0"  # provenance marker for the default model

# GEN_MODE: "transformers" loads the real model; "stub" returns a deterministic
# extractive answer built from the retrieved context (no model download) so
# tests and CI run fast and offline. The security pipeline is identical.
GEN_MODE = os.environ.get("SECURERAG_GEN_MODE", "transformers")

EMBEDDING_MODEL_NAME = os.environ.get(
    "SECURERAG_EMBEDDER", "sentence-transformers/all-MiniLM-L6-v2")

TOP_K = 4              # retrieved chunks entering the context
RETRIEVAL_OVERFETCH = 4  # fetch k*this, then apply role filtering (LLM08)
CHUNK_SIZE_CHARS = 900
CHUNK_OVERLAP_CHARS = 150
MIN_RETRIEVAL_SCORE = 0.25  # below this cosine sim -> "insufficient context"

MAX_NEW_TOKENS = 256   # OWASP LLM10: cap generation
GENERATION_TIMEOUT_S = 120

# Roles known to the system; documents carry allowed_roles metadata.
ROLES = ["employee", "engineer", "hr", "finance", "admin"]

# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #

API_PORT = int(os.environ.get("SECURERAG_PORT", "5001"))  # ilrs-engine owns 5000

# OWASP LLM10: simple in-memory rate limit (requests per rolling minute, per IP)
RATE_LIMIT_PER_MINUTE = int(os.environ.get("SECURERAG_RATE_LIMIT", "30"))

# Admin endpoints (/ingest, /audit) require this token in X-Admin-Token.
# Dev default is deliberately obvious; set the env var in any real deployment.
ADMIN_TOKEN = os.environ.get("SECURERAG_ADMIN_TOKEN", "dev-admin-token")

# --------------------------------------------------------------------------- #
# ILRS integration (assessment -> runtime link)
# --------------------------------------------------------------------------- #

# The org config sent to the ILRS to demonstrate the governance link: the
# organisation that motivated this system — regulated data, previously on a
# public LLM. The ILRS scores the candidate architectures; the adapter picks
# the lowest-risk one, which motivates this private RAG deployment.
ILRS_DEMO_ORG_CONFIG = {
    "data_sensitivity": "regulated",
    "regulatory_exposure": "gdpr_sector",
    "provider_retention": "unknown",
    "third_party_degree": "single",
    "pseudonymisation": True,
    "encryption_in_transit": True,
    "encryption_at_rest": True,
    "prompt_contains_ip": True,
    "human_review": True,
}
