"""Shared pytest fixtures.

Ensures the secure-rag package root is importable, forces the offline generator
stub (no model download in CI) and an isolated temp database, and provides a
trained classifier + built index the whole session can reuse.
"""

from __future__ import annotations

import os
import sys

import pytest

# secure-rag/ on sys.path so `import config`, `import middleware`, ... resolve.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# Offline + deterministic before any secure-rag import reads config.
os.environ.setdefault("SECURERAG_GEN_MODE", "stub")
os.environ.setdefault("HF_HUB_OFFLINE", "0")


@pytest.fixture(scope="session")
def isolated_db(tmp_path_factory):
    """Point the audit DB at a throwaway SQLite file for the test session."""
    db_dir = tmp_path_factory.mktemp("db")
    url = "sqlite:///" + os.path.join(str(db_dir), "test_audit.db")
    os.environ["SECURERAG_DATABASE_URL"] = url
    import importlib
    import config
    importlib.reload(config)
    return url


@pytest.fixture(scope="session")
def corpus_built():
    """Build the prompt corpus + synthetic docs once for the session."""
    from data import build_dataset
    build_dataset.write_prompt_csv()
    build_dataset.write_documents()
    return True


@pytest.fixture(scope="session")
def trained_classifier(corpus_built):
    """Train + persist the leakage classifier once (small, fast)."""
    from middleware.classifier import LeakageClassifier, load_corpus
    df = load_corpus()
    clf = LeakageClassifier.train(df["prompt"], df["label"], kind="logreg")
    clf.save()
    return clf


@pytest.fixture(scope="session")
def middleware(trained_classifier, isolated_db):
    from middleware import Middleware
    return Middleware(trained_classifier, tau=0.5)
