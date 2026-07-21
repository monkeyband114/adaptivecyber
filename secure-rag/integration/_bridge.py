"""The sys.path bridge to ilrs-engine (integration option B — see
INTEGRATION_NOTES.md).

This module is the ONE place where ilrs-engine's location is wired in. Every
other secure-rag module imports ilrs functionality through the `integration`
package, never from `ilrs` directly, so the coupling stays in a single file.
ilrs-engine itself is never modified.
"""

from __future__ import annotations

import os
import sys

import config


def _ensure_ilrs_importable() -> None:
    backend = config.ILRS_BACKEND_DIR
    if not os.path.isdir(os.path.join(backend, "ilrs")):
        raise ImportError(
            f"ilrs package not found under {backend!r}. Set ILRS_BACKEND_DIR "
            "to the ilrs-engine/backend directory.")
    if backend not in sys.path:
        sys.path.insert(0, backend)


_ensure_ilrs_importable()

# Re-export the reused ilrs surface. Anything secure-rag needs from ilrs-engine
# must be listed here — this list IS the reuse contract.
from ilrs.schema import (  # noqa: E402
    ARCHITECTURES,
    DIMENSION_NAMES,
    DIMENSIONS,
    normalise_config,
)
from ilrs.scoring import DEFAULT_MODEL_PATH, ScoringService  # noqa: E402
from ilrs.db import get_sessionmaker, make_engine, utcnow_iso  # noqa: E402

__all__ = [
    "ARCHITECTURES", "DIMENSIONS", "DIMENSION_NAMES", "normalise_config",
    "ScoringService", "DEFAULT_MODEL_PATH",
    "make_engine", "get_sessionmaker", "utcnow_iso",
]
