"""secure-rag <-> ilrs-engine bridge (the ONLY coupling point).

Public surface:
    get_architecture_recommendation(org_config)  assessment -> runtime link
    make_engine / get_sessionmaker / utcnow_iso  reused ilrs-engine DB helpers
                                                 (pointed at secure-rag's own
                                                 database, never ilrs.db)

Everything else in secure-rag imports from THIS package, never from `ilrs`.
"""

from ._bridge import get_sessionmaker, make_engine, utcnow_iso
from .ilrs_client import get_architecture_recommendation

__all__ = [
    "get_architecture_recommendation",
    "make_engine",
    "get_sessionmaker",
    "utcnow_iso",
]
