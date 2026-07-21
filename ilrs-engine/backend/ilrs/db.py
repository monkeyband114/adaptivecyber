"""Persistence layer (SQLAlchemy 2.0).

SQLite for development; the engine URL is read from the ILRS_DATABASE_URL
environment variable so PostgreSQL is a drop-in later (e.g.
postgresql+psycopg://user:pass@host/db) with no code change.

Two tables:
    weight_profiles  the (single, id=1) default weight profile, editable via API
    assessments      persisted scoring results with the input config + weights
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone

from sqlalchemy import (
    Float,
    Integer,
    String,
    Text,
    create_engine,
    select,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    sessionmaker,
)

from .schema import DEFAULT_WEIGHTS

_HERE = os.path.dirname(__file__)
_DEFAULT_SQLITE = "sqlite:///" + os.path.abspath(
    os.path.join(_HERE, "..", "..", "data", "ilrs.db"))

DATABASE_URL = os.environ.get("ILRS_DATABASE_URL", _DEFAULT_SQLITE)


class Base(DeclarativeBase):
    pass


class WeightProfile(Base):
    """The default weight profile. A single row (id=1) holds the active set."""

    __tablename__ = "weight_profiles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dcr: Mapped[float] = mapped_column(Float, default=DEFAULT_WEIGHTS["DCR"])
    ipr: Mapped[float] = mapped_column(Float, default=DEFAULT_WEIGHTS["IPR"])
    plr: Mapped[float] = mapped_column(Float, default=DEFAULT_WEIGHTS["PLR"])
    rcr: Mapped[float] = mapped_column(Float, default=DEFAULT_WEIGHTS["RCR"])
    tdr: Mapped[float] = mapped_column(Float, default=DEFAULT_WEIGHTS["TDR"])

    def to_weights(self) -> dict[str, float]:
        return {"DCR": self.dcr, "IPR": self.ipr, "PLR": self.plr,
                "RCR": self.rcr, "TDR": self.tdr}

    def update_from(self, weights: dict[str, float]) -> None:
        self.dcr = weights["DCR"]
        self.ipr = weights["IPR"]
        self.plr = weights["PLR"]
        self.rcr = weights["RCR"]
        self.tdr = weights["TDR"]


class Assessment(Base):
    """A persisted scoring result (input config + weights + outputs)."""

    __tablename__ = "assessments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[str] = mapped_column(String(40))
    label: Mapped[str] = mapped_column(String(200), default="")
    architecture: Mapped[str] = mapped_column(String(40))
    ilrs: Mapped[float] = mapped_column(Float)
    # JSON blobs keep the schema flexible without extra tables.
    config_json: Mapped[str] = mapped_column(Text)
    subscores_json: Mapped[str] = mapped_column(Text)
    weights_json: Mapped[str] = mapped_column(Text)
    breakdown_json: Mapped[str] = mapped_column(Text)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "created_at": self.created_at,
            "label": self.label,
            "architecture": self.architecture,
            "ilrs": self.ilrs,
            "config": json.loads(self.config_json),
            "subscores": json.loads(self.subscores_json),
            "weights": json.loads(self.weights_json),
            "breakdown": json.loads(self.breakdown_json),
        }


# --------------------------------------------------------------------------- #
# Engine / session helpers
# --------------------------------------------------------------------------- #

def make_engine(url: str = DATABASE_URL):
    # check_same_thread only matters for SQLite + Flask's threaded server.
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, future=True, connect_args=connect_args)


def init_db(engine) -> None:
    """Create tables and seed the default weight profile if absent."""
    Base.metadata.create_all(engine)
    with Session(engine) as s:
        if s.get(WeightProfile, 1) is None:
            wp = WeightProfile(id=1, **{k.lower(): v
                                        for k, v in DEFAULT_WEIGHTS.items()})
            s.add(wp)
            s.commit()


def get_sessionmaker(engine):
    return sessionmaker(bind=engine, expire_on_commit=False, future=True)


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


__all__ = [
    "Base", "WeightProfile", "Assessment", "make_engine", "init_db",
    "get_sessionmaker", "utcnow_iso", "select", "Session", "DATABASE_URL",
]
