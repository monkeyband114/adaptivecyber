"""Audit logger for prompt-inspection decisions.

Every flagging decision is logged for audit (dissertation residual-risk
principle). Persistence REUSES ilrs-engine's SQLAlchemy helpers (make_engine,
get_sessionmaker, utcnow_iso) via the integration adapter — no parallel DB
plumbing is written here — but points them at secure-rag's OWN database so
ilrs-engine's ilrs.db is never touched (INTEGRATION_NOTES.md §5).

OWASP LLM02 (sensitive information disclosure): prompts are stored as a
SHA-256 hash plus a short redacted preview by default. Full-text logging is an
explicit opt-in (config.LOG_FULL_PROMPTS) — data minimisation.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from sqlalchemy import Float, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

import config
from integration import get_sessionmaker, make_engine, utcnow_iso


class Base(DeclarativeBase):
    pass


class PromptAudit(Base):
    """One prompt-inspection decision. New entity — no ilrs-engine equivalent."""

    __tablename__ = "prompt_audit"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[str] = mapped_column(String(40))
    prompt_hash: Mapped[str] = mapped_column(String(64), index=True)
    prompt_preview: Mapped[str] = mapped_column(String(200), default="")
    prompt_full: Mapped[str] = mapped_column(Text, default="")  # opt-in only
    role: Mapped[str] = mapped_column(String(40), default="")
    score: Mapped[float] = mapped_column(Float)
    tau: Mapped[float] = mapped_column(Float)
    decision: Mapped[str] = mapped_column(String(16))  # "FLAG" | "PASS"
    stage: Mapped[str] = mapped_column(String(16), default="inspect")  # inspect|query
    model_version: Mapped[str] = mapped_column(String(40), default="")
    matched_rules: Mapped[str] = mapped_column(Text, default="[]")  # JSON list

    def to_dict(self, include_full: bool = False) -> dict:
        out = {
            "id": self.id,
            "created_at": self.created_at,
            "prompt_hash": self.prompt_hash,
            "prompt_preview": self.prompt_preview,
            "role": self.role,
            "score": round(self.score, 4),
            "tau": self.tau,
            "decision": self.decision,
            "stage": self.stage,
            "model_version": self.model_version,
            "matched_rules": json.loads(self.matched_rules or "[]"),
        }
        if include_full and self.prompt_full:
            out["prompt_full"] = self.prompt_full
        return out


@dataclass
class _Engine:
    """Lazily-built engine + sessionmaker, cached at module level."""

    engine = None
    Session = None


_STATE = _Engine()


def _session_factory():
    if _STATE.Session is None:
        _STATE.engine = make_engine(config.DATABASE_URL)
        Base.metadata.create_all(_STATE.engine)  # our table only
        _STATE.Session = get_sessionmaker(_STATE.engine)
    return _STATE.Session


def hash_prompt(prompt: str) -> str:
    return hashlib.sha256((prompt or "").encode("utf-8")).hexdigest()


def redact_preview(prompt: str, n: int = config.PREVIEW_CHARS) -> str:
    """Short single-line preview for the audit log (never the full secret)."""
    flat = " ".join((prompt or "").split())
    return flat[:n] + ("…" if len(flat) > n else "")


def log_decision(prompt: str, role: str, score: float, tau: float,
                 decision: str, matched_rules: list[str],
                 stage: str = "inspect",
                 model_version: str = config.MIDDLEWARE_MODEL_VERSION) -> dict:
    """Persist one decision and return its dict form.

    Stores a hash + redacted preview by default; full text only when
    config.LOG_FULL_PROMPTS is enabled (opt-in).
    """
    Session = _session_factory()
    row = PromptAudit(
        created_at=utcnow_iso(),
        prompt_hash=hash_prompt(prompt),
        prompt_preview=redact_preview(prompt),
        prompt_full=(prompt if config.LOG_FULL_PROMPTS else ""),
        role=role or "",
        score=float(score),
        tau=float(tau),
        decision=decision,
        stage=stage,
        model_version=model_version,
        matched_rules=json.dumps(list(matched_rules or [])),
    )
    with Session() as s:
        s.add(row)
        s.commit()
        return row.to_dict()


def list_audit(limit: int = 100, offset: int = 0) -> list[dict]:
    """Return recent audit rows (newest first) for the admin view."""
    from sqlalchemy import select
    Session = _session_factory()
    with Session() as s:
        rows = s.execute(
            select(PromptAudit).order_by(PromptAudit.id.desc())
            .limit(min(limit, 500)).offset(max(offset, 0))
        ).scalars().all()
        return [r.to_dict() for r in rows]


def count_audit() -> int:
    from sqlalchemy import func, select
    Session = _session_factory()
    with Session() as s:
        return int(s.execute(select(func.count(PromptAudit.id))).scalar() or 0)
