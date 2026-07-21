"""Prompt-inspection security middleware (NEW, prompt-level).

Inspects a prompt BEFORE it reaches retrieval or generation:
    sanitiser  -> normalise + rule screen (OWASP LLM01/LLM10)
    classifier -> P(risky) in [0,1]      (new sklearn model, not the ILRS)
    decision   -> flag if score >= tau or a hard rule hit
    audit      -> log every decision     (OWASP LLM02; reuses ilrs-engine DB)
"""

from .decision import Decision, Middleware, FLAG, PASS

__all__ = ["Middleware", "Decision", "FLAG", "PASS"]
