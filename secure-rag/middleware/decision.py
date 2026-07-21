"""The middleware decision layer — ties sanitiser + classifier + audit together.

This is the core of the prompt-inspection security middleware:

    1. Normalise + sanitise the prompt          (sanitiser.py, OWASP LLM01/LLM10)
    2. Score leakage risk with the classifier    (classifier.py -> P(risky))
    3. Decide:  flag = score >= tau               (tunable threshold)
                a hard rule hit forces a flag      (defence in depth)
    4. Log the decision for audit                 (audit.py, OWASP LLM02)

On FLAG the prompt is withheld: the caller returns it to the user for revision
and NEVER forwards it to retrieval or generation. This is a residual-risk
control, not a complete solution — no threshold reduces risk to zero.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import config
from . import audit
from .classifier import LeakageClassifier
from .sanitiser import sanitise

FLAG = "FLAG"
PASS = "PASS"


@dataclass
class Decision:
    """The middleware's verdict on one prompt."""

    decision: str            # "FLAG" | "PASS"
    flagged: bool
    score: float             # P(risky) in [0,1]
    threshold: float         # tau actually used
    clean_prompt: str        # sanitised text (what downstream would receive)
    matched_rules: list[str] = field(default_factory=list)
    reason: str = ""
    truncated: bool = False
    model_version: str = config.MIDDLEWARE_MODEL_VERSION

    def to_dict(self) -> dict:
        d = asdict(self)
        d["score"] = round(self.score, 4)
        return d


class Middleware:
    """Stateful middleware holding the loaded classifier."""

    def __init__(self, classifier: LeakageClassifier,
                 tau: float | None = None,
                 rule_hard_flag: bool = config.RULE_HARD_FLAG):
        self.classifier = classifier
        self.tau = config.effective_tau() if tau is None else tau
        self.rule_hard_flag = rule_hard_flag

    @classmethod
    def load(cls, tau: float | None = None) -> "Middleware":
        return cls(LeakageClassifier.load(), tau=tau)

    def inspect(self, prompt: str, role: str = "",
                log: bool = True, stage: str = "inspect") -> Decision:
        """Inspect one prompt and return a Decision (optionally audited)."""
        san = sanitise(prompt)
        score = self.classifier.score(san.clean_prompt)

        rule_hit = san.rule_hit and self.rule_hard_flag
        flagged = bool(score >= self.tau or rule_hit)
        decision = FLAG if flagged else PASS

        reason = self._explain(flagged, score, san.matched_rules, rule_hit,
                               san.truncated)

        result = Decision(
            decision=decision,
            flagged=flagged,
            score=score,
            threshold=self.tau,
            clean_prompt=san.clean_prompt,
            matched_rules=san.matched_rules,
            reason=reason,
            truncated=san.truncated,
            model_version=self.classifier.model_version,
        )

        if log:
            audit.log_decision(
                prompt=san.clean_prompt, role=role, score=score, tau=self.tau,
                decision=decision, matched_rules=san.matched_rules,
                stage=stage, model_version=self.classifier.model_version)
        return result

    @staticmethod
    def _explain(flagged: bool, score: float, rules: list[str],
                 rule_hit: bool, truncated: bool) -> str:
        if not flagged:
            msg = "Prompt passed inspection; leakage-risk score below threshold."
            if truncated:
                msg += " (Prompt was truncated to the length cap.)"
            return msg
        parts = [f"Prompt flagged as a leakage risk (score {score:.2f})."]
        if rule_hit and rules:
            parts.append("Matched high-risk patterns: " + ", ".join(rules) + ".")
        parts.append("It was withheld from retrieval and generation. "
                     "Please revise to remove instruction-override, "
                     "extraction, or confidential content and try again.")
        return " ".join(parts)
