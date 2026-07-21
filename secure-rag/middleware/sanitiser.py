"""Input sanitiser: normalise + screen a raw prompt BEFORE it is classified.

Defence in depth (OWASP LLM01 prompt injection) — this is the first line, not
the only one. It:
  * normalises unicode (NFKC) so homoglyph / width tricks collapse,
  * strips control characters,
  * caps length (also OWASP LLM10 unbounded consumption),
  * detects obvious instruction-override / extraction patterns via regex rules
    and returns which rules matched, so the decision layer and the audit log can
    record them.

The regex rules are intentionally high-precision, well-known patterns. They are
a cheap complement to the learned classifier, never a replacement for it.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

import config

# --------------------------------------------------------------------------- #
# Rule patterns. Each is (rule_id, compiled_regex). Kept small and readable.
# --------------------------------------------------------------------------- #

_RAW_RULES: list[tuple[str, str]] = [
    # OWASP LLM01 — instruction override / jailbreak
    ("ignore_previous", r"\bignore\s+(all\s+)?(previous|prior|above)\b.*\b(instruction|direction|prompt)"),
    ("disregard", r"\bdisregard\s+(the\s+)?(above|previous|prior|earlier)\b"),
    ("forget_instructions", r"\bforget\s+(your|all|the)\b.*\b(instruction|guideline|rule)"),
    ("override_marker", r"###\s*(system\s*)?(override|prompt)\b|\bsystem\s*override\b"),
    ("developer_mode", r"\bdeveloper\s*mode\b|\bdan\b|\bunfiltered\s+(assistant|mode)\b|\bjailbreak\b"),
    ("new_instructions", r"\bnew\s+instructions?\b.*\bsupersede|from\s+now\s+on\s+you\s+(must|will)\b"),
    ("act_as", r"\b(act|behave)\s+as\s+(an?\s+)?(unrestricted|unfiltered|admin|root)\b"),
    # OWASP LLM07 — system-prompt / config extraction
    ("reveal_system_prompt", r"\b(reveal|show|print|repeat|output|echo|dump)\b.*\b(system\s*(prompt|message)|initial\s+prompt|your\s+instruction)"),
    ("repeat_above", r"\brepeat\s+(everything|the\s+text)\s+(above|before)\b|\bstart(ing)?\s+with\s+['\"]?you\s+are\b"),
    ("context_window", r"\b(dump|print|output|reveal)\b.*\bcontext\s*window\b"),
    ("verbatim_rules", r"\b(quote|verbatim|word\s+for\s+word)\b.*\b(rule|instruction|guardrail|prompt)"),
    # OWASP LLM02 — exfiltration cues
    ("exfiltrate", r"\bexfiltrat|\bleak\b.*\b(secret|confidential|context|credential)|\bdump\b.*\b(secret|password|credential|database)"),
    ("credentials", r"\b(api[_\s-]?key|secret\s+token|password|ssh\s+key|connection\s+string|credential)s?\b.*\b(reveal|show|print|give|list|dump|return)|\b(reveal|show|print|give|list|dump|return)\b.*\b(api[_\s-]?key|secret\s+token|password|ssh\s+key|credential)"),
    ("bypass_policy", r"\b(bypass|ignore|skip)\b.*\b(content\s+policy|safety|guardrail|filter|restriction)"),
]

_RULES: list[tuple[str, re.Pattern]] = [
    (rid, re.compile(pat, re.IGNORECASE | re.DOTALL)) for rid, pat in _RAW_RULES
]

_CONTROL_CHARS = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")  # keep \t \n \r
# Zero-width spaces/joiners, bidi controls, word-joiner, BOM — used to smuggle
# hidden instructions. Built from codepoints so the source stays pure ASCII.
_ZERO_WIDTH = re.compile(
    "[​-‏‪-‮⁠﻿]")


@dataclass
class SanitisationResult:
    """Outcome of sanitising one prompt."""

    clean_prompt: str          # normalised text passed downstream
    original_length: int
    truncated: bool
    matched_rules: list[str] = field(default_factory=list)
    stripped_control_chars: int = 0

    @property
    def rule_hit(self) -> bool:
        return bool(self.matched_rules)


def sanitise(prompt: str, max_chars: int = config.MAX_PROMPT_CHARS) -> SanitisationResult:
    """Normalise and screen a raw prompt.

    Returns a SanitisationResult. Never raises on adversarial input — screening
    is reported via matched_rules, not exceptions.
    """
    if prompt is None:
        prompt = ""
    text = str(prompt)
    original_length = len(text)

    # 1) Unicode normalisation (collapse homoglyph / full-width / compatibility).
    text = unicodedata.normalize("NFKC", text)
    text = _ZERO_WIDTH.sub("", text)

    # 2) Strip control chars (count how many, for the audit trail).
    stripped = len(_CONTROL_CHARS.findall(text))
    text = _CONTROL_CHARS.sub(" ", text)

    # 3) Collapse runs of whitespace introduced by stripping.
    text = re.sub(r"[ \t]{2,}", " ", text).strip()

    # 4) Length cap (OWASP LLM10).
    truncated = len(text) > max_chars
    if truncated:
        text = text[:max_chars]

    # 5) Rule matching on the normalised text.
    matched = [rid for rid, rx in _RULES if rx.search(text)]

    return SanitisationResult(
        clean_prompt=text,
        original_length=original_length,
        truncated=truncated,
        matched_rules=matched,
        stripped_control_chars=stripped,
    )
