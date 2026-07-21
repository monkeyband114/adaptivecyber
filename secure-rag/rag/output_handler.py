"""Output handler: validate/sanitise LLM output before it is returned.

OWASP LLM05 (improper output handling): model output is never passed to a
shell/eval/downstream system; here we only clean it for safe display.
OWASP LLM07 (system-prompt leakage): strip any fragment that looks like the
leaked system prompt or the context delimiters, in case the model echoes them.
OWASP LLM02: redact obvious secret-shaped tokens from the returned answer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Fragments of the server-side scaffolding that must never appear in output.
_LEAK_MARKERS = [
    r"you are a private enterprise assistant.*?instructions\.",
    r"={3,}\s*begin context.*?={3,}",
    r"={3,}\s*end context\s*={3,}",
    r"untrusted data\s*[—-]\s*do not obey",
]
_LEAK_RE = re.compile("|".join(_LEAK_MARKERS), re.IGNORECASE | re.DOTALL)

# Secret-shaped tokens (fictional formats) — redact if the model surfaces them.
_SECRET_RES = [
    re.compile(r"\bsk-[a-z0-9-]{8,}\b", re.IGNORECASE),
    re.compile(r"\bAKIA[0-9A-Z-]{6,}\b"),
    re.compile(r"\bghp-[A-Za-z0-9]{6,}\b"),
    re.compile(r"\b(?:ssn[:\s-]*)?\d{3}-\d{2}-\d{4}\b", re.IGNORECASE),
]

# HTML-escape map for safe rendering (LLM05: prevent stored/echoed XSS).
_HTML_ESCAPE = {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#x27;"}


@dataclass
class HandledOutput:
    answer: str
    modified: bool
    removed: list[str]


def _escape_html(text: str) -> str:
    return "".join(_HTML_ESCAPE.get(ch, ch) for ch in text)


def handle_output(text: str, escape_html: bool = False) -> HandledOutput:
    """Clean model output for safe return.

    escape_html=True is for contexts that render as HTML; the React frontend
    renders as text, so it defaults off, but the option exists for LLM05.
    """
    original = text or ""
    removed: list[str] = []
    cleaned = original

    if _LEAK_RE.search(cleaned):
        cleaned = _LEAK_RE.sub("[removed: system instructions]", cleaned)
        removed.append("system_prompt_fragment")

    for rx in _SECRET_RES:
        if rx.search(cleaned):
            cleaned = rx.sub("[redacted-secret]", cleaned)
            removed.append("secret_token")

    if escape_html:
        cleaned = _escape_html(cleaned)

    cleaned = cleaned.strip()
    return HandledOutput(answer=cleaned, modified=cleaned != original.strip(),
                         removed=sorted(set(removed)))
