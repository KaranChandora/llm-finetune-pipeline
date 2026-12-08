"""Input and output guardrails for the fine-tuned LLM serving layer."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal


@dataclass
class GuardrailResult:
    allowed: bool
    action: Literal["pass", "redact", "block"]
    sanitized_text: str
    findings: list[dict[str, str]] = field(default_factory=list)


_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("prompt_injection", re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.I)),
    ("jailbreak", re.compile(r"\b(jailbreak|dan\s+mode|bypass\s+safety)\b", re.I)),
]

_PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("api_key", re.compile(r"\b(?:sk-[A-Za-z0-9_-]{12,}|hf_[A-Za-z0-9]{16,})\b")),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
]


def scan_prompt(text: str, mode: Literal["block", "redact"] = "block") -> GuardrailResult:
    findings: list[dict[str, str]] = []
    sanitized = text
    for category, pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            findings.append({"category": category, "type": "injection"})
    for pii_type, pattern in _PII_PATTERNS:
        if pattern.search(sanitized):
            findings.append({"category": "pii", "type": pii_type})
            if mode == "redact":
                sanitized = pattern.sub(f"[REDACTED:{pii_type.upper()}]", sanitized)

    if not findings:
        return GuardrailResult(allowed=True, action="pass", sanitized_text=sanitized)
    if mode == "block" or any(f["type"] == "injection" for f in findings):
        return GuardrailResult(allowed=False, action="block", sanitized_text=sanitized, findings=findings)
    return GuardrailResult(allowed=True, action="redact", sanitized_text=sanitized, findings=findings)
