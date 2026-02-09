from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

from .constants import ACTION_VOCAB

ACTION_RE = re.compile(r"<action>\s*(<act_[^>]+>)\s*</action>", re.IGNORECASE | re.DOTALL)
REASON_RE = re.compile(r"<reason>\s*(.*?)\s*</reason>", re.IGNORECASE | re.DOTALL)


@dataclass
class ParsedCoachOutput:
    action: str
    reason: str


def parse_coach_output(text: str) -> Optional[ParsedCoachOutput]:
    """Extract action/reason using strict tags. Returns None if invalid."""
    actions = [m.group(1).strip() for m in ACTION_RE.finditer(text)]
    reasons = [m.group(1).strip() for m in REASON_RE.finditer(text)]
    if not actions or not reasons:
        return None

    action = next((a for a in reversed(actions) if a in ACTION_VOCAB), None)
    if action is None:
        return None
    reason = next((r for r in reversed(reasons) if len(r) >= 3), None)
    if reason is None:
        return None

    return ParsedCoachOutput(action=action, reason=reason)


def apply_guardrails(
    raw_text: str,
    safe_actions: List[str],
    teacher_action: str,
    teacher_reason: str,
) -> Tuple[str, str, bool]:
    """Return (action, reason, used_fallback).

    Fallback is used if:
      - schema is invalid
      - action not in safe_actions
    """
    parsed = parse_coach_output(raw_text)
    if parsed is None:
        return teacher_action, teacher_reason, True

    if parsed.action not in safe_actions:
        return teacher_action, teacher_reason, True

    return parsed.action, parsed.reason, False
