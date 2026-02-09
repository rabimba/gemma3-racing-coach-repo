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
    am = ACTION_RE.search(text)
    rm = REASON_RE.search(text)
    if not am or not rm:
        return None
    action = am.group(1).strip()
    reason = rm.group(1).strip()
    if action not in ACTION_VOCAB:
        return None
    if len(reason) < 3:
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
