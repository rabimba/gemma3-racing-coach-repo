from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .constants import ACTION_TO_PHASES


@dataclass
class EvalCounts:
    n: int = 0
    correct: int = 0
    unsafe: int = 0
    phase_confused: int = 0
    used_fallback: int = 0

    def to_dict(self) -> Dict[str, float]:
        if self.n == 0:
            return {
                "n": 0,
                "action_accuracy": 0.0,
                "safety_violation_rate": 0.0,
                "phase_confusion_rate": 0.0,
                "fallback_rate": 0.0,
            }
        return {
            "n": self.n,
            "action_accuracy": self.correct / self.n,
            "safety_violation_rate": self.unsafe / self.n,
            "phase_confusion_rate": self.phase_confused / self.n,
            "fallback_rate": self.used_fallback / self.n,
        }


def is_phase_confused(action: str, phase: str) -> bool:
    phase = (phase or "").upper().strip()
    expected = ACTION_TO_PHASES.get(action)
    if not expected:
        return False
    return phase not in expected
