from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Tuple


TOKEN_RE = re.compile(r"""([A-Z_]+)=([+-]?[0-9]*\.?[0-9]+)([a-zA-Z%]*)""")


def parse_tokens(tokens_text: str) -> Dict[str, float]:
    """Parse a <TOKENS> ... </TOKENS> string into a numeric dict.

    Expected format: KEY=+1.23unit KEY2=-4unit ...
    Units are ignored (kept in the key name if needed).
    """
    out: Dict[str, float] = {}
    for m in TOKEN_RE.finditer(tokens_text):
        key, val, unit = m.group(1), m.group(2), m.group(3)
        try:
            fval = float(val)
        except ValueError:
            continue
        out[key] = fval
    return out


def tokenize_deltas(delta: Dict[str, float], precision_map: Dict[str, float] | None = None) -> str:
    """Convert numeric deltas into discrete-ish tokens.

    This produces text that a model can read robustly, e.g.
    DV=-5mph BRAKE_START=+12m
    """
    precision_map = precision_map or {}
    parts: List[str] = []
    for k in sorted(delta.keys()):
        v = delta[k]
        prec = precision_map.get(k, 1.0)
        # quantize
        q = round(v / prec) * prec
        # nice sign formatting
        sval = f"{q:+.3g}"
        parts.append(f"{k}={sval}")
    return " ".join(parts)


@dataclass
class TelemetryWindow:
    phase: str
    sector: int
    tokens_text: str
    # raw numeric deltas (optional)
    delta: Dict[str, float]


def build_window(phase: str, sector: int, delta: Dict[str, float]) -> TelemetryWindow:
    tokens = tokenize_deltas(delta)
    tokens_text = f"<TOKENS> {tokens} </TOKENS>"
    return TelemetryWindow(phase=phase, sector=sector, tokens_text=tokens_text, delta=delta)
