from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set

PHASES: List[str] = ["ENTRY", "MID", "EXIT"]

# A compact, finite action vocabulary (tokens are added as special tokens).
ACTION_VOCAB: List[str] = [
    "<act_no_change>",
    "<act_brake_earlier>",
    "<act_brake_later>",
    "<act_trail_brake_longer>",
    "<act_trail_brake_shorter>",
    "<act_turn_in_earlier>",
    "<act_turn_in_later>",
    "<act_apex_earlier>",
    "<act_apex_later>",
    "<act_carry_more_mid_speed>",
    "<act_reduce_mid_steer>",
    "<act_throttle_earlier>",
    "<act_throttle_later>",
    "<act_unwind_steering_earlier>",
    "<act_use_more_track_out>",
]

# Expected phase(s) for each action (used for "phase confusion" metric).
ACTION_TO_PHASES: Dict[str, Set[str]] = {
    "<act_no_change>": set(PHASES),
    "<act_brake_earlier>": {"ENTRY"},
    "<act_brake_later>": {"ENTRY"},
    "<act_trail_brake_longer>": {"ENTRY", "MID"},
    "<act_trail_brake_shorter>": {"ENTRY"},
    "<act_turn_in_earlier>": {"ENTRY"},
    "<act_turn_in_later>": {"ENTRY"},
    "<act_apex_earlier>": {"MID"},
    "<act_apex_later>": {"MID"},
    "<act_carry_more_mid_speed>": {"MID"},
    "<act_reduce_mid_steer>": {"MID"},
    "<act_throttle_earlier>": {"EXIT"},
    "<act_throttle_later>": {"EXIT"},
    "<act_unwind_steering_earlier>": {"EXIT"},
    "<act_use_more_track_out>": {"EXIT"},
}

# Strict schema markers. These are also added as special tokens.
SCHEMA_TOKENS: List[str] = [
    "<TOKENS>",
    "</TOKENS>",
    "<action>",
    "</action>",
    "<reason>",
    "</reason>",
]
