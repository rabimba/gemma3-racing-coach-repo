from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from .constants import ACTION_VOCAB, ACTION_TO_PHASES, PHASES
from .telemetry import parse_tokens


@dataclass
class TeacherOutput:
    action: str
    reason: str
    safe_actions: List[str]


def _safe_actions_for_phase(phase: str) -> List[str]:
    phase = phase.upper().strip()
    safe = ["<act_no_change>"]
    if phase == "ENTRY":
        safe += [
            "<act_brake_earlier>",
            "<act_brake_later>",
            "<act_trail_brake_longer>",
            "<act_trail_brake_shorter>",
            "<act_turn_in_earlier>",
            "<act_turn_in_later>",
        ]
    elif phase == "MID":
        safe += [
            "<act_trail_brake_longer>",
            "<act_apex_earlier>",
            "<act_apex_later>",
            "<act_carry_more_mid_speed>",
            "<act_reduce_mid_steer>",
        ]
    elif phase == "EXIT":
        safe += [
            "<act_throttle_earlier>",
            "<act_throttle_later>",
            "<act_unwind_steering_earlier>",
            "<act_use_more_track_out>",
        ]
    else:
        safe = ACTION_VOCAB[:]  # fallback
    # keep stable ordering
    return [a for a in ACTION_VOCAB if a in set(safe)]


def teacher_from_tokens(tokens_text: str, phase: str) -> TeacherOutput:
    """A deterministic 'teacher' that maps tokenized telemetry deltas to an action+reason.

    The deltas are assumed to be (novice - pro). Positive values generally mean novice is 'more' of something.
    """
    x = parse_tokens(tokens_text)
    safe_actions = _safe_actions_for_phase(phase)

    # Heuristics (simple but deterministic).
    # Common keys the synthetic generator produces:
    # BRAKE_START_M (positive => novice brakes later by meters)
    # BRAKE_RELEASE_M (negative => novice releases earlier)
    # MIN_SPEED_KPH (negative => novice carries less min speed)
    # STEER_PEAK_DEG (positive => novice uses more steering)
    # THROTTLE_START_M (positive => novice gets on throttle later)
    # APEX_OFFSET_M (positive => apex later than pro)
    brake_start = x.get("BRAKE_START_M", 0.0)
    brake_release = x.get("BRAKE_RELEASE_M", 0.0)
    min_speed = x.get("MIN_SPEED_KPH", 0.0)
    steer_peak = x.get("STEER_PEAK_DEG", 0.0)
    throttle_start = x.get("THROTTLE_START_M", 0.0)
    apex_offset = x.get("APEX_OFFSET_M", 0.0)

    action = "<act_no_change>"
    reason = "Maintain current technique; differences vs reference are small in this segment."

    if phase == "ENTRY":
        if brake_start > 6:
            action = "<act_brake_earlier>"
            reason = "You are braking later than the reference. Start braking a bit earlier to stabilize entry and hit the target speed."
        elif brake_start < -6:
            action = "<act_brake_later>"
            reason = "You are braking earlier than the reference. Try braking slightly later to reduce coasting into the corner."
        elif brake_release < -4:
            action = "<act_trail_brake_longer>"
            reason = "You release the brake too early compared to the reference. Hold light trail brake longer to help rotation."
        elif brake_release > 4:
            action = "<act_trail_brake_shorter>"
            reason = "You are trailing the brake too deep. Release a touch earlier to avoid over-slowing and pushing wide."
        elif steer_peak > 8:
            action = "<act_turn_in_later>"
            reason = "Your steering peak is higher than the reference. Delay turn-in slightly to reduce steering and improve entry flow."
        elif steer_peak < -8:
            action = "<act_turn_in_earlier>"
            reason = "Your steering peak is lower than the reference. Turn in slightly earlier to reach the desired entry arc."

    elif phase == "MID":
        if min_speed < -3:
            action = "<act_carry_more_mid_speed>"
            reason = "Your minimum speed is lower than the reference. Focus on a smoother arc and less speed bleed through mid-corner."
        elif steer_peak > 8:
            action = "<act_reduce_mid_steer>"
            reason = "You are using more steering than the reference mid-corner. Reduce steering input to maintain grip and speed."
        elif apex_offset > 1.5:
            action = "<act_apex_earlier>"
            reason = "Your apex is later than the reference. Aim to clip the apex earlier to open the exit."
        elif apex_offset < -1.5:
            action = "<act_apex_later>"
            reason = "Your apex is earlier than the reference. Hold the car a fraction longer before apex to rotate then accelerate."

    elif phase == "EXIT":
        if throttle_start > 5:
            action = "<act_throttle_earlier>"
            reason = "You are picking up throttle later than the reference. Begin squeezing throttle earlier once the car is rotated."
        elif throttle_start < -5:
            action = "<act_throttle_later>"
            reason = "You are going to throttle earlier than the reference. Wait a moment longer to avoid traction loss and exit understeer."
        elif steer_peak > 8:
            action = "<act_unwind_steering_earlier>"
            reason = "You are holding too much steering on exit. Unwind earlier to reduce scrub and allow earlier throttle."
        else:
            action = "<act_use_more_track_out>"
            reason = "Use a bit more track-out on exit to reduce steering angle and carry speed."

    # Ensure action is in safe set; if not, choose no_change.
    if action not in safe_actions:
        action = "<act_no_change>"
        reason = "Defaulting to a conservative action because this segment's safe action set doesn't include the suggested change."

    return TeacherOutput(action=action, reason=reason, safe_actions=safe_actions)
