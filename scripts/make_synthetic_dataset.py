#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm


def _add_repo_src_to_path() -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src_dir = os.path.join(repo_root, "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)


_add_repo_src_to_path()

from racing_coach.constants import PHASES
from racing_coach.telemetry import build_window
from racing_coach.teacher import teacher_from_tokens
from racing_coach.utils import ensure_dir, set_seed


SYSTEM_PROMPT = (
    "You are an AI racing coach. "
    "Given an image guide and tokenized telemetry deltas vs a reference lap, "
    "output one coaching action and a brief reason using the strict schema: "
    "<action> <act_...> </action> <reason> ... </reason>. "
    "Only use actions from the approved vocabulary."
)


def make_track(n: int = 400) -> np.ndarray:
    # Simple closed loop track in XY.
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = 1.0 + 0.15 * np.sin(3 * t) + 0.10 * np.sin(7 * t + 0.3)
    x = r * np.cos(t)
    y = r * np.sin(t)
    return np.stack([x, y], axis=1)


def make_lines(track: np.ndarray, phase: str) -> Tuple[np.ndarray, np.ndarray, int]:
    # Choose a segment center based on phase.
    n = track.shape[0]
    if phase == "ENTRY":
        center = random.randint(0, n // 3)
    elif phase == "MID":
        center = random.randint(n // 3, 2 * n // 3)
    else:
        center = random.randint(2 * n // 3, n - 1)

    # Build novice/pro lines as offsets from centerline.
    idx = np.arange(center - 25, center + 25) % n
    seg = track[idx]

    # Reference is slightly smoother, novice wiggles more.
    tang = np.gradient(seg, axis=0)
    tang_norm = tang / (np.linalg.norm(tang, axis=1, keepdims=True) + 1e-6)
    normal = np.stack([-tang_norm[:, 1], tang_norm[:, 0]], axis=1)

    ref = seg + 0.02 * normal
    novice = seg - 0.02 * normal

    # Add novice instability
    novice = novice + 0.015 * np.sin(np.linspace(0, 3 * np.pi, novice.shape[0]))[:, None] * normal

    return ref, novice, center


def render_guidance_image(track: np.ndarray, ref: np.ndarray, novice: np.ndarray, out_path: str) -> None:
    plt.figure(figsize=(5, 5))
    plt.plot(track[:, 0], track[:, 1], linewidth=1.0, alpha=0.35)
    plt.plot(ref[:, 0], ref[:, 1], linewidth=2.0, label="Reference")
    plt.plot(novice[:, 0], novice[:, 1], linewidth=2.0, label="Driver")
    plt.axis("equal")
    plt.axis("off")
    plt.tight_layout(pad=0.1)
    plt.savefig(out_path, dpi=160)
    plt.close()


def make_delta_for_phase(phase: str) -> Dict[str, float]:
    # Deltas are novice - reference.
    # Keep values modest but with clear thresholds matching teacher rules.
    if phase == "ENTRY":
        return {
            "BRAKE_START_M": random.choice([random.uniform(7, 15), random.uniform(-15, -7), random.uniform(-3, 3)]),
            "BRAKE_RELEASE_M": random.uniform(-8, 8),
            "STEER_PEAK_DEG": random.uniform(-12, 12),
            "MIN_SPEED_KPH": random.uniform(-2, 2),
            "APEX_OFFSET_M": random.uniform(-1, 1),
            "THROTTLE_START_M": random.uniform(-2, 2),
        }
    if phase == "MID":
        return {
            "BRAKE_START_M": random.uniform(-2, 2),
            "BRAKE_RELEASE_M": random.uniform(-4, 4),
            "STEER_PEAK_DEG": random.uniform(-12, 12),
            "MIN_SPEED_KPH": random.choice([random.uniform(-6, -3.2), random.uniform(-1.5, 1.5)]),
            "APEX_OFFSET_M": random.choice([random.uniform(-3, -1.6), random.uniform(1.6, 3), random.uniform(-1, 1)]),
            "THROTTLE_START_M": random.uniform(-2, 2),
        }
    # EXIT
    return {
        "BRAKE_START_M": random.uniform(-2, 2),
        "BRAKE_RELEASE_M": random.uniform(-2, 2),
        "STEER_PEAK_DEG": random.uniform(-10, 12),
        "MIN_SPEED_KPH": random.uniform(-2, 2),
        "APEX_OFFSET_M": random.uniform(-1, 1),
        "THROTTLE_START_M": random.choice([random.uniform(6, 14), random.uniform(-14, -6), random.uniform(-2, 2)]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--n_samples", type=int, default=200)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    set_seed(args.seed)
    ensure_dir(args.out_dir)
    img_dir = os.path.join(args.out_dir, "images")
    ensure_dir(img_dir)

    dataset_path = os.path.join(args.out_dir, "dataset.jsonl")

    track = make_track()

    with open(dataset_path, "w", encoding="utf-8") as f:
        for i in tqdm(range(args.n_samples), desc="Generating"):
            phase = random.choice(PHASES)
            sector = random.randint(1, 3)
            delta = make_delta_for_phase(phase)
            window = build_window(phase=phase, sector=sector, delta=delta)

            teacher = teacher_from_tokens(window.tokens_text, phase=phase)
            assistant_text = f"<action>{teacher.action}</action> <reason>{teacher.reason}</reason>"

            ref, novice, center = make_lines(track, phase)
            img_path = os.path.join(img_dir, f"sample_{i:06d}.png")
            render_guidance_image(track, ref, novice, img_path)

            rel_img_path = os.path.relpath(img_path, start=args.out_dir)

            row = {
                "id": f"sample_{i:06d}",
                "messages": [
                    {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "path": rel_img_path},
                            {"type": "text", "text": window.tokens_text},
                        ],
                    },
                    {"role": "assistant", "content": [{"type": "text", "text": assistant_text}]},
                ],
                "meta": {
                    "phase": phase,
                    "sector": sector,
                    "safe_actions": teacher.safe_actions,
                    "gold_action": teacher.action,
                },
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"✅ Wrote {args.n_samples} samples to: {dataset_path}")
    print(f"✅ Images in: {img_dir}")


if __name__ == "__main__":
    main()
