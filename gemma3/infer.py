#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import sys


def _add_repo_src_to_path() -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src_dir = os.path.join(repo_root, "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)


def _dependency_error(module_name: str) -> str:
    return (
        f"Missing dependency '{module_name}'.\n"
        "Install project dependencies first:\n"
        "  python3 -m pip install -r requirements.txt"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--dataset", type=str, required=True)
    ap.add_argument("--index", type=int, default=None, help="Sample index; if omitted chooses random.")
    args = ap.parse_args()

    _add_repo_src_to_path()
    try:
        from racing_coach.dataset import load_jsonl_samples
        from racing_coach.inference import generate_coach_response, guarded_coach_action, load_finetuned
    except ModuleNotFoundError as e:
        raise SystemExit(_dependency_error(e.name or "unknown")) from e

    rows = load_jsonl_samples(args.dataset)
    idx = args.index if args.index is not None else random.randrange(0, len(rows))
    ex = rows[idx]

    lm = load_finetuned(args.model)
    raw = generate_coach_response(lm.model, lm.processor, ex["messages"])

    meta = ex.get("meta", {})
    phase = meta.get("phase", "ENTRY")
    safe_actions = meta.get("safe_actions", [])

    # Extract token text from user message
    tokens_text = None
    for m in ex["messages"]:
        if m.get("role") == "user":
            for item in m.get("content", []):
                if item.get("type") == "text":
                    tokens_text = item.get("text")
    if tokens_text is None:
        raise RuntimeError("No <TOKENS> text found in sample.")

    result = guarded_coach_action(raw, tokens_text=tokens_text, phase=phase, safe_actions=safe_actions)
    result["sample_id"] = ex.get("id")
    result["phase"] = phase
    result["safe_actions"] = safe_actions
    result["gold_action"] = meta.get("gold_action")

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
