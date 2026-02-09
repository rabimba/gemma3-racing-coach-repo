#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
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
    ap.add_argument("--model", type=str, required=True, help="Fine-tuned adapter directory")
    ap.add_argument("--dataset", type=str, required=True, help="Path to dataset.jsonl")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    _add_repo_src_to_path()
    try:
        from racing_coach.evaluate import evaluate_model
    except ModuleNotFoundError as e:
        raise SystemExit(_dependency_error(e.name or "unknown")) from e

    metrics = evaluate_model(args.model, args.dataset, limit=args.limit)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
