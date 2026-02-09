#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from racing_coach.evaluate import evaluate_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, required=True, help="Fine-tuned adapter directory")
    ap.add_argument("--dataset", type=str, required=True, help="Path to dataset.jsonl")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    metrics = evaluate_model(args.model, args.dataset, limit=args.limit)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
