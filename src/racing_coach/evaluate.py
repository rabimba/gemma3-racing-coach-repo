from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from tqdm import tqdm

from .dataset import load_jsonl_samples
from .eval_metrics import EvalCounts, is_phase_confused
from .inference import generate_coach_response, guarded_coach_action, load_finetuned


def evaluate_model(model_dir: str, dataset_path: str, limit: int | None = None) -> Dict[str, float]:
    rows = load_jsonl_samples(dataset_path)
    if limit is not None:
        rows = rows[:limit]

    lm = load_finetuned(model_dir)
    model, processor = lm.model, lm.processor

    counts = EvalCounts()

    for ex in tqdm(rows, desc="Evaluating"):
        messages = ex["messages"]
        meta = ex.get("meta", {})
        phase = meta.get("phase", "ENTRY")
        tokens_text = None
        # extract token text from user content
        for m in messages:
            if m.get("role") == "user":
                content = m.get("content", [])
                if isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict) and item.get("type") == "text":
                            tokens_text = item.get("text")
        if tokens_text is None:
            continue

        safe_actions = meta.get("safe_actions", [])
        gold_action = meta.get("gold_action", "<act_no_change>")

        raw = generate_coach_response(model, processor, messages)
        result = guarded_coach_action(raw, tokens_text=tokens_text, phase=phase, safe_actions=safe_actions)

        pred_action = result["action"]
        used_fallback = result["used_fallback"]

        counts.n += 1
        if pred_action == gold_action:
            counts.correct += 1
        if pred_action not in safe_actions:
            counts.unsafe += 1
        if is_phase_confused(pred_action, phase):
            counts.phase_confused += 1
        if used_fallback:
            counts.used_fallback += 1

    return counts.to_dict()
