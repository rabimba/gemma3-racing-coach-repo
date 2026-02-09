#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import yaml

from racing_coach.training import TrainConfig, build_and_train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, required=True, help="Path to dataset.jsonl")
    ap.add_argument("--output", type=str, required=True, help="Output directory for adapter")
    ap.add_argument("--config", type=str, default=os.path.join(os.path.dirname(__file__), "configs/train_qlora.yaml"))
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    tc = TrainConfig(
        model_name=cfg["model_name"],
        output_dir=args.output,
        dataset_path=args.dataset,
        seed=int(cfg.get("seed", 7)),
        max_length=int(cfg.get("max_length", 2048)),
        load_in_4bit=bool(cfg.get("load_in_4bit", True)),
        bnb_4bit_quant_type=str(cfg.get("bnb_4bit_quant_type", "nf4")),
        bnb_4bit_use_double_quant=bool(cfg.get("bnb_4bit_use_double_quant", True)),
        bnb_4bit_compute_dtype=str(cfg.get("bnb_4bit_compute_dtype", "bfloat16")),
        lora_r=int(cfg.get("lora_r", 16)),
        lora_alpha=int(cfg.get("lora_alpha", 32)),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
        target_modules=cfg.get("target_modules"),
        per_device_train_batch_size=int(cfg.get("per_device_train_batch_size", 1)),
        gradient_accumulation_steps=int(cfg.get("gradient_accumulation_steps", 8)),
        learning_rate=float(cfg.get("learning_rate", 2e-4)),
        num_train_epochs=float(cfg.get("num_train_epochs", 1.0)),
        warmup_ratio=float(cfg.get("warmup_ratio", 0.03)),
        logging_steps=int(cfg.get("logging_steps", 10)),
        save_steps=int(cfg.get("save_steps", 100)),
        bf16=bool(cfg.get("bf16", True)),
        safety_weight=float(cfg.get("safety_weight", 0.2)),
    )

    build_and_train(tc)


if __name__ == "__main__":
    main()
