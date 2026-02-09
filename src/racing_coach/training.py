from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    BitsAndBytesConfig,
    TrainingArguments,
)

from .collators import MultimodalSFTCollator
from .constants import ACTION_VOCAB, SCHEMA_TOKENS
from .dataset import load_jsonl_samples
from .trainers import SafeTrainer
from .utils import ensure_dir, pretty, set_seed


@dataclass
class TrainConfig:
    model_name: str
    output_dir: str
    dataset_path: str
    seed: int = 7
    max_length: int = 2048

    # QLoRA
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"

    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: Optional[List[str]] = None

    # Training
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-4
    num_train_epochs: float = 1.0
    warmup_ratio: float = 0.03
    logging_steps: int = 10
    save_steps: int = 100
    bf16: bool = True

    # Safety penalty
    safety_weight: float = 0.2


def _dtype_from_str(s: str):
    s = (s or "").lower().strip()
    if s in ["bf16", "bfloat16"]:
        return torch.bfloat16
    if s in ["fp16", "float16"]:
        return torch.float16
    return torch.float32


def build_and_train(cfg: TrainConfig) -> None:
    ensure_dir(cfg.output_dir)
    set_seed(cfg.seed)

    # Load dataset
    rows = load_jsonl_samples(cfg.dataset_path)
    ds = Dataset.from_list(rows)

    # Processor + tokenizer
    processor = AutoProcessor.from_pretrained(cfg.model_name, trust_remote_code=True)
    tokenizer = getattr(processor, "tokenizer", processor)

    # Add special tokens so actions are single tokens.
    special_tokens = {"additional_special_tokens": ACTION_VOCAB + SCHEMA_TOKENS}
    tokenizer.add_special_tokens(special_tokens)

    # Model (QLoRA)
    quant_config = None
    if cfg.load_in_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=cfg.bnb_4bit_use_double_quant,
            bnb_4bit_compute_dtype=_dtype_from_str(cfg.bnb_4bit_compute_dtype),
        )

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        quantization_config=quant_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model.resize_token_embeddings(len(tokenizer))

    # Prepare for k-bit + LoRA
    if cfg.load_in_4bit:
        model = prepare_model_for_kbit_training(model)

    if cfg.target_modules is None:
        # A reasonable default; may need adjustment depending on Gemma variant.
        cfg.target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

    lora = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=cfg.target_modules,
    )
    model = get_peft_model(model, lora)

    # Training args
    args = TrainingArguments(
        output_dir=cfg.output_dir,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        num_train_epochs=cfg.num_train_epochs,
        warmup_ratio=cfg.warmup_ratio,
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        bf16=cfg.bf16,
        report_to=[],
        remove_unused_columns=False,  # important for pixel_values
        optim="paged_adamw_8bit" if cfg.load_in_4bit else "adamw_torch",
    )

    collator = MultimodalSFTCollator(processor=processor, max_length=cfg.max_length)

    trainer = SafeTrainer(
        model=model,
        args=args,
        train_dataset=ds,
        data_collator=collator,
        action_token_ids=collator.action_token_ids,
        safety_weight=cfg.safety_weight,
    )

    # Save config snapshot
    with open(os.path.join(cfg.output_dir, "train_config.json"), "w", encoding="utf-8") as f:
        f.write(pretty(cfg.__dict__))

    trainer.train()

    # Save adapter/model and processor
    trainer.model.save_pretrained(cfg.output_dir)
    processor.save_pretrained(cfg.output_dir)
    with open(os.path.join(cfg.output_dir, "base_model.txt"), "w", encoding="utf-8") as f:
        f.write(cfg.model_name + "\n")

    print(f"✅ Saved fine-tuned adapter to: {cfg.output_dir}")
