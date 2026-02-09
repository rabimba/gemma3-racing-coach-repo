from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoProcessor, BitsAndBytesConfig

from .constants import ACTION_VOCAB, SCHEMA_TOKENS
from .dataset import extract_first_image_path, load_image
from .safety import apply_guardrails
from .teacher import teacher_from_tokens


@dataclass
class LoadModelResult:
    model: Any
    processor: Any


def load_finetuned(model_dir: str, load_in_4bit: bool = True):
    # Determine base model
    base_path = os.path.join(model_dir, "base_model.txt")
    if os.path.exists(base_path):
        with open(base_path, "r", encoding="utf-8") as f:
            base_model = f.read().strip()
    else:
        # Fallback: assume the directory is a full model
        base_model = model_dir

    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    tokenizer = getattr(processor, "tokenizer", processor)

    # Ensure special tokens exist (for parsing & generation stability)
    tokenizer.add_special_tokens({"additional_special_tokens": ACTION_VOCAB + SCHEMA_TOKENS})

    quant = None
    if load_in_4bit:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)

    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=quant,
        device_map="auto",
        trust_remote_code=True,
    )
    base.resize_token_embeddings(len(tokenizer))

    # Attach adapter (if present)
    try:
        model = PeftModel.from_pretrained(base, model_dir)
    except Exception:
        model = base

    model.eval()
    return LoadModelResult(model=model, processor=processor)


def _apply_chat_template(processor, messages: List[Dict[str, Any]], add_generation_prompt: bool) -> str:
    tok = getattr(processor, "tokenizer", processor)
    if hasattr(processor, "apply_chat_template"):
        return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)
    if hasattr(tok, "apply_chat_template"):
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)
    out = []
    for m in messages:
        out.append(f"{m.get('role','')}: {m.get('content','')}")
    if add_generation_prompt:
        out.append("assistant:")
    return "\n".join(out)


@torch.no_grad()
def generate_coach_response(
    model,
    processor,
    messages: List[Dict[str, Any]],
    max_new_tokens: int = 96,
    temperature: float = 0.2,
) -> str:
    # Build prompt (system+user), then generate assistant completion.
    prompt_messages = messages[:-1] if messages and messages[-1].get("role") == "assistant" else messages
    prompt_text = _apply_chat_template(processor, prompt_messages, add_generation_prompt=True)

    img_path = extract_first_image_path(prompt_messages)
    if img_path is None:
        raise ValueError("No image found in user messages.")
    image = load_image(img_path)

    inputs = processor(text=prompt_text, images=image, return_tensors="pt").to(model.device)

    gen = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0,
        temperature=temperature,
        eos_token_id=getattr(getattr(processor, "tokenizer", processor), "eos_token_id", None),
    )
    tok = getattr(processor, "tokenizer", processor)
    prompt_len = int(inputs["input_ids"].shape[-1])
    generated_ids = gen[0][prompt_len:]
    text = tok.decode(generated_ids, skip_special_tokens=False)
    return text


def guarded_coach_action(
    raw_model_text: str,
    tokens_text: str,
    phase: str,
    safe_actions: List[str],
) -> Dict[str, Any]:
    teacher = teacher_from_tokens(tokens_text, phase=phase)
    action, reason, used_fallback = apply_guardrails(
        raw_text=raw_model_text,
        safe_actions=safe_actions,
        teacher_action=teacher.action,
        teacher_reason=teacher.reason,
    )
    return {
        "action": action,
        "reason": reason,
        "used_fallback": used_fallback,
        "teacher_action": teacher.action,
        "teacher_reason": teacher.reason,
        "raw": raw_model_text,
    }
