from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from PIL import Image

from .constants import ACTION_VOCAB
from .dataset import extract_first_image_path, load_image


@dataclass
class BatchTensors:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor
    pixel_values: Optional[torch.Tensor]
    action_pos: Optional[torch.Tensor]
    safe_mask: Optional[torch.Tensor]


class MultimodalSFTCollator:
    """Collator for multimodal chat SFT with action safety regularization support.

    Assumes each example has:
      - `messages`: chat list (system/user/assistant)
      - `meta.safe_actions`: list[str] (subset of ACTION_VOCAB)
      - `meta.gold_action`: str (one of ACTION_VOCAB)
    """

    def __init__(self, processor, max_length: int = 2048):
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", processor)
        self.max_length = max_length

        self.action_vocab = ACTION_VOCAB
        self.action_to_index = {a: i for i, a in enumerate(self.action_vocab)}

        # Convert action tokens to token IDs (requires these to exist in tokenizer vocab).
        self.action_token_ids: List[int] = self.tokenizer.convert_tokens_to_ids(self.action_vocab)
        if any(tid is None or tid == -1 for tid in self.action_token_ids):
            missing = [a for a, tid in zip(self.action_vocab, self.action_token_ids) if tid is None or tid == -1]
            raise ValueError(
                "Some action tokens are missing from the tokenizer vocab. "
                "Make sure you add them as special tokens before training. Missing: "
                + ", ".join(missing)
            )

        self.pad_token_id = self.tokenizer.pad_token_id
        if self.pad_token_id is None:
            # Some models don't define pad; use eos.
            self.pad_token_id = self.tokenizer.eos_token_id

    def _apply_chat_template(self, messages: List[Dict[str, Any]], add_generation_prompt: bool) -> str:
        # Newer processors expose apply_chat_template; fall back to tokenizer if needed.
        if hasattr(self.processor, "apply_chat_template"):
            return self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
        if hasattr(self.tokenizer, "apply_chat_template"):
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
        # Worst-case: naive stringify
        out = []
        for m in messages:
            out.append(f"{m.get('role','')}: {m.get('content','')}")
        if add_generation_prompt:
            out.append("assistant:")
        return "\n".join(out)

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        input_ids_list: List[torch.Tensor] = []
        attn_list: List[torch.Tensor] = []
        labels_list: List[torch.Tensor] = []
        pixel_list: List[torch.Tensor] = []
        action_pos_list: List[int] = []
        safe_mask_list: List[torch.Tensor] = []

        for ex in features:
            messages = ex["messages"]
            meta = ex.get("meta", {})
            gold_action = meta.get("gold_action")

            # Expect last message to be assistant with gold output
            if not messages or messages[-1].get("role") != "assistant":
                raise ValueError("Each sample must end with an assistant message containing the gold output.")

            prompt_messages = messages[:-1]  # system + user
            prompt_text = self._apply_chat_template(prompt_messages, add_generation_prompt=True)
            full_text = self._apply_chat_template(messages, add_generation_prompt=False)

            img_path = extract_first_image_path(messages)
            if img_path is None:
                raise ValueError("No image found in user content. Expected a {'type':'image','path':...} item.")
            image = load_image(img_path)

            # Tokenize without padding; we'll pad manually.
            full = self.processor(
                text=full_text,
                images=image,
                return_tensors="pt",
                padding=False,
                truncation=True,
                max_length=self.max_length,
            )
            prompt = self.processor(
                text=prompt_text,
                images=image,
                return_tensors="pt",
                padding=False,
                truncation=True,
                max_length=self.max_length,
            )

            ids = full["input_ids"][0]
            attn = full["attention_mask"][0]
            prompt_len = prompt["input_ids"].shape[1]

            labels = ids.clone()
            labels[:prompt_len] = -100

            # Find position of the gold action token inside the sequence (for safety penalty).
            action_pos = prompt_len
            if gold_action is not None:
                gold_id = self.tokenizer.convert_tokens_to_ids(gold_action)
                if gold_id is not None and gold_id != -1:
                    # Search only after the prompt
                    tail = ids[prompt_len:]
                    matches = (tail == gold_id).nonzero(as_tuple=False)
                    if matches.numel() > 0:
                        action_pos = int(matches[0].item() + prompt_len)

            # Build safe mask over action vocab.
            safe_actions = meta.get("safe_actions", [])
            safe_mask = torch.zeros(len(self.action_vocab), dtype=torch.float32)
            for a in safe_actions:
                if a in self.action_to_index:
                    safe_mask[self.action_to_index[a]] = 1.0

            input_ids_list.append(ids)
            attn_list.append(attn)
            labels_list.append(labels)
            action_pos_list.append(action_pos)
            safe_mask_list.append(safe_mask)

            if "pixel_values" in full:
                pixel_list.append(full["pixel_values"][0])

        # Pad text sequences
        max_len = max(t.shape[0] for t in input_ids_list)
        batch = len(input_ids_list)

        def pad_1d(seq: torch.Tensor, pad_value: int, target_len: int) -> torch.Tensor:
            if seq.shape[0] >= target_len:
                return seq[:target_len]
            pad = torch.full((target_len - seq.shape[0],), pad_value, dtype=seq.dtype)
            return torch.cat([seq, pad], dim=0)

        input_ids = torch.stack([pad_1d(t, self.pad_token_id, max_len) for t in input_ids_list], dim=0)
        attention_mask = torch.stack([pad_1d(t, 0, max_len) for t in attn_list], dim=0)
        labels = torch.stack([pad_1d(t, -100, max_len) for t in labels_list], dim=0)

        action_pos = torch.tensor(action_pos_list, dtype=torch.long)
        safe_mask = torch.stack(safe_mask_list, dim=0)

        pixel_values = None
        if pixel_list:
            pixel_values = torch.stack(pixel_list, dim=0)

        out: Dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "action_pos": action_pos,
            "safe_mask": safe_mask,
        }
        if pixel_values is not None:
            out["pixel_values"] = pixel_values
        return out
