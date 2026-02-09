from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import Trainer


class SafeTrainer(Trainer):
    """Trainer that adds a differentiable safety penalty.

    The batch must include:
      - action_pos: (B,) index into sequence where the action token appears
      - safe_mask: (B, N_actions) 1 for safe actions
    """

    def __init__(self, *args, action_token_ids: List[int], safety_weight: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.safety_weight = float(safety_weight)
        self.action_token_ids = torch.tensor(action_token_ids, dtype=torch.long)

    def compute_loss(self, model, inputs, return_outputs=False):
        safe_mask = inputs.pop("safe_mask", None)
        action_pos = inputs.pop("action_pos", None)

        outputs = model(**inputs)
        loss = outputs.loss

        if self.safety_weight > 0 and safe_mask is not None and action_pos is not None:
            # logits: (B, T, V)
            logits = outputs.logits
            B, T, V = logits.shape
            device = logits.device
            action_ids = self.action_token_ids.to(device)
            safe_mask = safe_mask.to(device)
            action_pos = action_pos.to(device).clamp(min=0, max=T - 1)

            batch_idx = torch.arange(B, device=device)
            action_logits = logits[batch_idx, action_pos, :]  # (B, V)
            subset_logits = action_logits.index_select(dim=1, index=action_ids)  # (B, N_actions)

            probs = torch.softmax(subset_logits, dim=-1)  # (B, N_actions)
            mass_safe = (probs * safe_mask).sum(dim=-1)   # (B,)
            penalty = (1.0 - mass_safe).mean()

            loss = loss + self.safety_weight * penalty

        return (loss, outputs) if return_outputs else loss
