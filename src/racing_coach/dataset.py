from __future__ import annotations

import os
from typing import Any, Dict, List, Tuple

from PIL import Image

from .utils import read_jsonl


def _resolve_image_path(dataset_path: str, img_path: str) -> str:
    if os.path.isabs(img_path):
        return img_path
    # Resolve relative to dataset file directory
    base = os.path.dirname(os.path.abspath(dataset_path))
    return os.path.join(base, img_path)


def load_jsonl_samples(dataset_path: str) -> List[Dict[str, Any]]:
    """Load JSONL dataset and resolve image paths inside messages."""
    rows = read_jsonl(dataset_path)
    for r in rows:
        for msg in r.get("messages", []):
            if msg.get("role") != "user":
                continue
            content = msg.get("content", [])
            if not isinstance(content, list):
                continue
            for item in content:
                if isinstance(item, dict) and item.get("type") == "image" and "path" in item:
                    item["path"] = _resolve_image_path(dataset_path, item["path"])
    return rows


def extract_first_image_path(messages: List[Dict[str, Any]]) -> str | None:
    for msg in messages:
        if msg.get("role") != "user":
            continue
        content = msg.get("content", [])
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "image":
                    return item.get("path")
    return None


def load_image(path: str) -> Image.Image:
    img = Image.open(path).convert("RGB")
    return img
