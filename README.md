# Gemma 3 / Gemma 3n — AI Racing Car Coach Fine-Tuning Repo

This repository provides a **complete fine-tuning codebase** to train **Gemma 3** and **Gemma 3n** (multimodal, image+text) to act as an **AI Racing Car Coach**.

It follows the "split-brain neuro-symbolic" idea:
- A **deterministic teacher** produces *structured* coaching targets (action + reason) from telemetry deltas.
- The **LLM** learns to map (image guidance + tokenized telemetry) → the same structured output.
- At runtime, **guardrails** validate the schema and enforce a **safe action set**, falling back to the teacher if needed.

## Repository layout

- `gemma3/` — training/evaluation/inference entrypoints targeting Gemma 3 Vision models.
- `gemma3n/` — same, targeting Gemma 3n models.
- `src/racing_coach/` — shared implementation (teacher, tokenizer, dataset, collator, safe trainer, metrics).
- `scripts/` — synthetic dataset generator (includes guidance images).
- `data/` — placeholder for datasets.

## Quickstart

### 1) Install
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

> Training **requires a GPU** (recommended: NVIDIA, CUDA). QLoRA uses `bitsandbytes`.

### 2) Generate a synthetic dataset (includes images)
```bash
python scripts/make_synthetic_dataset.py --out_dir data/sample --n_samples 200
```

This will create:
- `data/sample/images/*.png`
- `data/sample/dataset.jsonl`

### 3) Train Gemma 3
```bash
python gemma3/train.py --dataset data/sample/dataset.jsonl --output outputs/gemma3-coach
```

### 4) Evaluate
```bash
python gemma3/eval.py --model outputs/gemma3-coach --dataset data/sample/dataset.jsonl
```

### 5) Train Gemma 3n
```bash
python gemma3n/train.py --dataset data/sample/dataset.jsonl --output outputs/gemma3n-coach
```

## Dataset format

Each JSONL record contains:
- `messages`: chat messages (system/user/assistant) where the user message includes:
  - an image item: `{ "type": "image", "path": "images/xxx.png" }`
  - a text item containing tokenized telemetry deltas wrapped in `<TOKENS> ... </TOKENS>`
- `meta.safe_actions`: list of allowed actions for this sample
- `meta.gold_action`: teacher action label
- `meta.phase`: driving phase (`ENTRY|MID|EXIT`)

## Notes

- You must have access to the desired Gemma models on Hugging Face.
- The code uses `trust_remote_code=True` to support newer multimodal model classes.
- If your processor/model expects a different image placeholder token, adjust `src/racing_coach/collators.py`.

## License
MIT (see `LICENSE`).
