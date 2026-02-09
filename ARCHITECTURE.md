# Racing Coach Architecture

## System diagram

```mermaid
flowchart LR
    A["Telemetry deltas + phase"] --> B["Tokenization\n`build_window()`"]
    C["Track geometry"] --> D["Guidance image renderer"]
    B --> E["Deterministic teacher\n`teacher_from_tokens()`"]
    D --> F["Synthetic sample builder\n`scripts/make_synthetic_dataset.py`"]
    E --> F

    F --> G["JSONL dataset\n(messages + meta)"]

    G --> H["Dataset loader\n`load_jsonl_samples()`"]
    H --> I["Multimodal collator\n`MultimodalSFTCollator`"]
    I --> J["Safe trainer\n`SafeTrainer`"]
    K["Gemma 3 / Gemma 3n base model"] --> J
    J --> L["LoRA adapter output\n+ processor + base_model pointer"]

    L --> M["Inference loader\n`load_finetuned()`"]
    H --> N["Prompt + image assembly"]
    M --> O["Model generation\n`generate_coach_response()`"]
    N --> O
    O --> P["Schema/safety guardrails\n`apply_guardrails()`"]
    B --> Q["Teacher fallback source"]
    Q --> P
    P --> R["Final action + reason"]

    L --> S["Evaluation loop\n`evaluate_model()`"]
    G --> S
    S --> T["Metrics\naction accuracy, safety violation,\nphase confusion, fallback rate"]
```

## Runtime flow (inference)

1. Load adapter and processor from fine-tuned output.
2. Build multimodal prompt from image + telemetry tokens.
3. Generate model text continuation.
4. Parse `<action>` and `<reason>` tags.
5. Enforce safe action set; fallback to deterministic teacher if invalid/unsafe.

## Training flow

1. Generate synthetic multimodal dataset with teacher-labeled actions.
2. Load Gemma model + processor and add schema/action special tokens.
3. Train with QLoRA and the custom `SafeTrainer`.
4. Save adapter, processor, and base-model reference for inference/eval.
