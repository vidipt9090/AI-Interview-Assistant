"""
train_qlora.py
Fine-tune TinyLlama (or phi-2) using QLoRA / PEFT on the interview dataset.
Designed to run on 32GB RAM (CPU or single GPU).

Justification for QLoRA:
- Full fine-tuning of even a 1B model requires >8GB VRAM.
- QLoRA quantizes the base model to 4-bit, then trains small LoRA adapters,
  reducing memory footprint by ~75% with minimal quality loss.
- This is the SOTA PEFT approach for instruction tuning on limited hardware.
"""

import json
import os
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer

# ── Config ────────────────────────────────────────────────────────────────────
BASE_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"  # ~2GB download, fits in RAM
DATA_DIR = Path(__file__).parent.parent / "data"
OUTPUT_DIR = Path(__file__).parent / "outputs"

LORA_CONFIG = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,                     # rank – higher = more params but better quality
    lora_alpha=16,           # scaling factor
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],  # attention layers only
    bias="none",
)

TRAINING_ARGS = TrainingArguments(
    output_dir=str(OUTPUT_DIR / "checkpoints"),
    num_train_epochs=3,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,   # effective batch = 8
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    logging_steps=10,
    save_strategy="epoch",
    evaluation_strategy="epoch",
    load_best_model_at_end=True,
    fp16=False,              # set True if you have CUDA GPU
    bf16=False,
    report_to="none",        # set to "wandb" if you want tracking
    dataloader_num_workers=0,
)

MAX_SEQ_LEN = 512


# ── Helpers ───────────────────────────────────────────────────────────────────
def load_jsonl(path: Path):
    data = []
    with open(path) as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data


def format_prompt(sample: dict) -> str:
    """Alpaca-style prompt format."""
    instruction = sample["instruction"]
    inp = sample.get("input", "")
    output = sample["output"]
    if inp:
        return (
            f"### Instruction:\n{instruction}\n\n"
            f"### Input:\n{inp}\n\n"
            f"### Response:\n{output}"
        )
    return (
        f"### Instruction:\n{instruction}\n\n"
        f"### Response:\n{output}"
    )


def load_dataset_splits():
    train_data = load_jsonl(DATA_DIR / "train.jsonl")
    val_data = load_jsonl(DATA_DIR / "val.jsonl")

    train_dataset = Dataset.from_list(
        [{"text": format_prompt(s)} for s in train_data]
    )
    val_dataset = Dataset.from_list(
        [{"text": format_prompt(s)} for s in val_data]
    )
    print(f"  Train: {len(train_dataset)}, Val: {len(val_dataset)}")
    return train_dataset, val_dataset


def load_model_and_tokenizer(use_4bit: bool = True):
    """
    Load model with 4-bit quantization (QLoRA) if bitsandbytes is available.
    Falls back to full precision for CPU-only environments.
    """
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    if use_4bit and torch.cuda.is_available():
        print("  Loading with 4-bit quantization (QLoRA mode)...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
    else:
        print("  Loading in full precision (CPU mode, slower but works on 32GB RAM)...")
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            torch_dtype=torch.float32,
            trust_remote_code=True,
        )

    return model, tokenizer


def main():
    print("=== AI Interview Assistant – QLoRA Fine-tuning ===\n")

    # Check data exists
    if not (DATA_DIR / "train.jsonl").exists():
        print("Dataset not found. Running prepare_dataset.py first...")
        import subprocess
        subprocess.run(["python", str(Path(__file__).parent / "prepare_dataset.py")])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading datasets...")
    train_dataset, val_dataset = load_dataset_splits()

    print("Loading base model...")
    model, tokenizer = load_model_and_tokenizer()

    print("Applying LoRA adapters...")
    model = get_peft_model(model, LORA_CONFIG)
    model.print_trainable_parameters()
    # Expected output: trainable params: ~2M / 1.1B = ~0.18% – very efficient!

    print("\nStarting training...")
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LEN,
        args=TRAINING_ARGS,
        packing=False,
    )

    trainer.train()

    print("\nSaving final model...")
    final_path = OUTPUT_DIR / "final_model"
    trainer.save_model(str(final_path))
    tokenizer.save_pretrained(str(final_path))
    print(f"  Saved to: {final_path}")

    print("\nFine-tuning complete!")
    print("Next step: run python evaluation/compare_models.py")


if __name__ == "__main__":
    main()
