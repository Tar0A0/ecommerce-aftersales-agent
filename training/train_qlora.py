from __future__ import annotations

import gc
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
WORKDIR = Path(__file__).resolve().parent
DATA_DIR = WORKDIR / "data"
OUTPUT_DIR = WORKDIR / "output"
ADAPTER_DIR = OUTPUT_DIR / "lora_adapter"
MERGED_DIR = OUTPUT_DIR / "merged_hf"
GGUF_PATH = OUTPUT_DIR / "aftersales-qwen-1.5b-q8_0.gguf"
METRICS_PATH = OUTPUT_DIR / "training_metrics.json"
MAX_SEQ_LENGTH = 1536
EPOCHS = 2


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _tokenize_assistant_only(
    messages: list[dict[str, str]],
    tokenizer: AutoTokenizer,
    max_length: int = MAX_SEQ_LENGTH,
) -> dict[str, list[int]]:
    """Tokenizes chat messages and masks non-assistant tokens with -100."""
    prompt_msgs = messages[:-1]
    assert messages[-1]["role"] == "assistant", "Last message must be assistant"

    prompt_text = tokenizer.apply_chat_template(
        prompt_msgs, tokenize=False, add_generation_prompt=True
    )
    full_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    if len(full_ids) > max_length:
        # Truncating would cut the end of the answer, the part being taught.
        raise ValueError(f"{len(full_ids)} tokens > {max_length}: {messages[-2]['content'][:60]}")

    labels = list(full_ids)
    mask_len = min(len(prompt_ids), len(labels))
    for i in range(mask_len):
        labels[i] = -100

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }


def _make_collator(pad_token_id: int):
    def collate(features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [pad_token_id] * pad_len)
            attention_mask.append(f["attention_mask"] + [0] * pad_len)
            labels.append(f["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for QLoRA training.")

    gpu_name = torch.cuda.get_device_name(0)
    print(f"[INFO] GPU: {gpu_name} | Base model: {BASE_MODEL}")
    torch.cuda.reset_peak_memory_stats()
    start_time = time.perf_counter()

    train_rows = _load_jsonl(DATA_DIR / "sft_train.jsonl")
    val_rows = _load_jsonl(DATA_DIR / "sft_val.jsonl")
    print(f"[INFO] Loaded train={len(train_rows)}, val={len(val_rows)}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = Dataset.from_list(
        [_tokenize_assistant_only(r["messages"], tokenizer) for r in train_rows]
    )
    val_ds = Dataset.from_list(
        [_tokenize_assistant_only(r["messages"], tokenizer) for r in val_rows]
    )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)
    trainable_params, total_params = model.get_nb_trainable_parameters()
    trainable_pct = round(100.0 * trainable_params / total_params, 3)
    print(
        f"[INFO] Trainable params: {trainable_params:,} / {total_params:,} ({trainable_pct}%)"
    )

    # Evaluate before training for genuine loss before/after curve.
    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR / "trainer_tmp"),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=4,
        group_by_length=True,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        eval_strategy="epoch",
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        seed=42,
        dataloader_pin_memory=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=_make_collator(tokenizer.pad_token_id),
    )

    pre_eval = trainer.evaluate()
    pre_eval_loss = round(float(pre_eval["eval_loss"]), 4)
    print(f"[INFO] Pre-training eval_loss: {pre_eval_loss}")

    train_result = trainer.train()
    post_eval = trainer.evaluate()
    post_eval_loss = round(float(post_eval["eval_loss"]), 4)
    train_loss = round(float(train_result.training_loss), 4)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    duration_sec = round(time.perf_counter() - start_time, 1)

    epoch_eval_losses = [
        {
            "epoch": round(float(entry["epoch"]), 2),
            "eval_loss": round(float(entry["eval_loss"]), 4),
        }
        for entry in trainer.state.log_history
        if "eval_loss" in entry
    ]

    print(
        f"[DONE] train_loss={train_loss}, eval_loss: {pre_eval_loss} -> {post_eval_loss}, "
        f"peak_vram={peak_vram_gb} GB, duration={duration_sec}s"
    )

    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ADAPTER_DIR))
    tokenizer.save_pretrained(str(ADAPTER_DIR))

    # Free GPU before merging in FP16 on CPU.
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()

    print("[INFO] Merging LoRA adapter into base FP16 model on CPU...")
    base_cpu = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=torch.float16, device_map="cpu"
    )
    merged = PeftModel.from_pretrained(base_cpu, str(ADAPTER_DIR))
    merged = merged.merge_and_unload()
    MERGED_DIR.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(MERGED_DIR), safe_serialization=True)
    tokenizer.save_pretrained(str(MERGED_DIR))
    del merged, base_cpu
    gc.collect()

    print(f"[INFO] Converting merged model to GGUF (q8_0): {GGUF_PATH}")
    subprocess.run(
        [
            sys.executable,
            "/opt/llama.cpp/convert_hf_to_gguf.py",
            str(MERGED_DIR),
            "--outfile",
            str(GGUF_PATH),
            "--outtype",
            "q8_0",
        ],
        check=True,
    )
    gguf_size_mb = round(GGUF_PATH.stat().st_size / (1024**2), 1)

    metrics = {
        "base_model": BASE_MODEL,
        "output_gguf": str(GGUF_PATH.name),
        "gguf_size_mb": gguf_size_mb,
        "quant_type": "q8_0",
        "lora_r": 16,
        "lora_alpha": 32,
        "epochs": EPOCHS,
        "learning_rate": 2e-4,
        "max_seq_length": MAX_SEQ_LENGTH,
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": trainable_pct,
        "pre_eval_loss": pre_eval_loss,
        "train_loss": train_loss,
        "post_eval_loss": post_eval_loss,
        "eval_loss_history": epoch_eval_losses,
        "peak_vram_gb": peak_vram_gb,
        "duration_sec": duration_sec,
        "gpu_name": gpu_name,
    }
    METRICS_PATH.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[SUCCESS] Metrics saved to {METRICS_PATH} | GGUF={gguf_size_mb} MB")


if __name__ == "__main__":
    main()
