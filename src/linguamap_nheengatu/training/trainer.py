from __future__ import annotations

import json
import platform
import subprocess
from pathlib import Path
from typing import Any

from ..data.records import load_jsonl
from .data import (
    MaskedCausalCollator,
    TranslationDataset,
    tokenize_records,
    write_tokenization_report,
)
from .model import attach_lora, load_quantized_model, load_tokenizer


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def latest_checkpoint(output_dir: Path) -> Path | None:
    candidates: list[tuple[int, Path]] = []
    for path in output_dir.glob("checkpoint-*"):
        try:
            candidates.append((int(path.name.removeprefix("checkpoint-")), path))
        except ValueError:
            continue
    return max(candidates, default=(0, None))[1]


def train_adapter(
    *,
    model_config: dict[str, Any],
    lora_config: dict[str, Any],
    training_config: dict[str, Any],
    train_path: Path,
    output_dir: Path,
    last_layers: int,
    epochs: int,
    seed: int,
    resume: bool = True,
    max_steps: int = -1,
    local_files_only: bool = True,
) -> dict[str, Any]:
    from transformers import Trainer, TrainingArguments, set_seed

    completed_manifest = output_dir / "run_manifest.json"
    if resume and max_steps == -1 and completed_manifest.is_file():
        return json.loads(completed_manifest.read_text(encoding="utf-8"))

    set_seed(seed)
    tokenizer = load_tokenizer(model_config, local_files_only=local_files_only)
    records = load_jsonl(train_path)
    tokenized = tokenize_records(
        tokenizer, records, max_length=int(model_config["max_length"])
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    token_report = write_tokenization_report(
        output_dir / "tokenization.json",
        tokenized,
        total_records=len(records),
        max_length=int(model_config["max_length"]),
    )

    model = load_quantized_model(model_config, local_files_only=local_files_only)
    model = attach_lora(
        model,
        last_layers=last_layers,
        total_layers=int(model_config["num_hidden_layers"]),
        lora_config=lora_config,
        gradient_checkpointing=bool(training_config["gradient_checkpointing"]),
    )
    per_device = int(training_config["per_device_batch_size"])
    effective = int(training_config["effective_batch_size"])
    if effective % per_device:
        raise ValueError("effective_batch_size must be divisible by per_device_batch_size")
    arguments = TrainingArguments(
        output_dir=str(output_dir),
        do_train=True,
        per_device_train_batch_size=per_device,
        gradient_accumulation_steps=effective // per_device,
        num_train_epochs=float(epochs),
        max_steps=max_steps,
        learning_rate=float(training_config["learning_rate"]),
        lr_scheduler_type=str(training_config["lr_scheduler_type"]),
        optim=str(training_config["optimizer"]),
        bf16=True,
        gradient_checkpointing=bool(training_config["gradient_checkpointing"]),
        save_strategy=str(training_config["save_strategy"]),
        logging_strategy="steps",
        logging_steps=10,
        logging_first_step=True,
        report_to="none",
        seed=seed,
        data_seed=seed,
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=TranslationDataset(tokenized.examples),
        data_collator=MaskedCausalCollator(tokenizer.pad_token_id),
    )
    checkpoint = latest_checkpoint(output_dir) if resume else None
    result = trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    trainer.save_model(str(output_dir / "final-adapter"))
    trainer.save_state()

    import bitsandbytes
    import peft
    import torch
    import transformers

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    manifest: dict[str, Any] = {
        "condition": {"last_layers": last_layers, "epochs": epochs, "seed": seed},
        "model": model_config,
        "lora": lora_config,
        "training": training_config,
        "tokenization": token_report,
        "trainable_parameters": trainable,
        "total_parameters": total,
        "train_result": result.metrics,
        "git_commit": _git_commit(),
        "python": platform.python_version(),
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "bitsandbytes": bitsandbytes.__version__,
        },
        "gpu": {
            "name": torch.cuda.get_device_name(),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        },
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest

