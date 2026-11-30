from __future__ import annotations

import re
from typing import Any

from .layers import last_layer_indices, qwen3_lora_kwargs


def quantization_config(model_config: dict[str, Any]) -> Any:
    """Build the fixed NF4 configuration without loading model weights."""
    import torch
    from transformers import BitsAndBytesConfig

    quant = model_config["quantization"]
    if quant.get("quant_type") != "nf4":
        raise ValueError("only NF4 quantization is supported")
    if quant.get("compute_dtype") != "bfloat16":
        raise ValueError("only bfloat16 compute is supported")
    return BitsAndBytesConfig(
        load_in_4bit=bool(quant.get("load_in_4bit", True)),
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=bool(quant.get("use_double_quant", True)),
    )


def load_tokenizer(model_config: dict[str, Any], *, local_files_only: bool = False) -> Any:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_config["name_or_path"],
        revision=model_config.get("revision"),
        local_files_only=local_files_only,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_quantized_model(
    model_config: dict[str, Any], *, local_files_only: bool = False
) -> Any:
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_config["name_or_path"],
        revision=model_config.get("revision"),
        local_files_only=local_files_only,
        quantization_config=quantization_config(model_config),
        dtype=torch.bfloat16,
    )
    expected_layers = int(model_config["num_hidden_layers"])
    if model.config.num_hidden_layers != expected_layers:
        raise ValueError(
            f"expected {expected_layers} layers, model has {model.config.num_hidden_layers}"
        )
    return model


def attach_lora(
    model: Any,
    *,
    last_layers: int,
    total_layers: int,
    lora_config: dict[str, Any],
    gradient_checkpointing: bool = True,
) -> Any:
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if last_layers == 0:
        raise ValueError("the base condition cannot be trained")
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=gradient_checkpointing
    )
    kwargs = qwen3_lora_kwargs(
        last_layers,
        total_layers=total_layers,
        rank=int(lora_config["rank"]),
        alpha=int(lora_config["alpha"]),
        dropout=float(lora_config["dropout"]),
        bias=str(lora_config["bias"]),
        target_modules=tuple(lora_config["target_modules"]),
    )
    model = get_peft_model(model, LoraConfig(**kwargs))
    validate_trainable_layers(model, total_layers=total_layers, last_layers=last_layers)
    model.config.use_cache = False
    return model


def validate_trainable_layers(model: Any, *, total_layers: int, last_layers: int) -> None:
    expected = set(last_layer_indices(total_layers, last_layers))
    found: set[int] = set()
    unexpected: list[str] = []
    pattern = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        match = pattern.search(name)
        if "lora_" not in name or match is None:
            unexpected.append(name)
            continue
        found.add(int(match.group(1)))
    if unexpected:
        raise ValueError(f"unexpected trainable parameters: {unexpected[:5]}")
    if found != expected:
        raise ValueError(f"LoRA layers mismatch: expected {sorted(expected)}, got {sorted(found)}")

