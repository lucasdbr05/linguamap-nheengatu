from __future__ import annotations


QWEN3_4B_LAYERS = 36
LORA_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def last_layer_indices(total_layers: int, last_layers: int) -> tuple[int, ...]:
    if total_layers <= 0:
        raise ValueError("total_layers must be positive")
    if last_layers < 0 or last_layers > total_layers:
        raise ValueError("last_layers must be between zero and total_layers")
    return tuple(range(total_layers - last_layers, total_layers))


def qwen3_lora_kwargs(last_layers: int) -> dict[str, object]:
    """Return PEFT arguments without importing GPU dependencies.

    A value of zero represents the untuned baseline and is therefore rejected.
    """
    indices = last_layer_indices(QWEN3_4B_LAYERS, last_layers)
    if not indices:
        raise ValueError("the baseline does not have a LoRA configuration")
    return {
        "r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "target_modules": list(LORA_TARGET_MODULES),
        "layers_to_transform": list(indices),
        "layers_pattern": "layers",
    }

