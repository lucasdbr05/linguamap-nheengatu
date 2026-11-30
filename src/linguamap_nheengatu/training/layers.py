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


def qwen3_lora_kwargs(
    last_layers: int,
    *,
    total_layers: int = QWEN3_4B_LAYERS,
    rank: int = 16,
    alpha: int = 32,
    dropout: float = 0.05,
    bias: str = "none",
    target_modules: tuple[str, ...] = LORA_TARGET_MODULES,
) -> dict[str, object]:
    """Return PEFT arguments without importing GPU dependencies.

    A value of zero represents the untuned baseline and is therefore rejected.
    """
    indices = last_layer_indices(total_layers, last_layers)
    if not indices:
        raise ValueError("the baseline does not have a LoRA configuration")
    return {
        "r": rank,
        "lora_alpha": alpha,
        "lora_dropout": dropout,
        "bias": bias,
        "task_type": "CAUSAL_LM",
        "target_modules": list(target_modules),
        "layers_to_transform": list(indices),
        "layers_pattern": "layers",
    }

