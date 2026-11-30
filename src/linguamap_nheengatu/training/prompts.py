from __future__ import annotations

from typing import Any


SYSTEM_PROMPT = (
    "Voce e um tradutor. Produza somente a traducao solicitada, sem explicacoes."
)


def translation_messages(source: str, target: str | None = None) -> list[dict[str, str]]:
    source = source.strip()
    if not source:
        raise ValueError("source must not be empty")
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Traduza do portugues para o nheengatu:\n\n{source}",
        },
    ]
    if target is not None:
        target = target.strip()
        if not target:
            raise ValueError("target must not be empty")
        messages.append({"role": "assistant", "content": target})
    return messages


def encode_supervised_example(
    tokenizer: Any, source: str, target: str, *, max_length: int = 512
) -> dict[str, list[int]]:
    """Encode one chat example and mask every non-assistant token.

    Qwen's chat template is used both for the prompt-only and complete sequence.
    Requiring an identical prefix protects training from template drift.
    """
    # Transformers 5 returns a BatchEncoding by default; requesting the raw
    # token list keeps prefix comparison stable across supported versions.
    common = {"tokenize": True, "return_dict": False, "enable_thinking": False}
    prompt_ids = tokenizer.apply_chat_template(
        translation_messages(source), add_generation_prompt=True, **common
    )
    full_ids = tokenizer.apply_chat_template(
        translation_messages(source, target), add_generation_prompt=False, **common
    )
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("chat template produced incompatible prompt and full-sequence prefixes")
    if len(full_ids) > max_length:
        raise ValueError(
            f"encoded example has {len(full_ids)} tokens, exceeding max_length={max_length}"
        )
    return {
        "input_ids": list(full_ids),
        "attention_mask": [1] * len(full_ids),
        "labels": [-100] * len(prompt_ids) + list(full_ids[len(prompt_ids) :]),
    }

