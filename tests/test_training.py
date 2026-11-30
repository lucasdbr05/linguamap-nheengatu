from __future__ import annotations

from dataclasses import dataclass

import pytest

from linguamap_nheengatu.data.records import TranslationPair
from linguamap_nheengatu.training.data import MaskedCausalCollator, tokenize_records
from linguamap_nheengatu.training.model import validate_trainable_layers


class LengthTokenizer:
    def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
        prompt = [1, 2]
        if add_generation_prompt:
            return prompt
        length = 10 if messages[-1]["content"] == "long" else 2
        return prompt + [3] * length


def _pair(identifier: str, target: str) -> TranslationPair:
    return TranslationPair("por_Latn", "yrl_Latn", "fonte", target, "treebank_ud", identifier)


def test_overflow_is_excluded_and_identified() -> None:
    result = tokenize_records(
        LengthTokenizer(), [_pair("ok", "short"), _pair("too-long", "long")], max_length=6
    )
    assert len(result.examples) == 1
    assert result.excluded[0]["id"] == "too-long"


def test_collator_masks_padding_in_labels() -> None:
    torch = pytest.importorskip("torch")
    collated = MaskedCausalCollator(99)(
        [
            {"input_ids": [1, 2], "attention_mask": [1, 1], "labels": [-100, 2]},
            {"input_ids": [3], "attention_mask": [1], "labels": [3]},
        ]
    )
    assert torch.equal(collated["input_ids"], torch.tensor([[1, 2], [3, 99]]))
    assert torch.equal(collated["attention_mask"], torch.tensor([[1, 1], [1, 0]]))
    assert torch.equal(collated["labels"], torch.tensor([[-100, 2], [3, -100]]))


@dataclass
class FakeParameter:
    requires_grad: bool


class FakeModel:
    def __init__(self, names: list[str]) -> None:
        self.names = names

    def named_parameters(self):
        for name in self.names:
            yield name, FakeParameter(True)


def test_actual_trainable_parameters_are_limited_to_selected_layers() -> None:
    model = FakeModel(
        [
            "base_model.model.model.layers.34.self_attn.q_proj.lora_A.default.weight",
            "base_model.model.model.layers.35.mlp.down_proj.lora_B.default.weight",
        ]
    )
    validate_trainable_layers(model, total_layers=36, last_layers=2)


def test_trainable_parameter_outside_selection_is_rejected() -> None:
    model = FakeModel(["base_model.model.model.layers.10.self_attn.q_proj.lora_A.default.weight"])
    with pytest.raises(ValueError, match="LoRA layers mismatch"):
        validate_trainable_layers(model, total_layers=36, last_layers=2)
