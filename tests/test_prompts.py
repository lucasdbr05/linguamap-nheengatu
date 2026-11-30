import pytest

from linguamap_nheengatu.training.prompts import (
    encode_supervised_example,
    translation_messages,
)


class FakeTokenizer:
    def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
        prompt = [10, 11, 12]
        if add_generation_prompt:
            return prompt
        assert messages[-1]["role"] == "assistant"
        return prompt + [20, 21, 2]


class DictByDefaultTokenizer(FakeTokenizer):
    def apply_chat_template(self, messages, *, add_generation_prompt, return_dict=True, **kwargs):
        assert return_dict is False
        return super().apply_chat_template(
            messages, add_generation_prompt=add_generation_prompt, **kwargs
        )


def test_translation_messages_are_forward_only() -> None:
    messages = translation_messages("Bom dia", "Puranga ara")
    assert "portugues para o nheengatu" in messages[1]["content"]
    assert messages[-1] == {"role": "assistant", "content": "Puranga ara"}


def test_supervised_encoding_masks_prompt() -> None:
    encoded = encode_supervised_example(FakeTokenizer(), "Bom dia", "Puranga ara")
    assert encoded["input_ids"] == [10, 11, 12, 20, 21, 2]
    assert encoded["labels"] == [-100, -100, -100, 20, 21, 2]
    assert encoded["attention_mask"] == [1] * 6


def test_supervised_encoding_requests_raw_token_ids() -> None:
    encoded = encode_supervised_example(DictByDefaultTokenizer(), "Bom dia", "Puranga ara")
    assert encoded["labels"] == [-100, -100, -100, 20, 21, 2]


def test_supervised_encoding_rejects_overflow() -> None:
    with pytest.raises(ValueError, match="exceeding max_length"):
        encode_supervised_example(FakeTokenizer(), "Bom dia", "Puranga ara", max_length=5)

