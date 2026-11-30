import pytest

from linguamap_nheengatu.training.layers import last_layer_indices, qwen3_lora_kwargs


def test_last_three_qwen_layers_are_33_to_35() -> None:
    assert last_layer_indices(36, 3) == (33, 34, 35)


def test_all_layers_are_selected_in_order() -> None:
    assert last_layer_indices(4, 4) == (0, 1, 2, 3)


@pytest.mark.parametrize("last_layers", [-1, 37])
def test_invalid_layer_count_is_rejected(last_layers: int) -> None:
    with pytest.raises(ValueError):
        last_layer_indices(36, last_layers)


def test_peft_kwargs_limit_adapters_to_selected_layers() -> None:
    kwargs = qwen3_lora_kwargs(3)
    assert kwargs["layers_to_transform"] == [33, 34, 35]
    assert kwargs["layers_pattern"] == "layers"
    assert "q_proj" in kwargs["target_modules"]
    assert "down_proj" in kwargs["target_modules"]

