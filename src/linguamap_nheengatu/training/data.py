from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from ..data.records import TranslationPair
from .prompts import encode_supervised_example


@dataclass(frozen=True, slots=True)
class TokenizationResult:
    examples: list[dict[str, list[int]]]
    excluded: list[dict[str, object]]


def tokenize_records(
    tokenizer: Any,
    records: Sequence[TranslationPair],
    *,
    max_length: int,
) -> TokenizationResult:
    examples: list[dict[str, list[int]]] = []
    excluded: list[dict[str, object]] = []
    for record in records:
        try:
            encoded = encode_supervised_example(
                tokenizer, record.src, record.tgt, max_length=max_length
            )
        except ValueError as exc:
            if "exceeding max_length" not in str(exc):
                raise
            excluded.append({"id": record.id, "reason": str(exc)})
            continue
        encoded["record_id"] = record.id  # type: ignore[assignment]
        examples.append(encoded)
    if not examples:
        raise ValueError("tokenization excluded every training example")
    return TokenizationResult(examples, excluded)


def write_tokenization_report(
    path: Path, result: TokenizationResult, *, total_records: int, max_length: int
) -> dict[str, object]:
    report: dict[str, object] = {
        "total_records": total_records,
        "included_records": len(result.examples),
        "excluded_records": len(result.excluded),
        "max_length": max_length,
        "excluded": result.excluded,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


class TranslationDataset:
    def __init__(self, examples: Sequence[dict[str, Any]]) -> None:
        self.examples = list(examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        example = self.examples[index]
        return {key: value for key, value in example.items() if key != "record_id"}


class MaskedCausalCollator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: Sequence[dict[str, list[int]]]) -> dict[str, Any]:
        import torch

        max_length = max(len(feature["input_ids"]) for feature in features)

        def padded(key: str, pad_value: int) -> list[list[int]]:
            return [
                feature[key] + [pad_value] * (max_length - len(feature[key]))
                for feature in features
            ]

        return {
            "input_ids": torch.tensor(padded("input_ids", self.pad_token_id), dtype=torch.long),
            "attention_mask": torch.tensor(padded("attention_mask", 0), dtype=torch.long),
            "labels": torch.tensor(padded("labels", -100), dtype=torch.long),
        }
