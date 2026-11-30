from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


REQUIRED_FIELDS = frozenset({"src_lang", "tgt_lang", "src", "tgt", "grupo", "id"})


class CorpusValidationError(ValueError):
    """Raised when a corpus record violates the fixed data contract."""


@dataclass(frozen=True, slots=True)
class TranslationPair:
    src_lang: str
    tgt_lang: str
    src: str
    tgt: str
    grupo: str
    id: str

    @classmethod
    def from_mapping(cls, value: dict[str, Any], *, location: str) -> "TranslationPair":
        missing = REQUIRED_FIELDS.difference(value)
        if missing:
            raise CorpusValidationError(f"{location}: missing fields {sorted(missing)}")

        fields = {name: value[name] for name in REQUIRED_FIELDS}
        for name, field_value in fields.items():
            if not isinstance(field_value, str):
                raise CorpusValidationError(f"{location}: {name} must be a string")
            if not field_value.strip():
                raise CorpusValidationError(f"{location}: {name} must not be empty")

        if fields["src_lang"] != "por_Latn" or fields["tgt_lang"] != "yrl_Latn":
            raise CorpusValidationError(
                f"{location}: expected por_Latn -> yrl_Latn, got "
                f"{fields['src_lang']} -> {fields['tgt_lang']}"
            )
        return cls(**fields)


def load_jsonl(path: Path) -> list[TranslationPair]:
    records: list[TranslationPair] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise CorpusValidationError(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(value, dict):
                raise CorpusValidationError(f"{path}:{line_number}: expected a JSON object")
            records.append(
                TranslationPair.from_mapping(value, location=f"{path}:{line_number}")
            )
    return records


def duplicate_values(values: Iterable[str]) -> set[str]:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for value in values:
        if value in seen:
            duplicates.add(value)
        seen.add(value)
    return duplicates

