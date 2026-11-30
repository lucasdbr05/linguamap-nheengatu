from __future__ import annotations

import json
from pathlib import Path

import pytest

from linguamap_nheengatu.data.audit import audit_corpus
from linguamap_nheengatu.data.manifest import CORPUS_FILES
from linguamap_nheengatu.data.records import CorpusValidationError, TranslationPair


def _record(identifier: str, group: str = "treebank_ud") -> dict[str, str]:
    return {
        "src_lang": "por_Latn",
        "tgt_lang": "yrl_Latn",
        "src": f"fonte {identifier}",
        "tgt": f"alvo {identifier}",
        "grupo": group,
        "id": identifier,
    }


def test_record_contract_rejects_wrong_direction() -> None:
    value = _record("x1")
    value["src_lang"] = "eng_Latn"
    with pytest.raises(CorpusValidationError, match="expected por_Latn"):
        TranslationPair.from_mapping(value, location="fixture")


def test_record_contract_rejects_empty_text() -> None:
    value = _record("x1")
    value["tgt"] = "  "
    with pytest.raises(CorpusValidationError, match="must not be empty"):
        TranslationPair.from_mapping(value, location="fixture")


def test_audit_rejects_wrong_manifest_count(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for item in CORPUS_FILES:
        (tmp_path / item.name).write_text(
            json.dumps(_record(item.name)) + "\n", encoding="utf-8"
        )
    with pytest.raises(CorpusValidationError, match="expected 8880 records"):
        audit_corpus(tmp_path)

