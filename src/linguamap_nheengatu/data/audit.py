from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path

from .manifest import CORPUS_FILES
from .records import CorpusValidationError, TranslationPair, duplicate_values, load_jsonl


def _article_id(record: TranslationPair) -> str | None:
    if record.grupo != "constituicao" or not record.id.startswith("art"):
        return None
    return record.id.split(".", maxsplit=1)[0]


def _speech_holdout(record: TranslationPair) -> str | None:
    if record.grupo != "refubium_fala" or not record.id.startswith("ref_"):
        return None
    parts = record.id.split("_")
    # task + speaker pair identify the held-out Refubium session group.
    return "_".join(parts[1:4]) if len(parts) >= 4 else record.id


def _length_summary(records: list[TranslationPair], field: str) -> dict[str, float | int]:
    lengths = sorted(len(getattr(record, field).split()) for record in records)
    p95_index = min(len(lengths) - 1, int(len(lengths) * 0.95))
    return {
        "median_words": statistics.median(lengths),
        "p95_words": lengths[p95_index],
        "max_words": max(lengths),
    }


def audit_corpus(data_dir: Path) -> dict[str, object]:
    datasets: dict[str, list[TranslationPair]] = {}
    for expected in CORPUS_FILES:
        path = data_dir / expected.name
        if not path.is_file():
            raise CorpusValidationError(f"missing corpus file: {path}")
        records = load_jsonl(path)
        if len(records) != expected.records:
            raise CorpusValidationError(
                f"{expected.name}: expected {expected.records} records, got {len(records)}"
            )
        duplicate_ids = duplicate_values(record.id for record in records)
        duplicate_pairs = duplicate_values(f"{record.src}\0{record.tgt}" for record in records)
        if duplicate_ids:
            raise CorpusValidationError(f"{expected.name}: duplicate ids: {sorted(duplicate_ids)[:5]}")
        if duplicate_pairs:
            raise CorpusValidationError(f"{expected.name}: duplicate translation pairs")
        datasets[expected.name] = records

    names = list(datasets)
    for index, left_name in enumerate(names):
        left = datasets[left_name]
        left_ids = {record.id for record in left}
        left_pairs = {(record.src, record.tgt) for record in left}
        for right_name in names[index + 1 :]:
            right = datasets[right_name]
            if left_ids.intersection(record.id for record in right):
                raise CorpusValidationError(f"id overlap: {left_name} and {right_name}")
            if left_pairs.intersection((record.src, record.tgt) for record in right):
                raise CorpusValidationError(f"pair overlap: {left_name} and {right_name}")

    train = datasets["train.por-yrl.jsonl"]
    evaluation = [
        record
        for name, records in datasets.items()
        if name != "train.por-yrl.jsonl"
        for record in records
    ]
    train_articles = {_article_id(record) for record in train} - {None}
    eval_articles = {_article_id(record) for record in evaluation} - {None}
    if train_articles.intersection(eval_articles):
        raise CorpusValidationError("Constitution article leakage between train and evaluation")

    train_speech = {_speech_holdout(record) for record in train} - {None}
    eval_speech = {_speech_holdout(record) for record in evaluation} - {None}
    if train_speech.intersection(eval_speech):
        raise CorpusValidationError("speech session-group leakage between train and evaluation")

    report: dict[str, object] = {
        "files": {},
        "train_groups": dict(sorted(Counter(record.grupo for record in train).items())),
        "leakage": {
            "exact_ids": 0,
            "exact_pairs": 0,
            "constitution_articles_train_vs_evaluation": 0,
            "speech_session_groups_train_vs_evaluation": 0,
        },
    }
    file_reports: dict[str, object] = {}
    for name, records in datasets.items():
        file_reports[name] = {
            "records": len(records),
            "source_length": _length_summary(records, "src"),
            "target_length": _length_summary(records, "tgt"),
        }
    report["files"] = file_reports
    return report


def write_audit_report(data_dir: Path, output: Path) -> dict[str, object]:
    report = audit_corpus(data_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report

