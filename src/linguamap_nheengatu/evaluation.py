from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any, Iterable, Sequence

from .data.records import TranslationPair
from .training.prompts import translation_messages


def score_translations(hypotheses: Sequence[str], references: Sequence[str]) -> dict[str, Any]:
    if not hypotheses or len(hypotheses) != len(references):
        raise ValueError("hypotheses and references must have the same non-zero length")
    from sacrebleu.metrics import BLEU, CHRF

    chrf = CHRF(char_order=6, word_order=2, beta=2, lowercase=False)
    bleu = BLEU(tokenize="flores200", lowercase=False, smooth_method="exp")
    chrf_score = chrf.corpus_score(list(hypotheses), [list(references)])
    bleu_score = bleu.corpus_score(list(hypotheses), [list(references)])
    return {
        "chrf_pp": chrf_score.score,
        "spbleu": bleu_score.score,
        "chrf_signature": str(chrf.get_signature()),
        "spbleu_signature": str(bleu.get_signature()),
        "sentences": len(hypotheses),
    }


def macro_metrics(split_metrics: dict[str, dict[str, Any]]) -> dict[str, float]:
    if not split_metrics:
        raise ValueError("at least one split is required")
    return {
        "macro_chrf_pp": statistics.fmean(
            float(metric["chrf_pp"]) for metric in split_metrics.values()
        ),
        "macro_spbleu": statistics.fmean(
            float(metric["spbleu"]) for metric in split_metrics.values()
        ),
    }


def generate_translations(
    model: Any,
    tokenizer: Any,
    records: Sequence[TranslationPair],
    *,
    max_new_tokens: int,
) -> list[str]:
    import torch

    model.eval()
    outputs: list[str] = []
    device = next(model.parameters()).device
    for record in records:
        prompt = tokenizer.apply_chat_template(
            translation_messages(record.src),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tokenizer(prompt, return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items()}
        prompt_length = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        outputs.append(
            tokenizer.decode(generated[0, prompt_length:], skip_special_tokens=True).strip()
        )
    return outputs


def write_predictions(
    path: Path, records: Sequence[TranslationPair], hypotheses: Sequence[str]
) -> None:
    if len(records) != len(hypotheses):
        raise ValueError("prediction count does not match record count")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for record, hypothesis in zip(records, hypotheses, strict=True):
            value = {
                "id": record.id,
                "source": record.src,
                "reference": record.tgt,
                "hypothesis": hypothesis,
            }
            stream.write(json.dumps(value, ensure_ascii=False) + "\n")


def consolidate_seed_metrics(entries: Iterable[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for entry in entries:
        grouped.setdefault(str(entry["condition"]), []).append(entry)
    result: dict[str, Any] = {}
    for condition, values in sorted(grouped.items()):
        summary: dict[str, Any] = {"n": len(values), "seeds": sorted(v.get("seed") for v in values)}
        for metric in ("macro_chrf_pp", "macro_spbleu"):
            scores = [float(value[metric]) for value in values]
            summary[metric] = {
                "mean": statistics.fmean(scores),
                "std": statistics.stdev(scores) if len(scores) > 1 else None,
                "values": scores,
            }
        result[condition] = summary
    return result


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def evaluate_adapter(
    *,
    model_config: dict[str, Any],
    data_dir: Path,
    split_files: dict[str, list[str]],
    output_dir: Path,
    adapter_path: Path | None,
    max_new_tokens: int,
    local_files_only: bool = True,
) -> dict[str, Any]:
    from peft import PeftModel

    from .data.records import load_jsonl
    from .training.model import load_quantized_model, load_tokenizer

    metrics_path = output_dir / "metrics.json"
    if metrics_path.is_file():
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    tokenizer = load_tokenizer(model_config, local_files_only=local_files_only)
    model = load_quantized_model(model_config, local_files_only=local_files_only)
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
    model.config.use_cache = True

    all_metrics: dict[str, dict[str, Any]] = {}
    for split_name, filenames in split_files.items():
        records = [
            record
            for filename in filenames
            for record in load_jsonl(data_dir / filename)
        ]
        hypotheses = generate_translations(
            model, tokenizer, records, max_new_tokens=max_new_tokens
        )
        write_predictions(output_dir / f"predictions_{split_name}.jsonl", records, hypotheses)
        all_metrics[split_name] = score_translations(
            hypotheses, [record.tgt for record in records]
        )
    result: dict[str, Any] = {
        "adapter": str(adapter_path) if adapter_path else None,
        "splits": all_metrics,
        **macro_metrics(all_metrics),
    }
    write_json(metrics_path, result)
    return result

