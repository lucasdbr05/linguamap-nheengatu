from __future__ import annotations

import json
from pathlib import Path

import pytest

from linguamap_nheengatu.evaluation import (
    consolidate_seed_metrics,
    macro_metrics,
    score_translations,
)
from linguamap_nheengatu.experiments import select_ablation


def test_macro_is_unweighted_across_domains() -> None:
    result = macro_metrics(
        {
            "const": {"chrf_pp": 80.0, "spbleu": 30.0},
            "fala": {"chrf_pp": 20.0, "spbleu": 10.0},
        }
    )
    assert result == {"macro_chrf_pp": 50.0, "macro_spbleu": 20.0}


def test_metric_signatures_fix_chrfpp_and_flores200() -> None:
    pytest.importorskip("sentencepiece")
    try:
        result = score_translations(["puranga ara"], ["puranga ara"])
    except Exception as exc:
        pytest.skip(f"FLORES tokenizer is not cached: {exc}")
    assert result["chrf_pp"] == pytest.approx(100.0)
    assert "flores200" in result["spbleu_signature"]


def test_three_seed_consolidation_reports_sample_std() -> None:
    result = consolidate_seed_metrics(
        [
            {"condition": "selected", "seed": 13, "macro_chrf_pp": 10, "macro_spbleu": 5},
            {"condition": "selected", "seed": 42, "macro_chrf_pp": 20, "macro_spbleu": 6},
            {"condition": "selected", "seed": 101, "macro_chrf_pp": 30, "macro_spbleu": 7},
        ]
    )
    assert result["selected"]["macro_chrf_pp"]["mean"] == 20
    assert result["selected"]["macro_chrf_pp"]["std"] == 10


def test_ablation_uses_spbleu_only_as_tie_breaker(tmp_path: Path) -> None:
    for layer, chrf, bleu in ((1, 50.0, 10.0), (2, 50.0, 20.0)):
        path = tmp_path / f"layers-{layer}" / "seed-13" / "evaluations" / "epoch-1"
        path.mkdir(parents=True)
        (path / "metrics.json").write_text(
            json.dumps({"macro_chrf_pp": chrf, "macro_spbleu": bleu}), encoding="utf-8"
        )
    result = select_ablation(tmp_path, layers=[1, 2], epochs=[1])
    assert result["selection"]["last_layers"] == 2
