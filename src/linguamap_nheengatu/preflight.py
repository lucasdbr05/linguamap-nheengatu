from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from .data.audit import audit_corpus
from .data.records import load_jsonl
from .training.data import tokenize_records
from .training.model import load_quantized_model, load_tokenizer, quantization_config


def run_preflight(
    *,
    model_config: dict[str, Any],
    data_dir: Path,
    output: Path,
    local_files_only: bool,
) -> dict[str, Any]:
    import bitsandbytes
    import torch
    import transformers
    from huggingface_hub import snapshot_download

    required_env = {name: os.environ.get(name) for name in ("HF_HOME", "UV_CACHE_DIR", "SACREBLEU")}
    missing = [name for name, value in required_env.items() if not value]
    if missing:
        raise RuntimeError(f"persistent cache variables are not set: {', '.join(missing)}")
    for value in required_env.values():
        assert value is not None
        Path(value).mkdir(parents=True, exist_ok=True)

    snapshot = snapshot_download(
        repo_id=str(model_config["name_or_path"]),
        revision=model_config.get("revision"),
        local_files_only=local_files_only,
    )
    corpus = audit_corpus(data_dir)
    tokenizer = load_tokenizer(model_config, local_files_only=local_files_only)
    train = load_jsonl(data_dir / "train.por-yrl.jsonl")
    tokenized = tokenize_records(
        tokenizer, train, max_length=int(model_config["max_length"])
    )
    quant = quantization_config(model_config)
    model = load_quantized_model(model_config, local_files_only=True)
    model_check = {
        "snapshot": snapshot,
        "revision": model_config.get("revision"),
        "layers": model.config.num_hidden_layers,
        "memory_footprint_bytes": model.get_memory_footprint(),
    }
    del model
    torch.cuda.empty_cache()
    disk = shutil.disk_usage(output.parent.resolve())
    report: dict[str, Any] = {
        "environment": required_env,
        "gpu": {
            "available": torch.cuda.is_available(),
            "count": torch.cuda.device_count(),
            "devices": [
                {
                    "name": torch.cuda.get_device_name(index),
                    "capability": list(torch.cuda.get_device_capability(index)),
                }
                for index in range(torch.cuda.device_count())
            ],
        },
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "bitsandbytes": bitsandbytes.__version__,
        },
        "quantization": quant.to_dict(),
        "model": model_check,
        "corpus": corpus,
        "tokenization": {
            "total_records": len(train),
            "included_records": len(tokenized.examples),
            "excluded_records": len(tokenized.excluded),
            "excluded": tokenized.excluded,
        },
        "disk_free_bytes": disk.free,
    }
    if not report["gpu"]["available"]:
        raise RuntimeError("CUDA GPU is not available")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
