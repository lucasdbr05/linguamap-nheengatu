from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .evaluation import consolidate_seed_metrics, write_json


@dataclass(frozen=True, slots=True)
class LocalTask:
    name: str
    args: tuple[str, ...]
    log_path: Path


def run_local_tasks(tasks: Sequence[LocalTask], gpu_ids: Sequence[int]) -> None:
    if not gpu_ids:
        raise ValueError("at least one GPU id is required")
    queue = list(tasks)
    running: dict[int, tuple[LocalTask, subprocess.Popen[str], Any]] = {}
    while queue or running:
        for gpu in gpu_ids:
            if gpu in running or not queue:
                continue
            task = queue.pop(0)
            task.log_path.parent.mkdir(parents=True, exist_ok=True)
            stream = task.log_path.open("a", encoding="utf-8")
            environment = os.environ.copy()
            environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
            command = [sys.executable, "-m", "linguamap_nheengatu.cli", *task.args]
            process = subprocess.Popen(
                command, env=environment, stdout=stream, stderr=subprocess.STDOUT, text=True
            )
            running[gpu] = (task, process, stream)
        failed: tuple[LocalTask, int] | None = None
        for gpu, (task, process, stream) in list(running.items()):
            status = process.poll()
            if status is None:
                continue
            stream.close()
            del running[gpu]
            if status != 0:
                failed = (task, status)
                break
        if failed:
            for _, process, stream in running.values():
                process.terminate()
                stream.close()
            raise RuntimeError(
                f"task {failed[0].name} failed with exit code {failed[1]}; "
                f"see {failed[0].log_path}"
            )
        if running:
            time.sleep(1)


def checkpoint_paths(run_dir: Path) -> list[Path]:
    return sorted(
        run_dir.glob("checkpoint-*"),
        key=lambda path: int(path.name.removeprefix("checkpoint-")),
    )


def select_ablation(runs_dir: Path, *, layers: Sequence[int], epochs: Sequence[int]) -> dict[str, Any]:
    candidates: list[dict[str, Any]] = []
    for layer_count in layers:
        for epoch in epochs:
            path = (
                runs_dir / f"layers-{layer_count}" / "seed-13" / "evaluations"
                / f"epoch-{epoch}" / "metrics.json"
            )
            metric = json.loads(path.read_text(encoding="utf-8"))
            candidates.append({"last_layers": layer_count, "epochs": epoch, **metric})
    best = max(
        candidates,
        key=lambda value: (float(value["macro_chrf_pp"]), float(value["macro_spbleu"])),
    )
    result = {"selection": best, "candidates": candidates}
    write_json(runs_dir / "ablation_summary.json", result)
    return result


def summarize_confirmation(runs_dir: Path) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    for path in runs_dir.glob("*/seed-*/evaluation/metrics.json"):
        condition = path.parents[2].name
        seed = int(path.parents[1].name.removeprefix("seed-"))
        metric = json.loads(path.read_text(encoding="utf-8"))
        entries.append({"condition": condition, "seed": seed, **metric})
    base_path = runs_dir / "base" / "evaluation" / "metrics.json"
    if base_path.is_file():
        entries.append(
            {"condition": "base", "seed": None, **json.loads(base_path.read_text(encoding="utf-8"))}
        )
    summary = consolidate_seed_metrics(entries)
    write_json(runs_dir / "confirmation_summary.json", summary)
    return summary
