from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .config import load_yaml, require_mapping
from .data.audit import write_audit_report
from .data.prepare import prepare_corpus


MODEL_CONFIG = Path("configs/model.yaml")
DATA_CONFIG = Path("configs/data.yaml")
DATA_DIR = Path("data/nheengatu_mt")


def _common_model(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model-config", type=Path, default=MODEL_CONFIG)
    parser.add_argument("--allow-download", action="store_true")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="linguamap-nheengatu")
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare-data", help="download and validate NheengatuMT")
    prepare.add_argument("--output", type=Path, default=DATA_DIR)
    prepare.add_argument("--source-dir", type=Path)

    audit = commands.add_parser("audit-data", help="audit schema, counts, and leakage")
    audit.add_argument("--data-dir", type=Path, default=DATA_DIR)
    audit.add_argument("--output", type=Path, default=Path("artifacts/data_audit.json"))

    preflight = commands.add_parser("preflight", help="validate caches, GPU, corpus, and tokenizer")
    _common_model(preflight)
    preflight.add_argument("--data-dir", type=Path, default=DATA_DIR)
    preflight.add_argument("--output", type=Path, default=Path("artifacts/preflight.json"))

    train = commands.add_parser("train", help="train or resume one selective-LoRA adapter")
    _common_model(train)
    train.add_argument("--data-dir", type=Path, default=DATA_DIR)
    train.add_argument("--output-dir", type=Path, required=True)
    train.add_argument("--last-layers", type=int, required=True)
    train.add_argument("--epochs", type=int, required=True)
    train.add_argument("--seed", type=int, required=True)
    train.add_argument("--max-steps", type=int, default=-1, help=argparse.SUPPRESS)
    train.add_argument("--no-resume", action="store_true")

    evaluate = commands.add_parser("evaluate", help="generate translations and score a model")
    _common_model(evaluate)
    evaluate.add_argument("--data-dir", type=Path, default=DATA_DIR)
    evaluate.add_argument("--adapter", type=Path)
    evaluate.add_argument("--split", choices=("validation", "test"), required=True)
    evaluate.add_argument("--output-dir", type=Path, required=True)

    baseline = commands.add_parser("run-baseline", help="evaluate the untuned base model")
    _common_model(baseline)
    baseline.add_argument("--data-dir", type=Path, default=DATA_DIR)
    baseline.add_argument("--split", choices=("validation", "test"), default="validation")
    baseline.add_argument("--output-dir", type=Path, default=Path("runs/baseline"))

    ablation = commands.add_parser("run-ablation", help="run the 1-5 layer ablation locally")
    ablation.add_argument("--runs-dir", type=Path, default=Path("runs/ablation"))
    ablation.add_argument("--gpus", default="0,1")
    ablation.add_argument(
        "--config", type=Path, default=Path("configs/experiments/ablation.yaml")
    )

    confirmation = commands.add_parser(
        "run-confirmation", help="run the selected confirmation grid"
    )
    confirmation.add_argument("--runs-dir", type=Path, default=Path("runs/confirmation"))
    confirmation.add_argument(
        "--ablation-summary",
        type=Path,
        default=Path("runs/ablation/ablation_summary.json"),
    )
    confirmation.add_argument("--gpus", default="0,1")
    confirmation.add_argument(
        "--config", type=Path, default=Path("configs/experiments/confirmation.yaml")
    )

    summarize = commands.add_parser("summarize", help="consolidate confirmation seeds")
    summarize.add_argument("--runs-dir", type=Path, default=Path("runs/confirmation"))
    return parser


def _configs(path: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    config = load_yaml(path)
    return (
        require_mapping(config, "model"),
        require_mapping(config, "lora"),
        require_mapping(config, "training"),
    )


def _split_files(split: str) -> dict[str, list[str]]:
    data = require_mapping(load_yaml(DATA_CONFIG), "dataset")
    names = data[split]
    if not isinstance(names, list) or len(names) != 2:
        raise ValueError(f"dataset.{split} must contain constitution and speech files")
    return {
        label: [str(name)]
        for label, name in zip(("const", "fala"), names, strict=True)
    }


def _evaluate(args: argparse.Namespace) -> dict[str, Any]:
    from .evaluation import evaluate_adapter

    model, _, _ = _configs(args.model_config)
    generation = require_mapping(load_yaml(args.model_config), "generation")
    return evaluate_adapter(
        model_config=model,
        data_dir=args.data_dir,
        split_files=_split_files(args.split),
        output_dir=args.output_dir,
        adapter_path=getattr(args, "adapter", None),
        max_new_tokens=int(generation["max_new_tokens"]),
        local_files_only=not args.allow_download,
    )


def _run_ablation(args: argparse.Namespace) -> dict[str, Any]:
    from .experiments import LocalTask, checkpoint_paths, run_local_tasks, select_ablation

    experiment = require_mapping(load_yaml(args.config), "experiment")
    layers = [int(value) for value in experiment["last_layers"]]
    epochs = [int(value) for value in experiment["epochs"]]
    seed = int(experiment["seed"])
    gpus = [int(value) for value in args.gpus.split(",")]
    tasks: list[LocalTask] = []
    for count in layers:
        run_dir = args.runs_dir / f"layers-{count}" / f"seed-{seed}"
        tasks.append(
            LocalTask(
                f"train-layers-{count}",
                (
                    "train", "--output-dir", str(run_dir), "--last-layers", str(count),
                    "--epochs", str(max(epochs)), "--seed", str(seed),
                ),
                run_dir / "train.log",
            )
        )
    run_local_tasks(tasks, gpus)

    evaluations: list[LocalTask] = []
    for count in layers:
        run_dir = args.runs_dir / f"layers-{count}" / f"seed-{seed}"
        checkpoints = checkpoint_paths(run_dir)
        if len(checkpoints) < len(epochs):
            raise RuntimeError(f"{run_dir}: expected {len(epochs)} epoch checkpoints")
        for epoch, checkpoint in zip(epochs, checkpoints, strict=True):
            out = run_dir / "evaluations" / f"epoch-{epoch}"
            evaluations.append(
                LocalTask(
                    f"eval-layers-{count}-epoch-{epoch}",
                    (
                        "evaluate", "--adapter", str(checkpoint), "--split", "validation",
                        "--output-dir", str(out),
                    ),
                    out / "evaluate.log",
                )
            )
    run_local_tasks(evaluations, gpus)
    return select_ablation(args.runs_dir, layers=layers, epochs=epochs)


def _run_confirmation(args: argparse.Namespace) -> dict[str, Any]:
    from .experiments import LocalTask, run_local_tasks, summarize_confirmation

    experiment = require_mapping(load_yaml(args.config), "experiment")
    selected = json.loads(args.ablation_summary.read_text(encoding="utf-8"))["selection"]
    selected_layers, epochs = int(selected["last_layers"]), int(selected["epochs"])
    conditions = {
        str(item["name"]): item["last_layers"] for item in experiment["conditions"]
    }
    resolved = {
        name: selected_layers if value == "best_from_ablation" else int(value)
        for name, value in conditions.items()
    }
    gpus = [int(value) for value in args.gpus.split(",")]
    train_tasks: list[LocalTask] = []
    for name, layers in resolved.items():
        if layers == 0:
            continue
        for seed in experiment["seeds"]:
            run_dir = args.runs_dir / name / f"seed-{seed}"
            train_tasks.append(
                LocalTask(
                    f"train-{name}-{seed}",
                    (
                        "train", "--output-dir", str(run_dir), "--last-layers", str(layers),
                        "--epochs", str(epochs), "--seed", str(seed),
                    ),
                    run_dir / "train.log",
                )
            )
    run_local_tasks(train_tasks, gpus)

    eval_tasks = [
        LocalTask(
            "eval-base",
            (
                "run-baseline", "--split", "test", "--output-dir",
                str(args.runs_dir / "base" / "evaluation"),
            ),
            args.runs_dir / "base" / "evaluation.log",
        )
    ]
    for name, layers in resolved.items():
        if layers == 0:
            continue
        for seed in experiment["seeds"]:
            run_dir = args.runs_dir / name / f"seed-{seed}"
            eval_tasks.append(
                LocalTask(
                    f"eval-{name}-{seed}",
                    (
                        "evaluate", "--adapter", str(run_dir / "final-adapter"), "--split", "test",
                        "--output-dir", str(run_dir / "evaluation"),
                    ),
                    run_dir / "evaluate.log",
                )
            )
    run_local_tasks(eval_tasks, gpus)
    return summarize_confirmation(args.runs_dir)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "prepare-data":
        result = prepare_corpus(args.output, source_dir=args.source_dir)
    elif args.command == "audit-data":
        result = write_audit_report(args.data_dir, args.output)
    elif args.command == "preflight":
        from .preflight import run_preflight

        model, _, _ = _configs(args.model_config)
        result = run_preflight(
            model_config=model,
            data_dir=args.data_dir,
            output=args.output,
            local_files_only=not args.allow_download,
        )
    elif args.command == "train":
        from .training.trainer import train_adapter

        model, lora, training = _configs(args.model_config)
        result = train_adapter(
            model_config=model,
            lora_config=lora,
            training_config=training,
            train_path=args.data_dir / "train.por-yrl.jsonl",
            output_dir=args.output_dir,
            last_layers=args.last_layers,
            epochs=args.epochs,
            seed=args.seed,
            resume=not args.no_resume,
            max_steps=args.max_steps,
            local_files_only=not args.allow_download,
        )
    elif args.command in {"evaluate", "run-baseline"}:
        result = _evaluate(args)
    elif args.command == "run-ablation":
        result = _run_ablation(args)
    elif args.command == "run-confirmation":
        result = _run_confirmation(args)
    else:
        from .experiments import summarize_confirmation

        result = summarize_confirmation(args.runs_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

