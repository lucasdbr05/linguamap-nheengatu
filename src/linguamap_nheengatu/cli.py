from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data.audit import write_audit_report
from .data.prepare import prepare_corpus


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="linguamap-nheengatu")
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare-data", help="download and validate NheengatuMT")
    prepare.add_argument("--output", type=Path, default=Path("data/nheengatu_mt"))
    prepare.add_argument(
        "--source-dir",
        type=Path,
        help="copy from an existing NheengatuMT checkout instead of downloading",
    )

    audit = commands.add_parser("audit-data", help="audit schema, counts, and leakage")
    audit.add_argument("--data-dir", type=Path, default=Path("data/nheengatu_mt"))
    audit.add_argument("--output", type=Path, default=Path("artifacts/data_audit.json"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "prepare-data":
        result = prepare_corpus(args.output, source_dir=args.source_dir)
    else:
        result = write_audit_report(args.data_dir, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

