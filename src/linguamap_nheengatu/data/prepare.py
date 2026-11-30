from __future__ import annotations

import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

from .manifest import (
    CORPUS_FILES,
    NHEENGATU_MT_COMMIT,
    NHEENGATU_MT_REPOSITORY,
    PROVENANCE_PATH,
    PROVENANCE_SHA256,
)
from .records import CorpusValidationError, load_jsonl


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _copy_or_download(*, upstream_path: str, destination: Path, source_dir: Path | None) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    if source_dir is not None:
        shutil.copyfile(source_dir / upstream_path, temporary)
    else:
        url = f"{NHEENGATU_MT_REPOSITORY}/raw/{NHEENGATU_MT_COMMIT}/{upstream_path}"
        with urllib.request.urlopen(url) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output)
    temporary.replace(destination)


def prepare_corpus(output_dir: Path, *, source_dir: Path | None = None) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    file_metadata: list[dict[str, object]] = []

    for expected in CORPUS_FILES:
        destination = output_dir / expected.name
        _copy_or_download(
            upstream_path=expected.upstream_path,
            destination=destination,
            source_dir=source_dir,
        )
        actual_hash = sha256_file(destination)
        if actual_hash != expected.sha256:
            destination.unlink(missing_ok=True)
            raise CorpusValidationError(
                f"SHA-256 mismatch for {expected.name}: {actual_hash} != {expected.sha256}"
            )
        actual_records = len(load_jsonl(destination))
        if actual_records != expected.records:
            destination.unlink(missing_ok=True)
            raise CorpusValidationError(
                f"record count mismatch for {expected.name}: "
                f"{actual_records} != {expected.records}"
            )
        file_metadata.append(
            {"name": expected.name, "records": actual_records, "sha256": actual_hash}
        )

    provenance_destination = output_dir / "PROVENIENCIA.md"
    _copy_or_download(
        upstream_path=PROVENANCE_PATH,
        destination=provenance_destination,
        source_dir=source_dir,
    )
    provenance_hash = sha256_file(provenance_destination)
    if provenance_hash != PROVENANCE_SHA256:
        provenance_destination.unlink(missing_ok=True)
        raise CorpusValidationError("SHA-256 mismatch for PROVENIENCIA.md")

    metadata: dict[str, object] = {
        "repository": NHEENGATU_MT_REPOSITORY,
        "commit": NHEENGATU_MT_COMMIT,
        "files": file_metadata,
        "provenance_sha256": provenance_hash,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return metadata

