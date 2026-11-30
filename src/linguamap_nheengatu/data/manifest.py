from __future__ import annotations

from dataclasses import dataclass


NHEENGATU_MT_REPOSITORY = "https://github.com/fabriciocarraro/NheengatuMT"
NHEENGATU_MT_COMMIT = "5aa5f1e12e328a425728a613f9b1d2c28a82592f"


@dataclass(frozen=True, slots=True)
class CorpusFile:
    name: str
    upstream_path: str
    records: int
    sha256: str

    @property
    def raw_url(self) -> str:
        return (
            f"{NHEENGATU_MT_REPOSITORY}/raw/{NHEENGATU_MT_COMMIT}/"
            f"{self.upstream_path}"
        )


CORPUS_FILES = (
    CorpusFile(
        "train.por-yrl.jsonl",
        "release/train_aberto/train.por-yrl.jsonl",
        8_880,
        "1100db52b0ef65dac92d18d8c2bb3e15f2fe402c13295bce219f9a9080affdd5",
    ),
    CorpusFile(
        "dev_const.por-yrl.jsonl",
        "release/benchmark/dev_const.por-yrl.jsonl",
        233,
        "52b12b3ae0b8a9d909989c5435e5426304a91a58d7505f9352de84eca72db85d",
    ),
    CorpusFile(
        "dev_fala.por-yrl.jsonl",
        "release/benchmark/dev_fala.por-yrl.jsonl",
        116,
        "bc64ad82499e9400cf71ef55848afb05d0b7a2191aff7db4dc6256002f023832",
    ),
    CorpusFile(
        "test_const.por-yrl.jsonl",
        "release/benchmark/test_const.por-yrl.jsonl",
        218,
        "e0050598f7e424afdaaa4e39d20ce5123678994c079819afe8e90d490efc44d3",
    ),
    CorpusFile(
        "test_fala.por-yrl.jsonl",
        "release/benchmark/test_fala.por-yrl.jsonl",
        115,
        "5f0fafd610020ecf0a671435361145a38905f0d9e01d4b331e19e9e0a38bbc5e",
    ),
)

PROVENANCE_PATH = "docs/PROVENIENCIA.md"
PROVENANCE_SHA256 = "cb248ac67c9e9314b926b795b457323a8a3048700077515df78f2d3615daf888"

