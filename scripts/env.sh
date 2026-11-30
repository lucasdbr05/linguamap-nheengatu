#!/usr/bin/env bash
set -euo pipefail

cache_root="${XDG_CACHE_HOME:-${HOME}/.cache}"
export HF_HOME="${HF_HOME:-${cache_root}/huggingface}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${cache_root}/uv}"
export SACREBLEU="${SACREBLEU:-${cache_root}/sacrebleu}"

mkdir -p "${HF_HOME}" "${UV_CACHE_DIR}" "${SACREBLEU}"
