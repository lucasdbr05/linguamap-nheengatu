from __future__ import annotations

from pathlib import Path
from typing import Any


class ConfigurationError(ValueError):
    """Raised when an experiment configuration is missing required values."""


def load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - exercised by the train extra
        raise RuntimeError("PyYAML is required; install the 'train' extra") from exc

    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ConfigurationError(f"{path}: expected a YAML mapping")
    return value


def require_mapping(value: dict[str, Any], key: str) -> dict[str, Any]:
    nested = value.get(key)
    if not isinstance(nested, dict):
        raise ConfigurationError(f"missing mapping: {key}")
    return nested

