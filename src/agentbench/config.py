"""Model registry loaded from `models.toml`.

Models are configuration. Nothing in the harness imports a model name, so
adding one — a new Ollama pull, an OpenRouter id, a local gateway — is a config
edit and never a code change.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from .providers import Provider, build

DEFAULT_PATH = Path("models.toml")


def load(path: Path | None = None) -> dict[str, Provider]:
    p = path or DEFAULT_PATH
    if not p.exists():
        raise FileNotFoundError(
            f"{p} not found. Copy models.example.toml to models.toml and edit it."
        )
    data = tomllib.loads(p.read_text())
    out: dict[str, Provider] = {}
    for name, spec in (data.get("models") or {}).items():
        if not spec.get("enabled", True):
            continue
        out[name] = build(name, {k: v for k, v in spec.items() if k != "enabled"})
    return out
