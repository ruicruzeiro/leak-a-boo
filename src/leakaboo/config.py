"""Configuration loading and merging."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def deep_update(base: dict, override: dict) -> dict:
    """Return a copy of ``base`` updated recursively with ``override``."""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    path = Path(path) if path else REPO_ROOT / "config" / "default.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg = deep_update(cfg, overrides or {})
    cfg["_config_path"] = str(path)
    return cfg


def resolve(cfg: dict, rel: str | Path) -> Path:
    """Resolve a path from the config relative to the repository root."""
    p = Path(rel)
    return p if p.is_absolute() else REPO_ROOT / p


def out_dir(cfg: dict, *parts: str) -> Path:
    p = resolve(cfg, cfg["paths"]["out_dir"]).joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p
