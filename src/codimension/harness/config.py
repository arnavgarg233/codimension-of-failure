"""Config loading and canonical hashing for the fixed model specifications."""

from __future__ import annotations

import pathlib

import yaml

from codimension.harness.hashing import canonical_hash

#: The frozen specifications ship inside the package, next to the code that
#: freezes them; nothing is resolved against the working directory or the repo
#: root. Pass ``spec_dir`` to the campaign entry points to redirect the
#: write-once calibrations at a scratch copy.
SPEC_DIR = pathlib.Path(__file__).resolve().parent / "specs"


def spec_path(name: str, spec_dir=None) -> pathlib.Path:
    """Resolve a frozen spec by file name; ``spec_dir`` overrides :data:`SPEC_DIR`."""
    base = SPEC_DIR if spec_dir is None else pathlib.Path(spec_dir)
    return base / name


def load_config(path: str | pathlib.Path) -> dict:
    with open(path, "r") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(
            f"config at {path} must be a mapping, got {type(cfg).__name__}"
        )
    return cfg


def config_hash(cfg: dict) -> str:
    return canonical_hash(cfg)
