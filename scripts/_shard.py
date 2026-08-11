#!/usr/bin/env python3
"""Shared shard, checkpoint and timing helpers for the campaign drivers.

The standard run/collect campaign drivers share this shard interface. A
campaign is an ordered list of independent units -- one glass, one seed, or one
(condition, glass) pair -- and shard ``i`` of ``c`` runs ``units[i::c]``. The
slices are disjoint, their union is the whole campaign, and each shard writes
only into ``results/<campaign>/shard_<i>/``, so machines never overlap or
collide. The staged hit-rate workflow and standalone feasibility/sensitivity
harnesses use their own command shapes.

Nothing here touches physics: the scientific constants live in the campaign
drivers and in ``src/codimension``. This module only slices, checkpoints and
times.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import time

import numpy as np


#: The clone this file lives in. No home directory, no machine name.
REPO = pathlib.Path(__file__).resolve().parents[1]


def announce(message: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), message, flush=True)


def jsonable(value):
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, pathlib.Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def atomic_write_text(path: pathlib.Path, text: str) -> None:
    """Write ``text`` so a reader sees either the old file or the whole new one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_write_json(path: pathlib.Path, payload) -> None:
    atomic_write_text(path, json.dumps(jsonable(payload), indent=2, sort_keys=True) + "\n")


def atomic_write_csv(path: pathlib.Path, frame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def atomic_write_parquet(path: pathlib.Path, frame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    # Campaign frames carry side tables in ``attrs`` (for example the per-plane
    # score frame). Pandas tries to JSON-serialise ``attrs`` into the parquet
    # metadata and raises on a nested DataFrame, so write from a shallow copy
    # with the attributes dropped. Callers that need them read them first.
    if getattr(frame, "attrs", None):
        frame = frame.copy(deep=False)
        frame.attrs = {}
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def read_json(path: pathlib.Path):
    """Parsed JSON, or ``None`` when the file is absent."""
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def add_path_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Path resolution shared by ``run`` and ``collect``."""
    parser.add_argument(
        "--root",
        default=None,
        help="repository root (default: the clone this script lives in)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="campaign output directory (default: <root>/results/<campaign>)",
    )
    return parser


def add_shard_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """The shard interface every campaign driver shares."""
    add_path_arguments(parser)
    parser.add_argument(
        "--shard-index", type=int, default=0, help="0-based shard index of this machine"
    )
    parser.add_argument(
        "--shard-count", type=int, default=1, help="total number of shards"
    )
    return parser


def resolve_root(value) -> pathlib.Path:
    """The repository root, from ``--root`` or from this script's location."""
    root = REPO if value is None else pathlib.Path(value).expanduser().resolve()
    if not (root / "src" / "codimension" / "__init__.py").exists():
        raise SystemExit(f"{root} is not the repository root (no src/codimension)")
    return root


def campaign_dir(campaign: str, args) -> pathlib.Path:
    if args.output_dir is not None:
        return pathlib.Path(args.output_dir).expanduser().resolve()
    return resolve_root(args.root) / "results" / campaign


def shard_dir(campaign: str, args) -> pathlib.Path:
    """``results/<campaign>/shard_<index>/``; two shards can never collide."""
    return campaign_dir(campaign, args) / f"shard_{int(args.shard_index)}"


def shard_dirs(campaign: str, args) -> list[pathlib.Path]:
    """Every shard directory that exists, in shard-index order."""
    base = campaign_dir(campaign, args)
    found = [path for path in base.glob("shard_*") if path.is_dir()]
    return sorted(found, key=lambda path: int(path.name.split("_")[1]))


def select(units, index: int, count: int) -> list:
    """``units[index::count]``: disjoint across shards, and covering."""
    index, count = int(index), int(count)
    if count < 1:
        raise SystemExit("--shard-count must be at least 1")
    if not 0 <= index < count:
        raise SystemExit(f"--shard-index must be in [0, {count - 1}]")
    return list(units)[index::count]


def start_line(campaign: str, args, *, n_units: int, n_total: int, out: pathlib.Path) -> None:
    announce(
        f"START {campaign} shard={int(args.shard_index)}/{int(args.shard_count)} "
        f"units={n_units}/{n_total} out={out}"
    )


def unit_line(unit_id: str, seconds: float, done: int, n_units: int) -> None:
    announce(f"unit {unit_id} done wall_s={seconds:.3f} ({done}/{n_units} in shard)")


def complete_line(campaign: str, args, *, seconds, wall_seconds: float) -> None:
    values = np.asarray([float(value) for value in seconds], dtype=np.float64)
    if values.size:
        per_unit = (
            f"per_unit_s median={float(np.median(values)):.3f} "
            f"min={float(values.min()):.3f} max={float(values.max()):.3f}"
        )
    else:
        per_unit = "per_unit_s none-run-this-invocation"
    announce(
        f"COMPLETE {campaign} shard={int(args.shard_index)}/{int(args.shard_count)} "
        f"units={values.size} wall_s={wall_seconds:.3f} {per_unit}"
    )


def write_shard_manifest(
    directory: pathlib.Path, *, campaign: str, args, unit_ids, constants
) -> None:
    """Record what this shard owns so the central collector can check coverage."""
    atomic_write_json(
        directory / "shard_manifest.json",
        {
            "campaign": campaign,
            "shard_index": int(args.shard_index),
            "shard_count": int(args.shard_count),
            "assignment": "units[shard_index::shard_count]",
            "n_units": len(list(unit_ids)),
            "unit_ids": list(unit_ids),
            "constants": constants,
        },
    )


def collected_manifests(campaign: str, args) -> list[dict]:
    """Every shard manifest under the campaign directory, shard-index ordered."""
    manifests = []
    for directory in shard_dirs(campaign, args):
        manifest = read_json(directory / "shard_manifest.json")
        if manifest is None:
            raise SystemExit(f"{directory} has no shard_manifest.json")
        manifest["shard_dir"] = str(directory)
        manifests.append(manifest)
    if not manifests:
        raise SystemExit(f"no shard_* directories under {campaign_dir(campaign, args)}")
    counts = {int(manifest["shard_count"]) for manifest in manifests}
    if len(counts) != 1:
        raise SystemExit(f"shards disagree on --shard-count: {sorted(counts)}")
    return manifests


def check_disjoint_coverage(manifests: list[dict], expected_ids) -> dict:
    """Fail closed if the collected shards overlap or leave a hole."""
    expected = list(expected_ids)
    seen: dict[str, int] = {}
    overlap = []
    for manifest in manifests:
        for unit_id in manifest["unit_ids"]:
            if unit_id in seen:
                overlap.append(unit_id)
            seen[unit_id] = int(manifest["shard_index"])
    missing = [unit_id for unit_id in expected if unit_id not in seen]
    unexpected = [unit_id for unit_id in seen if unit_id not in set(expected)]
    return {
        "n_shards": len(manifests),
        "shard_count": int(manifests[0]["shard_count"]),
        "shard_indices": [int(manifest["shard_index"]) for manifest in manifests],
        "n_expected_units": len(expected),
        "n_assigned_units": len(seen),
        "overlapping_units": sorted(overlap),
        "missing_units": missing,
        "unexpected_units": sorted(unexpected),
        "complete": bool(not overlap and not missing and not unexpected),
    }
