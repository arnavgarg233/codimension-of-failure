#!/usr/bin/env python3
"""Driver for the plane-selection scale-up campaign, shardable by glass.

A powered robustness extension of the confirmed plane-selection result: the
same prospective selector run at three system sizes and four annealing depths.
This file is a thin orchestrator. It calls
``codimension.selectors.planesel.run_plane_selector`` one independent glass at
a time and reproduces no selector, edit, shear, phenotype or inferential
physics of its own.

A unit is one (condition, glass) pair; shard ``i`` of ``c`` runs
``units[i::c]`` and checkpoints each finished glass atomically into
``results/plane_selection_scaleup/shard_<i>/``. ``collect`` merges the shards
and produces the per-condition and pooled readings centrally.
"""

from __future__ import annotations

import argparse
import math
import os
import pathlib
import sys
import time

# One numerical core per worker process. Set before numpy is imported.
for _thread_variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_thread_variable, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# The shared shard helper is a sibling file, which is not automatically
# importable when this driver is loaded by path rather than run directly.
_SCRIPTS = str(pathlib.Path(__file__).resolve().parent)
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import _shard  # noqa: E402
from codimension.perturb.placement import FLOW_WINDOW as API_FLOW_WINDOW  # noqa: E402
from codimension.selectors.planesel import (  # noqa: E402
    ANTI_ARM,
    CAMPAIGN_DOSE,
    DEFAULT_HALFWIDTH,
    DEFAULT_SELECTOR_VARIANT,
    ENDPOINT,
    HALFWIDTH_GRID,
    N_OFFSETS,
    PLANESEL_ARMS,
    TREATMENT_ARM,
    run_plane_selector,
    summarize_plane_selector,
)

CAMPAIGN = "plane_selection_scaleup"

# Frozen confirmed-campaign protocol. run_plane_selector exposes ref_gamma
# through flow_window: the arm worker passes flow_window[0] explicitly as
# ref_gamma to AQS, and each row records both values. Never rely on a default.
REF_GAMMA = 0.15
FLOW_WINDOW = (REF_GAMMA, 0.20)
GAMMA_MAX = 0.20
DGAMMA = 1e-4
FTOL = 1e-10
N_TILES = 36
N_SCORE_SITES = 256
N_PARENTS = 60
PARENT_SEED_STRIDE = 1013

# The exact four-depth Gate 0A ladder. Temperature and sweep count are one
# frozen preparation protocol, not independently tunable knobs.
DEPTH_SWEEPS = {
    0.35: 3_000,
    0.11: 50_000,
    0.07: 100_000,
    0.05: 200_000,
    # Extension. The four depths above show capture lift rising monotonically
    # with annealing depth, from -0.057 at T_prep 0.35 to +0.222 at 0.05, with
    # no sign of saturation at the deep end. This rung asks whether it keeps
    # going. Sweeps follow the same doubling-per-step ladder.
    0.035: 400_000,
}

# Condition blocks are separated by 200,000. At n=60 the last parent seed is
# seed0 + 1013*59 = seed0 + 59,767, so no two blocks overlap. They are also
# distinct from the earlier 700k/800k/900k/910k blocks. The entry point adds
# 500k for edit seeds; those blocks do not overlap these parent blocks either.
CONDITIONS = {
    "size_n256": {"axis": "size", "n": 256, "T_prep": 0.07, "seed0": 1_200_000},
    "base_n1024_t007": {
        "axis": "shared_base",
        "n": 1024,
        "T_prep": 0.07,
        "seed0": 1_400_000,
    },
    "size_n4096": {"axis": "size", "n": 4096, "T_prep": 0.07, "seed0": 1_600_000},
    "depth_t035": {"axis": "depth", "n": 1024, "T_prep": 0.35, "seed0": 1_800_000},
    "depth_t011": {"axis": "depth", "n": 1024, "T_prep": 0.11, "seed0": 2_000_000},
    "depth_t005": {"axis": "depth", "n": 1024, "T_prep": 0.05, "seed0": 2_200_000},
    "depth_t0035": {"axis": "depth", "n": 1024, "T_prep": 0.035, "seed0": 2_400_000},
}

# Explicit fallback offered if the dense 8192x8192 eigendecomposition makes the
# requested N=4096 condition unaffordable. It is never substituted silently.
FALLBACK_KEY = "size_n2048_fallback"
FALLBACK = {
    "axis": "size_fallback",
    "n": 2048,
    "T_prep": 0.07,
    "seed0": 2_400_000,
}

SIZE_KEYS = ("size_n256", "base_n1024_t007", "size_n4096")
DEPTH_KEYS = ("depth_t035", "depth_t011", "base_n1024_t007", "depth_t005", "depth_t0035")
ALL_KEYS = (
    "size_n256",
    "base_n1024_t007",
    "size_n4096",
    "depth_t035",
    "depth_t011",
    "depth_t005",
)

REQUIRED_NORMAL_COLUMNS = (
    "band_normal_own_x",
    "band_normal_own_y",
    "band_normal_ref_x",
    "band_normal_ref_y",
)


def condition(key: str) -> dict:
    spec = dict(FALLBACK if key == FALLBACK_KEY else CONDITIONS[key])
    spec["key"] = key
    spec["n_sweeps"] = DEPTH_SWEEPS[spec["T_prep"]]
    spec["n_parents"] = N_PARENTS
    return spec


def assert_frozen_api() -> None:
    """Fail closed if the reused campaign's confirmed conventions drift."""
    failures = []
    if not math.isclose(float(CAMPAIGN_DOSE), 0.70):
        failures.append(f"dose={CAMPAIGN_DOSE!r}")
    if not math.isclose(float(DEFAULT_HALFWIDTH), 1.5):
        failures.append(f"halfwidth={DEFAULT_HALFWIDTH!r}")
    if int(N_OFFSETS) != 32:
        failures.append(f"n_offsets={N_OFFSETS!r}")
    if str(DEFAULT_SELECTOR_VARIANT) != "cross_family":
        failures.append(f"selector_variant={DEFAULT_SELECTOR_VARIANT!r}")
    if str(ENDPOINT) != "abs_placement_error":
        failures.append(f"endpoint={ENDPOINT!r}")
    if tuple(float(value) for value in API_FLOW_WINDOW) != FLOW_WINDOW:
        failures.append(f"API flow_window={API_FLOW_WINDOW!r}")
    if TREATMENT_ARM != "high_softness_plane" or ANTI_ARM != "low_softness_plane":
        failures.append(f"arms={(TREATMENT_ARM, ANTI_ARM)!r}")
    if failures:
        raise SystemExit(
            "the reused planesel API no longer matches the confirmed frozen "
            "campaign; refusing to run: " + ", ".join(failures)
        )


def expand(spec: str, *, allow_fallback: bool) -> list[str]:
    if spec == "all":
        keys = list(ALL_KEYS)
    elif spec == "size":
        keys = list(SIZE_KEYS)
    elif spec == "depth":
        keys = list(DEPTH_KEYS)
    elif spec == "base":
        keys = ["base_n1024_t007"]
    elif spec == "size-fallback":
        if not allow_fallback:
            raise SystemExit("size-fallback must be enabled with --use-n2048-fallback")
        keys = ["size_n256", "base_n1024_t007", FALLBACK_KEY]
    else:
        keys = [part.strip() for part in spec.split(",") if part.strip()]
    known = set(CONDITIONS) | ({FALLBACK_KEY} if allow_fallback else set())
    unknown = [key for key in keys if key not in known]
    if unknown:
        raise SystemExit(f"unknown condition(s) {unknown}; available={sorted(known)}")
    # Preserve order while sharing the base condition only once.
    return list(dict.fromkeys(keys))


def units(keys: list[str], n_parents: int) -> list[tuple[str, int]]:
    return [(key, glass) for key in keys for glass in range(int(n_parents))]


def unit_id(unit: tuple[str, int]) -> str:
    key, glass = unit
    return f"{key}|glass_{glass:03d}"


def run_unit(
    root: pathlib.Path, unit: tuple[str, int], *, stepper: str = "fire"
) -> pd.DataFrame:
    """One independent glass through the public entry point, all inputs explicit.

    ``run_plane_selector`` derives parent seeds as ``seed0 + 1013 * i`` and edit
    seeds as ``seed0 + 1013 * i + 500_000``. Asking for one glass at
    ``seed0 + 1013 * glass`` therefore reproduces exactly the glass this index
    owns in the full 60-glass condition; only the recorded ``parent_index``
    label has to be restored afterwards.

    ``stepper`` picks the AQS minimizer for this glass's four shears and is
    ``"fire"`` unless ``--stepper newton`` was passed. It is a SPEED knob, not a
    protocol knob, and every row records which one ran.
    """
    key, glass = unit
    spec = condition(key)
    assert_frozen_api()
    frame = run_plane_selector(
        root,
        n=spec["n"],
        n_parents=1,
        T_prep=spec["T_prep"],
        n_sweeps=spec["n_sweeps"],
        n_tiles=N_TILES,
        dose=CAMPAIGN_DOSE,
        halfwidth=DEFAULT_HALFWIDTH,
        n_offsets=N_OFFSETS,
        halfwidth_grid=HALFWIDTH_GRID,
        selector_variant=DEFAULT_SELECTOR_VARIANT,
        workers=1,
        seed0=int(spec["seed0"]) + PARENT_SEED_STRIDE * int(glass),
        gamma_max=GAMMA_MAX,
        dgamma=DGAMMA,
        ftol=FTOL,
        flow_window=FLOW_WINDOW,
        n_score_sites=N_SCORE_SITES,
        stepper=str(stepper),
        write=False,
    )
    frame = frame.copy()
    frame["parent_index"] = int(glass)
    frame["condition_id"] = key
    frame["glass_index"] = int(glass)
    return frame


def validate(frame: pd.DataFrame, key: str, *, n_glasses: int) -> dict:
    """Validate protocol receipts and count independent glasses, never rows."""
    spec = condition(key)
    required = set(REQUIRED_NORMAL_COLUMNS) | {
        "parent_id",
        "arm",
        "n",
        "T_prep",
        "dose",
        "halfwidth",
        "n_offsets",
        "selector_variant",
        "ref_gamma",
        "flow_window_lo",
        ENDPOINT,
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise SystemExit(f"{key}: missing required columns {missing}")

    observed = int(frame["parent_id"].nunique())
    checks = {
        "n_glasses": observed,
        "three_arms_per_glass": bool(
            (frame.groupby("parent_id")["arm"].nunique() == len(PLANESEL_ARMS)).all()
        ),
        "n_exact": bool((frame["n"].astype(int) == spec["n"]).all()),
        "T_prep_exact": bool(
            np.allclose(frame["T_prep"].to_numpy(float), spec["T_prep"], rtol=0, atol=0)
        ),
        "dose_frozen": bool(
            np.allclose(frame["dose"].to_numpy(float), CAMPAIGN_DOSE, rtol=0, atol=0)
        ),
        "halfwidth_frozen": bool(
            np.allclose(
                frame["halfwidth"].to_numpy(float), DEFAULT_HALFWIDTH, rtol=0, atol=0
            )
        ),
        "offset_grid_frozen": bool((frame["n_offsets"].astype(int) == N_OFFSETS).all()),
        "selector_frozen": bool(
            (frame["selector_variant"].astype(str) == DEFAULT_SELECTOR_VARIANT).all()
        ),
        "ref_gamma_explicit_and_correct": bool(
            np.allclose(frame["ref_gamma"].to_numpy(float), REF_GAMMA, rtol=0, atol=0)
            and np.allclose(
                frame["flow_window_lo"].to_numpy(float), REF_GAMMA, rtol=0, atol=0
            )
        ),
        "localisation_finite": bool(
            "loc_frac" in frame
            and np.isfinite(pd.to_numeric(frame["loc_frac"], errors="coerce")).all()
        ),
        "band_normals_recorded": bool(
            np.isfinite(frame.loc[:, list(REQUIRED_NORMAL_COLUMNS)].to_numpy(float)).all()
        ),
    }
    failed = [
        name
        for name, passed in checks.items()
        if isinstance(passed, bool) and not passed
    ]
    if failed or observed != int(n_glasses):
        raise SystemExit(f"{key}: validation failed: {checks}")
    return checks


def frozen_constants() -> dict:
    return {
        "endpoint": ENDPOINT,
        "direction": f"{TREATMENT_ARM} - {ANTI_ARM} < 0",
        "selector_variant": DEFAULT_SELECTOR_VARIANT,
        "dose": CAMPAIGN_DOSE,
        "halfwidth": DEFAULT_HALFWIDTH,
        "halfwidth_grid": list(HALFWIDTH_GRID),
        "n_offsets": N_OFFSETS,
        "n_tiles": N_TILES,
        "n_score_sites": N_SCORE_SITES,
        "flow_window": list(FLOW_WINDOW),
        "ref_gamma": REF_GAMMA,
        "gamma_max": GAMMA_MAX,
        "dgamma": DGAMMA,
        "ftol": FTOL,
        "parent_seed_stride": PARENT_SEED_STRIDE,
        "n_parents_per_condition": N_PARENTS,
        "conditions": {key: condition(key) for key in ALL_KEYS},
        "fallback_not_silent": condition(FALLBACK_KEY),
    }


def run(args) -> int:
    root = _shard.resolve_root(args.root)
    keys = expand(args.conditions, allow_fallback=args.use_n2048_fallback)
    every = units(keys, args.n_parents)
    mine = _shard.select(every, args.shard_index, args.shard_count)
    out = _shard.shard_dir(CAMPAIGN, args)
    out.mkdir(parents=True, exist_ok=True)
    _shard.write_shard_manifest(
        out,
        campaign=CAMPAIGN,
        args=args,
        unit_ids=[unit_id(unit) for unit in mine],
        constants=frozen_constants(),
    )
    _shard.start_line(CAMPAIGN, args, n_units=len(mine), n_total=len(every), out=out)

    started = time.perf_counter()
    seconds = []
    for done, unit in enumerate(mine, start=1):
        name = unit_id(unit).replace("|", "__")
        rows_path = out / f"{name}_rows.parquet"
        receipt_path = out / f"{name}.json"
        if rows_path.exists() and receipt_path.exists():
            _shard.announce(f"unit {unit_id(unit)} already checkpointed; skipping")
            continue
        unit_started = time.perf_counter()
        frame = run_unit(root, unit, stepper=args.stepper)
        checks = validate(frame, unit[0], n_glasses=1)
        # The stepper the rows say they used must be the one asked for. This is
        # the check whose absence let two campaigns run on FIRE while their
        # launcher believed they were on Newton.
        recorded = sorted(frame["stepper"].astype(str).unique())
        if recorded != [str(args.stepper)]:
            raise SystemExit(
                f"{unit_id(unit)}: requested stepper {args.stepper!r} but rows "
                f"recorded {recorded}"
            )
        elapsed = time.perf_counter() - unit_started
        scores = frame.attrs.get("plane_scores")
        if scores is not None and len(scores):
            _shard.atomic_write_parquet(out / f"{name}_plane_scores.parquet", scores)
        _shard.atomic_write_parquet(rows_path, frame)
        _shard.atomic_write_json(
            receipt_path,
            {
                "campaign": CAMPAIGN,
                "unit_id": unit_id(unit),
                "condition": condition(unit[0]),
                "glass_index": int(unit[1]),
                "parent_id": str(frame["parent_id"].iloc[0]),
                "parent_seed": int(frame["parent_seed"].iloc[0])
                if "parent_seed" in frame
                else None,
                "validation": checks,
                "rows": str(rows_path.name),
                "stepper": str(args.stepper),
                "wall_seconds": elapsed,
            },
        )
        seconds.append(elapsed)
        _shard.unit_line(unit_id(unit), elapsed, done, len(mine))

    _shard.complete_line(
        CAMPAIGN, args, seconds=seconds, wall_seconds=time.perf_counter() - started
    )
    return 0


def collect(args) -> int:
    keys = expand(args.conditions, allow_fallback=args.use_n2048_fallback)
    every = units(keys, args.n_parents)
    manifests = _shard.collected_manifests(CAMPAIGN, args)
    coverage = _shard.check_disjoint_coverage(
        manifests, [unit_id(unit) for unit in every]
    )
    frames = []
    for manifest in manifests:
        for path in sorted(pathlib.Path(manifest["shard_dir"]).glob("*_rows.parquet")):
            frames.append(pd.read_parquet(path))
    if not frames:
        raise SystemExit("no shard rows to collect")
    rows = pd.concat(frames, ignore_index=True)

    per_condition = {}
    validation = {}
    pooled_blocks = []
    for key in keys:
        block = rows[rows["condition_id"] == key].copy()
        n_glasses = int(block["parent_id"].nunique()) if len(block) else 0
        validation[key] = validate(block, key, n_glasses=n_glasses) if n_glasses else {}
        per_condition[key] = summarize_plane_selector(block) if n_glasses else None
        if n_glasses:
            block["parent_id"] = key + "|" + block["parent_id"].astype(str)
            pooled_blocks.append(block)
    pooled_frame = pd.concat(pooled_blocks, ignore_index=True)
    pooled = summarize_plane_selector(pooled_frame)

    result = {
        "campaign": CAMPAIGN,
        "purpose": "robustness replication and extension of a confirmed effect",
        "sample_size_unit": "independent glass",
        "coverage": coverage,
        "complete": bool(coverage["complete"] and len(rows) == 3 * len(every)),
        "n_glasses_pooled": int(pooled_frame["parent_id"].nunique()),
        "n_conditions": len(keys),
        "conditions": [condition(key) for key in keys],
        "validation": validation,
        "per_condition": per_condition,
        "pooled": pooled,
        "pooling_note": (
            "The pooled paired Wilcoxon contains each independent glass once. "
            "Condition-specific estimates remain primary because raw placement "
            "distance scales with box size; pooling cannot rescue a failed "
            "condition."
        ),
        "frozen_constants": frozen_constants(),
    }
    base = _shard.campaign_dir(CAMPAIGN, args)
    _shard.atomic_write_csv(base / "rows.csv", rows)
    _shard.atomic_write_json(base / "analysis.json", result)
    if args.require_complete and not result["complete"]:
        raise SystemExit(f"campaign is incomplete: {coverage}")
    _shard.announce(
        f"COLLECT {CAMPAIGN} shards={coverage['n_shards']} "
        f"glasses={result['n_glasses_pooled']} complete={result['complete']} "
        f"-> {base / 'analysis.json'}"
    )
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="scaleup_campaign.py", description=__doc__.splitlines()[0]
    )
    sub = parser.add_subparsers(dest="command", required=True)

    runner = sub.add_parser("run", help="run this machine's shard of the campaign")
    _shard.add_shard_arguments(runner)
    runner.add_argument("--conditions", default="all")
    runner.add_argument("--n-parents", type=int, default=N_PARENTS)
    runner.add_argument("--use-n2048-fallback", action="store_true")
    runner.add_argument(
        "--stepper",
        choices=("fire", "newton"),
        default="fire",
        help=(
            "AQS minimizer for all four shears of every glass. 'fire' (default) "
            "is the unchanged existing path; 'newton' is the protocol-identical "
            "branch follower. Do not switch mid-campaign: finish a condition on "
            "the stepper it started on."
        ),
    )
    runner.set_defaults(handler=run)

    collector = sub.add_parser(
        "collect", help="merge every shard and summarise centrally"
    )
    _shard.add_path_arguments(collector)
    collector.add_argument("--conditions", default="all")
    collector.add_argument("--n-parents", type=int, default=N_PARENTS)
    collector.add_argument("--use-n2048-fallback", action="store_true")
    collector.add_argument("--require-complete", action="store_true")
    collector.set_defaults(handler=collect)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
