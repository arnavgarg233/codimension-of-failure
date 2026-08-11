#!/usr/bin/env python3
"""Driver for the hit-rate and dose campaign, shardable by glass.

Runs the declared selector comparison and dose ladder: it builds one edit
payload per glass, gates on the baseline hit rate, sweeps every selector at the
reference dose, then sweeps the dose grid for the winning selector. Every stage
checkpoints to ``<prefix>_*.parquet`` / ``*.json`` so an interrupted run resumes
without recomputing finished conditions.

The glasses are independent, so the campaign shards: shard ``i`` of ``c`` owns
``glasses[i::c]`` and writes only into ``results/hitrate/shard_<i>/``. The
baseline gate is a property of the whole glass set, so it is never evaluated by
one shard. The stages are

    baseline           (per shard) payloads and the baseline condition
    collect-baseline   (central)   merge the shards and evaluate the gate
    selectors          (per shard) refuses to start unless the gate passed
    collect-selectors  (central)   apply the declared best-selector rule
    dose               (per shard) the dose ladder for the chosen selector
    collect            (central)   merge the shards and summarise
    all                (one process, --shard-count 1) every stage in order
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import pathlib
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

# The shared shard helper is a sibling file, which is not automatically
# importable when this driver is loaded by path rather than run directly.
_SCRIPTS = str(pathlib.Path(__file__).resolve().parent)
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import _shard  # noqa: E402
from codimension.engine.prepare import parent_id
from codimension.selectors import hitrate, planesel


CAMPAIGN = "hitrate"
STAGES = (
    "all",
    "baseline",
    "collect-baseline",
    "selectors",
    "collect-selectors",
    "dose",
    "collect",
)
#: Control flow, not campaign inputs: excluded from the manifest fingerprint so
#: that the stages of one shard share a single resumable checkpoint set.
NON_CAMPAIGN_ARGUMENTS = ("resume", "stage", "require_complete")
KNOWN_PRIOR_SEED0S = (700_000, 800_000, 900_000, 910_000, 950_000)
KNOWN_PRIOR_GLASSES_PER_BLOCK = 30


def jsonable(value):
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, pathlib.Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path: pathlib.Path, payload) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(jsonable(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def campaign_manifest(args):
    constants = {
        "hitrate": {
            "BASELINE_HIT_RATE": hitrate.BASELINE_HIT_RATE,
            "BASELINE_RHO": hitrate.BASELINE_RHO,
            "BASELINE_RHO_TOL": hitrate.BASELINE_RHO_TOL,
            "BASE_SELECTOR": hitrate.BASE_SELECTOR,
            "CI_CONFIDENCE": hitrate.CI_CONFIDENCE,
            "COMBINATION_COMPONENTS": hitrate.COMBINATION_COMPONENTS,
            "COMBINATION_RULE": hitrate.COMBINATION_RULE,
            "DOSE_GRID": hitrate.DOSE_GRID,
            "ELIGIBLE_FAMILIES": hitrate.ELIGIBLE_FAMILIES,
            "FRESH_SEED0": hitrate.FRESH_SEED0,
            "HITRATE_ARMS": hitrate.HITRATE_ARMS,
            "KNOWN_PRIOR_GLASSES_PER_BLOCK": KNOWN_PRIOR_GLASSES_PER_BLOCK,
            "KNOWN_PRIOR_SEED0S": KNOWN_PRIOR_SEED0S,
            "DEFAULT_MAX_WORKERS": hitrate.DEFAULT_MAX_WORKERS,
            "MIN_GLASSES": hitrate.MIN_GLASSES,
            "PRIMARY_ENDPOINT": hitrate.PRIMARY_ENDPOINT,
            "SELECTOR_ORDER": hitrate.SELECTOR_ORDER,
            "SELECTOR_PROVENANCE": hitrate.SELECTOR_PROVENANCE,
            "SOFT_MODE_K": hitrate.SOFT_MODE_K,
        },
        "planesel": {
            "ANTI_ARM": planesel.ANTI_ARM,
            "ARM_SOURCE_PLANE": planesel.ARM_SOURCE_PLANE,
            "CAMPAIGN_DOSE": planesel.CAMPAIGN_DOSE,
            "CAMPAIGN_R_PERT": planesel.CAMPAIGN_R_PERT,
            "CAMPAIGN_TOTAL_DISP_NORM": planesel.CAMPAIGN_TOTAL_DISP_NORM,
            "CAMPAIGN_TOTAL_DISP_NORM_DECLARED": (
                planesel.CAMPAIGN_TOTAL_DISP_NORM_DECLARED
            ),
            "CONTROL_ARM": planesel.CONTROL_ARM,
            "DEFAULT_HALFWIDTH": planesel.DEFAULT_HALFWIDTH,
            "ENDPOINT": planesel.ENDPOINT,
            "FAMILIES": planesel.FAMILIES,
            "MIN_IN_SLAB": planesel.MIN_IN_SLAB,
            "N_OFFSETS": planesel.N_OFFSETS,
            "OFFSET_GRID_PHASE": planesel.OFFSET_GRID_PHASE,
            "PLANESEL_ARMS": planesel.PLANESEL_ARMS,
            "PLANE_SWITCH_TOL_DEG": planesel.PLANE_SWITCH_TOL_DEG,
            "SOFTNESS_FIELD": planesel.SOFTNESS_FIELD,
            "SOFTNESS_HIGHER_IS_SOFTER": planesel.SOFTNESS_HIGHER_IS_SOFTER,
            "TREATMENT_ARM": planesel.TREATMENT_ARM,
        },
        "propensity": vars(hitrate.PropensityConfig()),
    }
    body = {
        "schema_version": 1,
        "arguments": jsonable(
            {
                name: value
                for name, value in vars(args).items()
                if name not in NON_CAMPAIGN_ARGUMENTS
            }
        ),
        "constants": jsonable(constants),
    }
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return {
        **body,
        "fingerprint_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
    }


def require_campaign_manifest(args, path: pathlib.Path):
    if path is None or not path.exists():
        raise ValueError("campaign manifest is missing; checkpoint reuse is forbidden")
    try:
        stored = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("campaign manifest is unreadable; checkpoint reuse is forbidden") from exc
    expected = campaign_manifest(args)
    if stored != expected:
        raise ValueError("campaign manifest must match exactly before checkpoint reuse")
    return stored


def prepare_campaign_manifest(args, paths):
    path = paths["manifest"]
    current = campaign_manifest(args)
    artifacts_exist = any(
        candidate.exists()
        for name, candidate in paths.items()
        if name != "manifest"
    )
    if not args.resume:
        if path.exists():
            raise ValueError(
                "non-resume invocation requires a clean output prefix; a campaign "
                "manifest already exists"
            )
        if artifacts_exist:
            raise ValueError(
                "non-resume invocation requires a clean output prefix; campaign "
                "artifacts exist without a manifest"
            )
        write_json(path, current)
        return current
    if path.exists():
        return require_campaign_manifest(args, path)
    if artifacts_exist:
        raise ValueError("campaign manifest is missing for existing checkpoints")
    write_json(path, current)
    return current


def write_parquet(path: pathlib.Path, frame: pd.DataFrame) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def parallel_map(function, jobs, workers: int):
    context = multiprocessing.get_context("spawn")
    if int(workers) == 1:
        return [function(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=int(workers), mp_context=context) as executor:
        return list(executor.map(function, jobs))


def flatten(blocks):
    return [row for block in blocks for row in block]


def validate_parent_seed_disjointness(args):
    requested = {
        int(hitrate.make_reference_job(index, seed0=args.seed0)[3])
        for index in range(int(args.n_glasses))
    }
    prior = {
        int(hitrate.make_reference_job(index, seed0=seed0)[3])
        for seed0 in KNOWN_PRIOR_SEED0S
        for index in range(KNOWN_PRIOR_GLASSES_PER_BLOCK)
    }
    overlap = sorted(requested & prior)
    if overlap:
        raise ValueError(f"requested parent seed set overlaps prior campaigns: {overlap}")
    return None


def validate_payload_contract(payload):
    try:
        L = float(payload["L"])
        gamma = float(payload["gamma_field"])
        halfwidth = float(payload["halfwidth"])
        n_offsets = int(payload["n_offsets"])
        conditions = payload["hitrate_conditions"]
        rankings = payload["hitrate_rankings"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("payload contract is missing fixed geometry") from exc
    if not np.isfinite(L) or L <= 0.0 or not np.isfinite(gamma):
        raise ValueError("payload contract has invalid box geometry")
    if halfwidth != float(planesel.DEFAULT_HALFWIDTH) or n_offsets != int(
        planesel.N_OFFSETS
    ):
        raise ValueError("payload contract has incompatible fixed geometry")
    if not isinstance(conditions, dict) or set(conditions) != set(
        hitrate.SELECTOR_ORDER
    ):
        raise ValueError("payload contract has incompatible selector conditions")
    if not isinstance(rankings, dict) or set(rankings) != set(hitrate.SELECTOR_ORDER):
        raise ValueError("payload contract has incompatible selector rankings")

    required_plane = {
        "normal_x",
        "normal_y",
        "period",
        "plane_score",
        "plane_score_grid",
        "rank",
        "n_in_slab",
        "offset",
        "n_candidate_planes",
        "family",
        "is_reference_family",
        "angle_to_ref_deg",
    }
    for selector in hitrate.SELECTOR_ORDER:
        condition = conditions[selector]
        if not isinstance(condition, dict):
            raise ValueError("payload contract condition is not a mapping")
        centers = condition.get("centers")
        arm_planes = condition.get("arm_plane")
        if not isinstance(centers, dict) or not set(hitrate.HITRATE_ARMS).issubset(
            centers
        ):
            raise ValueError("payload contract center inventory is incomplete")
        if not isinstance(arm_planes, dict) or not set(
            hitrate.HITRATE_ARMS
        ).issubset(arm_planes):
            raise ValueError("payload contract arm_plane inventory is incomplete")
        for arm in hitrate.HITRATE_ARMS:
            try:
                center = np.asarray(centers[arm], dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "payload contract center must be finite 2D box geometry"
                ) from exc
            if (
                center.shape != (2,)
                or not np.all(np.isfinite(center))
                or np.any(center < 0.0)
                or np.any(center >= L)
            ):
                raise ValueError("payload contract center must be finite 2D box geometry")
            plane = arm_planes[arm]
            if not isinstance(plane, dict) or not required_plane.issubset(plane):
                raise ValueError("payload contract arm_plane mapping is incomplete")
            try:
                normal = np.array(
                    [float(plane["normal_x"]), float(plane["normal_y"])],
                    dtype=np.float64,
                )
                period = float(plane["period"])
                offset = float(plane["offset"])
                plane_score = float(plane["plane_score"])
                float(plane["plane_score_grid"])
                rank = int(plane["rank"])
                n_in_slab = int(plane["n_in_slab"])
                n_candidates = int(plane["n_candidate_planes"])
                angle = float(plane["angle_to_ref_deg"])
                family = str(plane["family"])
                bool(plane["is_reference_family"])
            except (TypeError, ValueError) as exc:
                raise ValueError("payload contract arm_plane geometry is invalid") from exc
            if (
                not np.all(np.isfinite(normal))
                or not np.isclose(np.linalg.norm(normal), 1.0, rtol=0.0, atol=1e-10)
                or not np.isfinite(period)
                or period <= 0.0
                or not np.isfinite(offset)
                or not 0.0 <= offset < period
                or not np.isfinite(plane_score)
                or rank < 1
                or n_in_slab < planesel.MIN_IN_SLAB
                or n_candidates < 2
                or not np.isfinite(angle)
                or family not in hitrate.ELIGIBLE_FAMILIES
            ):
                raise ValueError("payload contract arm_plane geometry is invalid")
            actual = planesel.affine_offset(center, normal, period, gamma)
            error = planesel.placement_error(actual, offset, period)
            if not np.isfinite(error) or abs(error) > 1e-8 * max(1.0, period):
                raise ValueError("payload contract center is not on its arm_plane")
    return None


def glass_indices(args):
    """This shard's disjoint slice of the independent glasses."""
    return _shard.select(range(int(args.n_glasses)), args.shard_index, args.shard_count)


def reference_payloads(args, paths):
    jobs = [
        hitrate.make_reference_job(
            index,
            seed0=args.seed0,
            n=args.n,
            T_prep=args.T_prep,
            n_sweeps=args.n_sweeps,
            gamma_max=args.gamma_max,
            dgamma=args.dgamma,
            ftol=args.ftol,
            flow_window=(args.ref_gamma, args.gamma_max),
            stepper=args.stepper,
        )
        for index in glass_indices(args)
    ]
    if args.resume and paths["payloads"].exists():
        require_campaign_manifest(args, paths.get("manifest"))
        _shard.announce(f"loading fresh reference checkpoint {paths['payloads']}")
        with paths["payloads"].open("rb") as handle:
            payloads = pickle.load(handle)
        expected = [
            (int(job[0]), parent_id(int(job[1]), float(job[2]), int(job[3])))
            for job in jobs
        ]
        try:
            observed = [
                (int(payload["parent_index"]), str(payload["parent_id"]))
                for payload in payloads
            ]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "fresh reference checkpoint does not match requested parent count/IDs"
            ) from exc
        if observed != expected:
            raise ValueError(
                "fresh reference checkpoint does not match requested parent count/IDs"
            )
        for payload in payloads:
            validate_payload_contract(payload)
        return payloads
    _shard.announce(
        f"building {len(jobs)} fresh reference payloads with {args.workers} workers"
    )
    payloads = parallel_map(hitrate.build_fresh_payload, jobs, args.workers)
    with paths["payloads"].open("wb") as handle:
        pickle.dump(payloads, handle, protocol=pickle.HIGHEST_PROTOCOL)

    scores = []
    for payload in payloads:
        for selector, ranked in payload["hitrate_rankings"].items():
            block = ranked.copy()
            block["parent_index"] = int(payload["parent_index"])
            block["parent_id"] = str(payload["parent_id"])
            block["parent_seed"] = int(payload["parent_seed"])
            block["selector"] = selector
            scores.append(block)
    write_parquet(paths["plane_scores"], pd.concat(scores, ignore_index=True))
    _shard.announce(f"fresh payload checkpoint written to {paths['payloads']}")
    return payloads


def run_condition_batches(
    payloads,
    selector_doses,
    args,
    path: pathlib.Path,
    manifest_path: pathlib.Path,
):
    if args.resume and path.exists():
        require_campaign_manifest(args, manifest_path)
        _shard.announce(f"loading arm checkpoint {path}")
        rows = pd.read_parquet(path)
        hitrate.validate_selector_provenance(rows, context="arm checkpoint rows")
        required = {"parent_id", "selector", "dose", "arm"}
        if not required.issubset(rows.columns):
            raise ValueError(
                "arm checkpoint does not match requested selector-dose-arm inventory"
            )
        expected = {
            (str(payload["parent_id"]), str(selector), float(dose), str(arm))
            for payload in payloads
            for selector, dose in selector_doses
            for arm in hitrate.HITRATE_ARMS
        }
        try:
            observed = [
                (str(parent), str(selector), float(dose), str(arm))
                for parent, selector, dose, arm in rows[
                    ["parent_id", "selector", "dose", "arm"]
                ].itertuples(index=False, name=None)
            ]
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "arm checkpoint does not match requested selector-dose-arm inventory"
            ) from exc
        if len(observed) != len(expected) or set(observed) != expected:
            raise ValueError(
                "arm checkpoint does not match requested selector-dose-arm inventory"
            )
        hitrate.validate_arm_binding(
            rows,
            payloads,
            selector_doses,
            ref_gamma=args.ref_gamma,
            r_pert=planesel.CAMPAIGN_R_PERT,
        )
        return rows
    jobs = [
        (
            payload,
            tuple(selector_doses),
            args.gamma_max,
            args.dgamma,
            args.ftol,
            (args.ref_gamma, args.gamma_max),
            args.ref_gamma,
            planesel.CAMPAIGN_R_PERT,
            args.stepper,
        )
        for payload in payloads
    ]
    _shard.announce(
        f"running {len(selector_doses)} paired conditions on "
        f"{len(payloads)} glasses ({2 * len(selector_doses) * len(payloads)} shears)"
    )
    rows = pd.DataFrame(
        flatten(parallel_map(hitrate.hitrate_arm_batch, jobs, args.workers))
    )
    write_parquet(path, rows)
    _shard.announce(f"arm checkpoint written to {path}")
    return rows


def retrospective_axis(root: pathlib.Path, args, paths):
    """This shard's slice of the map parents behind the soft-mode rho curve.

    The rho curve itself is a property of the whole map, so the summary is only
    computed when every parent is present: in-process for ``--stage all``, and
    in ``--stage collect`` once the shards have been merged.
    """
    if args.resume and paths["retro_rows"].exists():
        require_campaign_manifest(args, paths.get("manifest"))
        _shard.announce("loading retrospective selector checkpoint")
        return pd.read_parquet(paths["retro_rows"])
    mapped = pd.read_parquet(root / "results" / "controllability_map.parquet")
    scores = pd.read_parquet(
        root / "results" / "controllability_incumbent_scores.parquet"
    )
    parents = sorted(mapped["parent_index"].unique())
    jobs = []
    for parent in _shard.select(parents, args.shard_index, args.shard_count):
        map_block = mapped[mapped["parent_index"] == parent].copy()
        grid = scores[
            (scores["parent_index"] == parent)
            & (scores["site_kind"] == "score_grid")
        ].copy()
        jobs.append((map_block, grid, args.n_sweeps))
    _shard.announce(
        f"regenerating {len(jobs)} of {len(parents)} map parents for the "
        "soft-mode rho curve"
    )
    frame = pd.concat(
        parallel_map(hitrate.regenerate_retrospective_parent, jobs, args.workers),
        ignore_index=True,
    )
    write_parquet(paths["retro_rows"], frame)
    return frame


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="hitrate_campaign.py", description=__doc__.splitlines()[0]
    )
    _shard.add_shard_arguments(parser)
    parser.add_argument(
        "--output-prefix",
        default=None,
        help="artifact prefix (default: <output-dir>/shard_<index>/hitrate)",
    )
    parser.add_argument("--stage", choices=STAGES, default="all")
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--n-glasses", type=int, default=30)
    parser.add_argument("--seed0", type=int, default=hitrate.FRESH_SEED0)
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--T-prep", dest="T_prep", type=float, default=0.07)
    parser.add_argument("--n-sweeps", type=int, default=100_000)
    parser.add_argument("--gamma-max", type=float, default=0.20)
    parser.add_argument("--dgamma", type=float, default=1e-4)
    parser.add_argument("--ftol", type=float, default=1e-10)
    parser.add_argument("--ref-gamma", type=float, default=0.15)
    parser.add_argument(
        "--stepper",
        choices=("fire", "newton"),
        default="fire",
        help=(
            "AQS minimizer for the reference and arm shears. 'fire' (default) is "
            "the unchanged existing path; 'newton' is the protocol-identical "
            "branch follower. A --resume checkpoint carries the stepper its rows "
            "were computed with, so do not switch across a resume."
        ),
    )
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def shard_paths(args):
    """Every artifact this shard owns, under ``results/hitrate/shard_<index>/``."""
    if args.output_prefix is not None:
        prefix = pathlib.Path(args.output_prefix)
    else:
        prefix = _shard.shard_dir(CAMPAIGN, args) / CAMPAIGN
    prefix.parent.mkdir(parents=True, exist_ok=True)
    return {
        "manifest": pathlib.Path(f"{prefix}_manifest.json"),
        "payloads": pathlib.Path(f"{prefix}_payloads.pkl"),
        "plane_scores": pathlib.Path(f"{prefix}_plane_scores.parquet"),
        "stored_validation": pathlib.Path(f"{prefix}_stored_validation.json"),
        "baseline_rows": pathlib.Path(f"{prefix}_baseline_rows.parquet"),
        "baseline_summary": pathlib.Path(f"{prefix}_baseline_summary.json"),
        "retro_rows": pathlib.Path(f"{prefix}_retro_rows.parquet"),
        "selector_rows": pathlib.Path(f"{prefix}_selector_rows.parquet"),
        "dose_rows": pathlib.Path(f"{prefix}_dose_rows.parquet"),
        "shard_final": pathlib.Path(f"{prefix}_shard_final.json"),
    }


def central_paths(args):
    """The campaign-level artifacts, written only by the collect stages."""
    base = _shard.campaign_dir(CAMPAIGN, args)
    base.mkdir(parents=True, exist_ok=True)
    return {
        "base": base,
        "baseline_rows": base / "baseline_rows.parquet",
        "baseline_summary": base / "baseline_summary.json",
        "baseline_gate": base / "baseline_gate.json",
        "selector_rows": base / "selector_rows.parquet",
        "selector_summary": base / "selector_summary.parquet",
        "best_selector": base / "best_selector.json",
        "retro_rows": base / "retro_rows.parquet",
        "retro_summary": base / "retro_summary.json",
        "dose_rows": base / "dose_rows.parquet",
        "dose_summary": base / "dose_summary.parquet",
        "final": base / "final.json",
    }


def shard_sources(args) -> list[pathlib.Path]:
    """Every directory a shard of this campaign may have written into."""
    directories = list(_shard.shard_dirs(CAMPAIGN, args))
    if args.output_prefix is not None:
        explicit = pathlib.Path(args.output_prefix).parent
        if explicit not in directories:
            directories.append(explicit)
    return directories


def gather(args, name: str) -> pd.DataFrame:
    """Concatenate one artifact across every shard directory."""
    frames = []
    for directory in shard_sources(args):
        for path in sorted(directory.glob(f"*_{name}.parquet")):
            frames.append(pd.read_parquet(path))
    if not frames:
        raise SystemExit(
            f"no shard {name} found under {_shard.campaign_dir(CAMPAIGN, args)}"
        )
    return pd.concat(frames, ignore_index=True)


def require_central_gate(args) -> dict:
    """A shard may only sweep once the CENTRAL baseline gate has passed."""
    gate = _shard.read_json(central_paths(args)["baseline_gate"])
    if gate is None:
        raise SystemExit(
            "the central baseline gate has not been evaluated; run every shard "
            "with --stage baseline, then --stage collect-baseline once"
        )
    if not gate["passed"]:
        raise SystemExit(f"the central baseline gate did not pass: {gate['checks']}")
    return gate


def stage_baseline(args, root, paths) -> int:
    prepare_campaign_manifest(args, paths)
    _shard.announce(
        f"START {CAMPAIGN} stage=baseline "
        f"shard={args.shard_index}/{args.shard_count} root={root} "
        f"seed0={args.seed0} glasses={list(glass_indices(args))} "
        f"of n_glasses={args.n_glasses} workers={args.workers}"
    )
    started = time.perf_counter()
    validation = hitrate.validate_stored_propensity(root)
    write_json(paths["stored_validation"], validation)
    _shard.announce(
        "stored propensity validation: passed="
        f"{validation['passed']}, plane rho={validation['plane']['raw']['rho']:.6f}"
    )
    payloads = reference_payloads(args, paths)
    baseline = run_condition_batches(
        payloads,
        ((hitrate.BASE_SELECTOR, 0.70),),
        args,
        paths["baseline_rows"],
        paths["manifest"],
    )
    write_json(
        paths["baseline_summary"],
        hitrate.hit_rate_summary(baseline).to_dict(orient="records"),
    )
    elapsed = time.perf_counter() - started
    _shard.announce(
        f"COMPLETE {CAMPAIGN} stage=baseline "
        f"shard={args.shard_index}/{args.shard_count} glasses={len(payloads)} "
        f"wall_s={elapsed:.3f} per_glass_s={elapsed / max(len(payloads), 1):.3f}; "
        "the baseline gate is evaluated by --stage collect-baseline"
    )
    return 0


def stage_collect_baseline(args, root) -> int:
    central = central_paths(args)
    rows = gather(args, "baseline_rows")
    summary = hitrate.hit_rate_summary(rows)
    validation = hitrate.validate_stored_propensity(root)
    gate = hitrate.baseline_gate(summary.iloc[0].to_dict(), validation)
    write_parquet(central["baseline_rows"], rows)
    write_json(central["baseline_summary"], summary.to_dict(orient="records"))
    write_json(central["baseline_gate"], gate)
    _shard.announce(
        f"BASELINE GATE passed={gate['passed']} "
        f"glasses={int(summary.iloc[0]['n_glasses'])} "
        f"hit_rate={gate['baseline_hit_rate']:.6f} "
        f"p_vs_0.267={gate['baseline_exact_binomial_p_vs_0.267']:.6g}"
    )
    if not gate["passed"]:
        write_json(
            central["final"],
            {
                "status": "validation_failed_stopped",
                "baseline_gate": gate,
                "baseline": summary.to_dict(orient="records"),
                "stored_validation": validation,
            },
        )
        return 2
    return 0


def stage_selectors(args, root, paths) -> int:
    require_central_gate(args)
    args.resume = True
    prepare_campaign_manifest(args, paths)
    _shard.announce(
        f"START {CAMPAIGN} stage=selectors "
        f"shard={args.shard_index}/{args.shard_count} "
        f"glasses={list(glass_indices(args))}"
    )
    started = time.perf_counter()
    payloads = reference_payloads(args, paths)
    retrospective_axis(root, args, paths)
    remaining = tuple(
        (selector, 0.70)
        for selector in hitrate.SELECTOR_ORDER
        if selector != hitrate.BASE_SELECTOR
    )
    run_condition_batches(
        payloads, remaining, args, paths["selector_rows"], paths["manifest"]
    )
    elapsed = time.perf_counter() - started
    _shard.announce(
        f"COMPLETE {CAMPAIGN} stage=selectors "
        f"shard={args.shard_index}/{args.shard_count} glasses={len(payloads)} "
        f"wall_s={elapsed:.3f} per_glass_s={elapsed / max(len(payloads), 1):.3f}; "
        "the best selector is chosen by --stage collect-selectors"
    )
    return 0


def stage_collect_selectors(args) -> int:
    central = central_paths(args)
    rows = pd.concat(
        [gather(args, "baseline_rows"), gather(args, "selector_rows")],
        ignore_index=True,
    )
    summary = hitrate.hit_rate_summary(rows)
    best = hitrate.choose_best_selector(summary)
    write_parquet(central["selector_rows"], rows)
    write_parquet(central["selector_summary"], summary)
    write_json(
        central["best_selector"],
        {
            "best_selector_by_declared_rule": best,
            "n_glasses": int(summary.iloc[0]["n_glasses"]),
            "selector_summary": summary.to_dict(orient="records"),
        },
    )
    _shard.announce(f"the declared best-selector rule chose {best}")
    return 0


def stage_dose(args, root, paths) -> int:
    require_central_gate(args)
    chosen = _shard.read_json(central_paths(args)["best_selector"])
    if chosen is None:
        raise SystemExit(
            "the best selector has not been chosen centrally; run every shard "
            "with --stage selectors, then --stage collect-selectors once"
        )
    best = str(chosen["best_selector_by_declared_rule"])
    args.resume = True
    prepare_campaign_manifest(args, paths)
    _shard.announce(
        f"START {CAMPAIGN} stage=dose shard={args.shard_index}/{args.shard_count} "
        f"selector={best} glasses={list(glass_indices(args))}"
    )
    started = time.perf_counter()
    payloads = reference_payloads(args, paths)
    other_doses = tuple(
        (best, dose) for dose in hitrate.DOSE_GRID if not np.isclose(dose, 0.70)
    )
    run_condition_batches(
        payloads, other_doses, args, paths["dose_rows"], paths["manifest"]
    )
    write_json(
        paths["shard_final"],
        {
            "status": "shard_complete",
            "shard_index": int(args.shard_index),
            "shard_count": int(args.shard_count),
            "glass_indices": list(glass_indices(args)),
            "seed0": int(args.seed0),
            "best_selector": best,
        },
    )
    elapsed = time.perf_counter() - started
    _shard.announce(
        f"COMPLETE {CAMPAIGN} stage=dose "
        f"shard={args.shard_index}/{args.shard_count} glasses={len(payloads)} "
        f"wall_s={elapsed:.3f} per_glass_s={elapsed / max(len(payloads), 1):.3f}"
    )
    return 0


def stage_collect(args, root) -> int:
    central = central_paths(args)
    gate = _shard.read_json(central["baseline_gate"])
    chosen = _shard.read_json(central["best_selector"])
    if gate is None or chosen is None:
        raise SystemExit("collect requires the central baseline gate and best selector")
    best = str(chosen["best_selector_by_declared_rule"])
    validation = hitrate.validate_stored_propensity(root)

    selector_rows = pd.read_parquet(central["selector_rows"])
    selector_summary = pd.read_parquet(central["selector_summary"])
    dose_rows = pd.concat(
        [
            selector_rows[
                (selector_rows["selector"] == best)
                & np.isclose(selector_rows["dose"].to_numpy(dtype=float), 0.70)
            ],
            gather(args, "dose_rows"),
        ],
        ignore_index=True,
    )
    dose_summary = (
        hitrate.hit_rate_summary(dose_rows).sort_values("dose").reset_index(drop=True)
    )
    write_parquet(central["dose_rows"], dose_rows)
    write_parquet(central["dose_summary"], dose_summary)

    retro_rows = gather(args, "retro_rows")
    retro_summary = hitrate.retrospective_summary(retro_rows)
    write_parquet(central["retro_rows"], retro_rows)
    write_json(central["retro_summary"], retro_summary)
    _shard.announce(
        "retrospective curve complete; soft50 dominance reproduced="
        f"{retro_summary['dominance']['prior_claim_reproduced']}"
    )

    manifests = [
        manifest
        for manifest in (
            _shard.read_json(directory / f"{CAMPAIGN}_manifest.json")
            for directory in shard_sources(args)
        )
        if manifest is not None
    ]
    best_row = dose_summary.sort_values(
        ["hits", "median_abs_error_high", "dose"],
        ascending=[False, True, True],
        kind="mergesort",
    ).iloc[0]
    final = {
        "status": "complete",
        "root_argument": args.root,
        "seed0": args.seed0,
        "n_glasses_per_condition": args.n_glasses,
        "n_shards": len(manifests),
        "workers": args.workers,
        "baseline_gate": gate,
        "stored_validation": validation,
        "retrospective": retro_summary,
        "selector_summary": selector_summary.to_dict(orient="records"),
        "best_selector_by_declared_rule": best,
        "dose_summary": dose_summary.to_dict(orient="records"),
        "best_achievable": best_row.to_dict(),
    }
    write_json(central["final"], final)
    if args.require_complete and int(best_row["n_glasses"]) != int(args.n_glasses):
        raise SystemExit(
            f"campaign is incomplete: {int(best_row['n_glasses'])} of "
            f"{int(args.n_glasses)} glasses collected"
        )
    _shard.announce(
        "COMPLETE best="
        f"{best_row['selector']} dose={best_row['dose']:.2f} "
        f"hits={int(best_row['hits'])}/{int(best_row['n_glasses'])} "
        f"rate={best_row['hit_rate']:.6f}"
    )
    return 0


def run_stage(stage: str, args, root) -> int:
    if stage == "baseline":
        return stage_baseline(args, root, shard_paths(args))
    if stage == "collect-baseline":
        return stage_collect_baseline(args, root)
    if stage == "selectors":
        return stage_selectors(args, root, shard_paths(args))
    if stage == "collect-selectors":
        return stage_collect_selectors(args)
    if stage == "dose":
        return stage_dose(args, root, shard_paths(args))
    if stage == "collect":
        return stage_collect(args, root)
    raise SystemExit(f"unknown stage {stage!r}")


def main(argv=None) -> int:
    args = parse_args(argv)
    if not 1 <= args.workers <= hitrate.DEFAULT_MAX_WORKERS:
        raise ValueError(
            f"workers must be in [1, {hitrate.DEFAULT_MAX_WORKERS}]"
        )
    if args.n_glasses < hitrate.MIN_GLASSES:
        raise ValueError(f"n_glasses must be at least {hitrate.MIN_GLASSES}")
    validate_parent_seed_disjointness(args)
    root = _shard.resolve_root(args.root)
    if args.stage != "all":
        return run_stage(args.stage, args, root)
    if int(args.shard_count) != 1:
        raise SystemExit(
            "--stage all runs the whole campaign in one process; shard it with "
            "the baseline / collect-baseline / selectors / collect-selectors / "
            "dose / collect stages instead"
        )
    for stage in STAGES[1:]:
        code = run_stage(stage, args, root)
        if code:
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
