#!/usr/bin/env python3
import argparse
import glob
import json
import os
import pathlib
import re
import sys
import tempfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy import stats

from codimension.harness import registry
from codimension.harness.a071_parity import (
    material_frame,
    parity_sign_calibration,
    positive_control_rows,
    summarize_parity_metrics,
)
from codimension.harness.hashing import canonical_hash, sha256_file

_PARITY_SHAS = {
    "parity_runs": "78585314b208fc26c6c446b0e76b737a2fec6ea53e2f8079c1ef0dc68887e136",
    "parity_result": "cec0372bfd056eb7ce9c4d3e1086bfbd6c56c912993b628d286e779fc5dc1c6a",
    "parity_rows": "d0295c5640d9f18f1d9499a81fc23d471f2d590b9d60be2e199a4c7ab88df31c",
    "parity_code": "d0854f7b9277065a047857dbddfc526a9f2df39337b82a669da1eb06535d2863",
}
_ENDPOINT_FILE_SHA = "1ebbf6ba55654e972a91fe068b4bbdac78ed3cc1d879ba206bb36a0e48bca3fd"
_ENDPOINT_GRID_SHA = "c9fae1ee4d5a2fa9b98d66bf17d3877a247ccdba19110a421480831cb8cd34e9"
_SCALEUP_AGGREGATE_SHAS = {
    "size_n256": {
        "outcomes": "6aef1a1766ec41f4a0d3b59dac2069a7e16515eb473f7cf12466f435db503b4b",
        "scores": "2cde3905b9aae9089addf187e1f91be3d569afb2bfee8db3d582ff1bb823629e",
    },
    "base_n1024_t007": {
        "outcomes": "16bec20be66d4b2c8a2fc131246f342a372a30c0ab98d95be5fff4bfb435cbc3",
        "scores": "766f79b3c3a2a2bf4d3236368c47d108c1bfeea39fafa529b3e05ae6ad47e356",
    },
    "size_n4096": {
        "outcomes": "ce260f7ab7ce12d4f0e7b03c450970f4d15240bac017613b80ad2a190b0868d5",
        "scores": "69c39f573ed24b8328a499d307a4c87b593460a7ad037748e99319557b8e162a",
    },
    "depth_t035": {
        "outcomes": "44292f515ff1796424a35b3b7ebf7f17406c127ef53cd6aa7488a836899935ae",
        "scores": "24193df7527d64c34052da79016e45a272b34c9a9109a1511a3ee81079be3f57",
    },
    "depth_t011": {
        "outcomes": "adfd94ba8b8577a120fa5ab1079a2b847219f1f422c2dc6669c87ff75e040b9c",
        "scores": "fe3fbf8c9bf57c493009ebbaf3dea94ba6fad061ec2574ef40c9aff08da43e0f",
    },
    "depth_t005": {
        "outcomes": "718848a1c693949953922cac1cb50169a251722014d3e6ea310d3c31cf8c5c35",
        "scores": "fc96cabf6fa1f924f1b0660e8152181ed2092a1566bac26e3e0542bd8cc8d13e",
    },
    "depth_t0035": {
        "outcomes": "5fa694eaf3a53ea284118c5c450115fc6bb562ebc94595f59c9621913ad84130",
        "scores": "c5cdfcb084b6a89914679072d23d87419b86fdbca70710a8353fe0aa4ee86a6f",
    },
}
_CONDITION_SPECS = {
    "size_n256": (256, 0.07, 1200000),
    "base_n1024_t007": (1024, 0.07, 1400000),
    "size_n4096": (4096, 0.07, 1600000),
    "depth_t035": (1024, 0.35, 1800000),
    "depth_t011": (1024, 0.11, 2000000),
    "depth_t005": (1024, 0.05, 2200000),
    "depth_t0035": (1024, 0.035, 2400000),
}
_CONDITIONS = tuple(_CONDITION_SPECS)
_PARITY_COLUMNS = (
    "L",
    "T_prep",
    "arm",
    "band_field_source",
    "band_snr",
    "band_width",
    "below_min_snr",
    "dgamma",
    "drop_max",
    "family",
    "flow_inhomog",
    "flow_window_hi",
    "flow_window_lo",
    "fp",
    "fq",
    "frame_normal_x",
    "frame_normal_y",
    "frame_offset",
    "frame_period",
    "ftol",
    "gamma_field",
    "gamma_max",
    "glass",
    "loc_frac",
    "loc_index",
    "n",
    "n_unconverged",
    "overshoot",
    "parent_seed",
    "peak_stress",
    "ppr",
    "ref_gamma",
    "shift_x",
    "shift_y",
    "snr",
    "spacing",
    "u_int",
    "u_perp",
    "wall_seconds",
    "worst_fmax",
)
_PARITY_ROW_COLUMNS = (
    "glass",
    "seed",
    "arm",
    "family",
    "band_snr",
    "n_hat_x",
    "n_hat_y",
    "slide_x",
    "slide_y",
    "t_band",
    "period",
    "err_min_cap",
    "pct_cap",
    "cap_capture",
    "err_soft10",
    "pct_soft10",
    "soft10_capture",
    "rho_cap_soft10_landscape",
)
_JOINT_COLUMNS = (
    "dataset",
    "condition",
    "parent_id",
    "parent_index",
    "parent_seed",
    "arm",
    "score_field",
    "frame_normal_x",
    "frame_normal_y",
    "material_normal_x",
    "material_normal_y",
    "material_scale",
    "frame_period",
    "material_period",
    "source_band_coordinate",
    "aligned_band_offset",
    "alignment_applied",
    "soft10_percentile",
    "soft10_error",
    "soft10_capture",
    "capacity_percentile",
    "capacity_error",
    "capacity_capture",
    "capacity_soft10_landscape_rho",
)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="a071_parity_stage0.py",
        description="Build the sign-corrected parity and scale-up Stage-0 table.",
    )
    parser.add_argument("--parity-runs", required=True)
    parser.add_argument("--parity-result", required=True)
    parser.add_argument("--parity-rows", required=True)
    parser.add_argument("--parity-code", required=True)
    parser.add_argument(
        "--scaleup",
        action="append",
        nargs=3,
        metavar=("CONDITION", "OUTCOME_PATH_OR_GLOB", "SCORE_PATH_OR_GLOB"),
        required=True,
    )
    parser.add_argument("--endpoint-grid", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--created-utc", required=True)
    return parser


def _assert_not_quarantined(paths):
    for given in paths:
        resolved = pathlib.Path(given).expanduser().resolve(strict=False)
        lowered = tuple(part.lower() for part in resolved.parts)
        if any("quarantine" in part for part in lowered) or any(
            part.startswith("20260802t0305_") for part in lowered
        ):
            raise ValueError(f"input path is quarantined: {resolved}")


def _validate_created_utc(value):
    if not isinstance(value, str) or re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})",
        value,
    ) is None:
        raise ValueError("created UTC must be an RFC3339 date-time")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise ValueError("created UTC must use the UTC offset")


def _read_json(path, label):
    try:
        payload = json.loads(path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read {label} JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} JSON must contain an object")
    return payload


def _validate_endpoint_grid(payload):
    try:
        if payload["artifact"] != "endpoint_grid" or len(payload["records"]) != 1:
            raise ValueError
        endpoint = payload["records"][0]["payload"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("endpoint-grid chain schema mismatch") from exc
    digest = canonical_hash(endpoint)
    if digest != _ENDPOINT_GRID_SHA:
        raise ValueError(
            f"endpoint-grid semantic SHA-256 mismatch: {digest} != {_ENDPOINT_GRID_SHA}"
        )
    try:
        parity = endpoint["cohorts"]["parity30"]
        if parity["seed_base"] != 910000 or parity["seed_stride"] != 1013:
            raise ValueError
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("endpoint-grid parity30 contract mismatch") from exc


def _validate_parity_runs(frame):
    if tuple(frame.columns) != _PARITY_COLUMNS:
        raise ValueError("parity runs schema mismatch")
    if len(frame) != 120:
        raise ValueError("parity runs must contain exactly 120 rows")
    if sorted(frame["glass"].unique().tolist()) != list(range(30)):
        raise ValueError("parity runs glass cohort mismatch")
    if not frame.groupby("glass", sort=True).size().eq(4).all():
        raise ValueError("parity runs must contain four arms per glass")
    if frame["arm"].value_counts().to_dict() != {
        "forward": 30,
        "repeat": 30,
        "reverse": 30,
        "trans": 30,
    }:
        raise ValueError("parity runs arm cohort mismatch")
    expected_seeds = 910000 + 1013 * frame["glass"].to_numpy(dtype=int)
    if not np.array_equal(frame["parent_seed"].to_numpy(dtype=int), expected_seeds):
        raise ValueError("parity runs seed cohort mismatch")
    if not np.all(frame["n"].to_numpy(dtype=int) == 1024):
        raise ValueError("parity runs particle count mismatch")
    if not np.all(frame["T_prep"].to_numpy(dtype=float) == 0.07):
        raise ValueError("parity runs preparation temperature mismatch")
    numeric = frame[
        [
            "frame_normal_x",
            "frame_normal_y",
            "frame_offset",
            "frame_period",
            "u_int",
        ]
    ].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("parity run coordinates must be finite")
    calibration = parity_sign_calibration(frame)
    return calibration


def _arm_gamma(arms):
    mapping = {"forward": 0.2, "repeat": 0.2, "reverse": -0.2, "trans": 0.2}
    try:
        return np.asarray([mapping[str(arm)] for arm in arms], dtype=float)
    except KeyError as exc:
        raise ValueError(f"unknown parity arm {exc.args[0]!r}") from exc


def _material_rows(runs):
    converted = material_frame(
        runs["frame_normal_x"].to_numpy(dtype=float),
        runs["frame_normal_y"].to_numpy(dtype=float),
        runs["frame_period"].to_numpy(dtype=float),
        runs["u_int"].to_numpy(dtype=float),
        _arm_gamma(runs["arm"]),
    )
    output = pd.DataFrame(
        {
            "dataset": "parity",
            "condition": "parity30_T0.07",
            "parent_id": [
                f"N1024_T0.0700_s{seed}"
                for seed in runs["parent_seed"].to_numpy(dtype=int)
            ],
            "parent_index": runs["glass"].to_numpy(dtype=int),
            "parent_seed": runs["parent_seed"].to_numpy(dtype=int),
            "arm": runs["arm"].astype(str).to_numpy(),
            "score_field": "soft10",
            "frame_normal_x": runs["frame_normal_x"].to_numpy(dtype=float),
            "frame_normal_y": runs["frame_normal_y"].to_numpy(dtype=float),
            "material_normal_x": converted["normal_x"],
            "material_normal_y": converted["normal_y"],
            "material_scale": converted["material_scale"],
            "frame_period": runs["frame_period"].to_numpy(dtype=float),
            "material_period": converted["period"],
            "source_band_coordinate": runs["u_int"].to_numpy(dtype=float),
            "aligned_band_offset": converted["offset"],
            "alignment_applied": True,
            "soft10_percentile": np.nan,
            "soft10_error": np.nan,
            "soft10_capture": pd.NA,
            "capacity_percentile": np.nan,
            "capacity_error": np.nan,
            "capacity_capture": pd.NA,
            "capacity_soft10_landscape_rho": np.nan,
        }
    )
    return output


def _validate_parity_rows(rows, runs):
    if tuple(rows.columns) != _PARITY_ROW_COLUMNS:
        raise ValueError("parity metric rows schema mismatch")
    if len(rows) != 60:
        raise ValueError("parity metric table must contain exactly 60 rows")
    if rows["arm"].value_counts().to_dict() != {"forward": 30, "reverse": 30}:
        raise ValueError("parity metric rows arm cohort mismatch")
    if sorted(rows["glass"].unique().tolist()) != list(range(30)):
        raise ValueError("parity metric rows glass cohort mismatch")
    if not rows.groupby(["glass", "arm"], sort=True).size().eq(1).all():
        raise ValueError("parity metric rows must contain one row per glass and arm")
    expected_seeds = 910000 + 1013 * rows["glass"].to_numpy(dtype=int)
    if not np.array_equal(rows["seed"].to_numpy(dtype=int), expected_seeds):
        raise ValueError("parity metric rows seed cohort mismatch")

    selected = runs.loc[runs["arm"].isin(("forward", "reverse"))].copy()
    selected = selected.sort_values(["glass", "arm"], kind="mergesort").reset_index(drop=True)
    ordered = rows.sort_values(["glass", "arm"], kind="mergesort").reset_index(drop=True)
    if not np.array_equal(
        selected[["glass", "arm"]].to_numpy(), ordered[["glass", "arm"]].to_numpy()
    ):
        raise ValueError("parity metric rows do not match parity runs")
    converted = material_frame(
        selected["frame_normal_x"].to_numpy(dtype=float),
        selected["frame_normal_y"].to_numpy(dtype=float),
        selected["frame_period"].to_numpy(dtype=float),
        selected["u_int"].to_numpy(dtype=float),
        _arm_gamma(selected["arm"]),
    )
    comparisons = (
        ("n_hat_x", converted["normal_x"]),
        ("n_hat_y", converted["normal_y"]),
        ("slide_x", converted["slide_x"]),
        ("slide_y", converted["slide_y"]),
        ("t_band", converted["offset"]),
        ("period", converted["period"]),
    )
    for column, expected in comparisons:
        if not np.allclose(
            ordered[column].to_numpy(dtype=float), expected, rtol=0.0, atol=1.0e-12
        ):
            raise ValueError(f"parity material-frame {column} mismatch")
    for column in ("pct_cap", "pct_soft10"):
        values = ordered[column].to_numpy(dtype=float)
        if not np.isfinite(values).all() or np.any((values < 0.0) | (values > 1.0)):
            raise ValueError(f"parity {column} must lie in [0,1]")
    return ordered


def _repeat_max_abs_du(runs):
    pivot = runs.pivot(index="glass", columns="arm", values="u_int")
    return float(np.max(np.abs(pivot["repeat"] - pivot["forward"])))


def _join_parity_metrics(material, rows):
    metrics = rows.rename(
        columns={
            "glass": "parent_index",
            "pct_soft10": "soft10_percentile",
            "err_soft10": "soft10_error",
            "pct_cap": "capacity_percentile",
            "err_min_cap": "capacity_error",
            "cap_capture": "capacity_capture",
            "rho_cap_soft10_landscape": "capacity_soft10_landscape_rho",
        }
    )[
        [
            "parent_index",
            "arm",
            "soft10_percentile",
            "soft10_error",
            "soft10_capture",
            "capacity_percentile",
            "capacity_error",
            "capacity_capture",
            "capacity_soft10_landscape_rho",
        ]
    ]
    output = material.drop(
        columns=[
            "soft10_percentile",
            "soft10_error",
            "soft10_capture",
            "capacity_percentile",
            "capacity_error",
            "capacity_capture",
            "capacity_soft10_landscape_rho",
        ]
    ).merge(metrics, on=["parent_index", "arm"], how="left", validate="one_to_one")
    return output.loc[:, _JOINT_COLUMNS]


def _compare_payload(computed, banked, label="parity result"):
    if isinstance(computed, dict):
        if not isinstance(banked, dict) or set(computed) != set(banked):
            raise ValueError(f"{label} schema mismatch")
        for key in computed:
            _compare_payload(computed[key], banked[key], f"{label}.{key}")
        return
    if isinstance(computed, list):
        if not isinstance(banked, list) or len(computed) != len(banked):
            raise ValueError(f"{label} schema mismatch")
        for index, (left, right) in enumerate(zip(computed, banked)):
            _compare_payload(left, right, f"{label}[{index}]")
        return
    if isinstance(computed, (float, np.floating)):
        if not isinstance(banked, (int, float)) or not np.isclose(
            float(computed), float(banked), rtol=0.0, atol=1.0e-14
        ):
            raise ValueError(f"{label} value mismatch")
        return
    if computed != banked:
        raise ValueError(f"{label} value mismatch")


def _expand_pattern(pattern, label):
    _assert_not_quarantined([pattern])
    matches = [pathlib.Path(value) for value in sorted(glob.glob(pattern))]
    if not matches:
        raise ValueError(f"{label} pattern matched no files: {pattern}")
    _assert_not_quarantined(matches)
    if any(not path.is_file() for path in matches):
        raise ValueError(f"{label} inputs must be files")
    if len({path.resolve() for path in matches}) != len(matches):
        raise ValueError(f"{label} input paths must be unique")
    return matches


def _source_map(paths):
    names = [path.name for path in paths]
    if len(set(names)) != len(names):
        raise ValueError("source filenames must be unique within a condition")
    return {path.name: sha256_file(path) for path in paths}


def _validate_scaleup_frames(outcomes, scores, condition):
    n_particles, temperature, seed_base = _CONDITION_SPECS[condition]
    required_outcomes = {
        "parent_id",
        "parent_index",
        "parent_seed",
        "arm",
        "n",
        "T_prep",
        "band_normal_ref_x",
        "band_normal_ref_y",
        "band_period_ref",
        "band_offset_ref",
    }
    missing = sorted(required_outcomes - set(outcomes.columns))
    if missing:
        raise ValueError(f"{condition} outcomes missing columns {missing}")
    if len(outcomes) != 180 or outcomes["parent_id"].nunique() != 60:
        raise ValueError(f"{condition} outcomes must contain 180 rows and 60 parents")
    if outcomes["arm"].value_counts().to_dict() != {
        "displaced": 60,
        "high_softness_plane": 60,
        "low_softness_plane": 60,
    }:
        raise ValueError(f"{condition} outcome arm cohort mismatch")
    if not outcomes.groupby("parent_id", sort=False).size().eq(3).all():
        raise ValueError(f"{condition} outcomes must contain three rows per parent")
    if not np.all(outcomes["n"].to_numpy(dtype=int) == n_particles):
        raise ValueError(f"{condition} particle count mismatch")
    if not np.all(outcomes["T_prep"].to_numpy(dtype=float) == temperature):
        raise ValueError(f"{condition} temperature mismatch")
    expected_seeds = seed_base + 1013 * outcomes["parent_index"].to_numpy(dtype=int)
    if not np.array_equal(outcomes["parent_seed"].to_numpy(dtype=int), expected_seeds):
        raise ValueError(f"{condition} seed cohort mismatch")
    expected_ids = {
        f"N{n_particles}_T{temperature:.4f}_s{seed_base + 1013 * index}"
        for index in range(60)
    }
    if set(outcomes["parent_id"].astype(str)) != expected_ids:
        raise ValueError(f"{condition} parent ID cohort mismatch")

    required_scores = {
        "parent_id",
        "parent_index",
        "family",
        "is_reference_family",
        "period",
        "offset_index",
        "offset",
        "n_offsets",
        "plane_score",
        "n_candidate_planes",
        "softness_field",
    }
    missing = sorted(required_scores - set(scores.columns))
    if missing:
        raise ValueError(f"{condition} scores missing columns {missing}")
    if len(scores) != 3840 or scores["parent_id"].nunique() != 60:
        raise ValueError(f"{condition} scores must contain 3,840 rows and 60 parents")
    if set(scores["parent_id"].astype(str)) != expected_ids:
        raise ValueError(f"{condition} score parent cohort mismatch")
    if set(scores["family"].astype(str)) != {"reference", "conjugate"}:
        raise ValueError(f"{condition} score family mismatch")
    if not scores.groupby(["parent_id", "family"], sort=False).size().eq(32).all():
        raise ValueError(f"{condition} scores must contain 32 offsets per family")
    if not np.all(scores["n_offsets"].to_numpy(dtype=int) == 32):
        raise ValueError(f"{condition} score offset count mismatch")
    if not np.all(scores["n_candidate_planes"].to_numpy(dtype=int) == 64):
        raise ValueError(f"{condition} score candidate count mismatch")
    if set(scores["softness_field"].astype(str)) != {"propensity_trace"}:
        raise ValueError(f"{condition} score field mismatch")
    for _, group in scores.groupby(["parent_id", "family"], sort=False):
        if sorted(group["offset_index"].to_numpy(dtype=int).tolist()) != list(range(32)):
            raise ValueError(f"{condition} score offset-index grid mismatch")


def _load_scaleup(entries):
    if len(entries) != len(_CONDITIONS):
        raise ValueError("exactly seven scaleup conditions are required")
    keyed = {}
    for condition, outcome_pattern, score_pattern in entries:
        if condition in keyed:
            raise ValueError(f"duplicate scaleup condition {condition!r}")
        if condition not in _CONDITION_SPECS:
            raise ValueError(f"unknown scaleup condition {condition!r}")
        keyed[condition] = (outcome_pattern, score_pattern)
    if set(keyed) != set(_CONDITIONS):
        raise ValueError("scaleup condition set mismatch")

    frames = []
    sources = {}
    summaries = {}
    for condition in _CONDITIONS:
        outcome_paths = _expand_pattern(keyed[condition][0], f"{condition} outcomes")
        score_paths = _expand_pattern(keyed[condition][1], f"{condition} scores")
        if condition == "size_n4096":
            if len(outcome_paths) != 60 or len(score_paths) != 60:
                raise ValueError("size_n4096 requires exactly 60 outcome and 60 score shards")
        elif len(outcome_paths) != 1 or len(score_paths) != 1:
            raise ValueError(f"{condition} requires one outcome and one score file")
        outcome_shas = _source_map(outcome_paths)
        score_shas = _source_map(score_paths)
        actual_aggregates = {
            "outcomes": canonical_hash(outcome_shas),
            "scores": canonical_hash(score_shas),
        }
        if actual_aggregates != _SCALEUP_AGGREGATE_SHAS[condition]:
            raise ValueError(f"{condition} source SHA-256 mismatch")
        outcomes = pd.concat(
            [pd.read_parquet(path) for path in outcome_paths], ignore_index=True
        )
        scores = pd.concat(
            [pd.read_parquet(path) for path in score_paths], ignore_index=True
        )
        _validate_scaleup_frames(outcomes, scores, condition)
        rows = positive_control_rows(outcomes, scores, condition=condition)
        if len(rows) != 60:
            raise ValueError(f"{condition} positive control must contain 60 rows")
        values = rows["soft10_percentile"].to_numpy(dtype=float)
        errors = rows["soft10_error"].to_numpy(dtype=float)
        summaries[condition] = {
            "n_parents": 60,
            "score_field": "propensity_trace",
            "mean_percentile": float(values.mean()),
            "median_percentile": float(np.median(values)),
            "wilcoxon_p": float(stats.wilcoxon(values - 0.5).pvalue),
            "mean_error": float(errors.mean()),
            "median_error": float(np.median(errors)),
            "capture_rate": float(rows["soft10_capture"].astype(bool).mean()),
        }
        sources[condition] = {
            "outcomes": outcome_shas,
            "scores": score_shas,
            "outcomes_aggregate": actual_aggregates["outcomes"],
            "scores_aggregate": actual_aggregates["scores"],
        }
        frames.append(rows.loc[:, _JOINT_COLUMNS])
    return frames, summaries, sources


def _load_inputs(args):
    parity_paths = {
        "parity_runs": pathlib.Path(args.parity_runs),
        "parity_result": pathlib.Path(args.parity_result),
        "parity_rows": pathlib.Path(args.parity_rows),
        "parity_code": pathlib.Path(args.parity_code),
        "endpoint_grid": pathlib.Path(args.endpoint_grid),
    }
    _assert_not_quarantined(parity_paths.values())
    for label, path in parity_paths.items():
        if not path.is_file():
            raise ValueError(f"input file does not exist: {path}")
        expected = _ENDPOINT_FILE_SHA if label == "endpoint_grid" else _PARITY_SHAS[label]
        digest = sha256_file(path)
        if digest != expected:
            raise ValueError(f"{label} SHA-256 mismatch: {digest} != {expected}")

    endpoint = _read_json(parity_paths["endpoint_grid"], "endpoint-grid")
    _validate_endpoint_grid(endpoint)
    runs = pd.read_csv(parity_paths["parity_runs"])
    calibration = _validate_parity_runs(runs)
    parity_rows = _validate_parity_rows(
        pd.read_csv(parity_paths["parity_rows"]), runs
    )
    parity_metrics = summarize_parity_metrics(
        parity_rows, repeat_max_abs_du=_repeat_max_abs_du(runs)
    )
    banked_result = _read_json(parity_paths["parity_result"], "parity result")
    _compare_payload(parity_metrics, banked_result)
    scaleup_rows, scaleup_metrics, scaleup_sources = _load_scaleup(args.scaleup)
    sources = {
        **_PARITY_SHAS,
        "endpoint_grid_file": _ENDPOINT_FILE_SHA,
        "scaleup": scaleup_sources,
    }
    metrics = {"parity": parity_metrics, "scaleup": scaleup_metrics}
    return runs, parity_rows, scaleup_rows, calibration, metrics, sources


def _write_output(
    frame,
    target,
    *,
    created_utc,
    source_sha256,
    calibration,
    metrics,
):
    config = {
        "analysis": "C10 sign-corrected parity and scale-up joint table",
        "alignment_formula": "((P-u_int)%P)/m",
        "conditions": list(_CONDITIONS),
        "parity_seed_base": 910000,
        "parity_seed_stride": 1013,
    }
    extra = {
        "codimension_created_utc": created_utc,
        "source_sha256_json": json.dumps(
            source_sha256, sort_keys=True, separators=(",", ":")
        ),
        "endpoint_grid_sha256": _ENDPOINT_GRID_SHA,
        "calibration_count": calibration.get("count"),
        "calibration_max_abs_residual": calibration.get("max_abs_residual"),
        "calibration_tolerance": calibration.get("tolerance"),
        "calibration_passed": calibration.get("passed"),
        "calibration_identity_scope": calibration.get("identity_scope"),
        "unflipped_calibration_max_abs_residual": calibration.get(
            "unflipped_max_abs_residual"
        ),
        "unflipped_calibration_passed": calibration.get("unflipped_passed"),
        "parity_seed_base": 910000,
        "parity_seed_stride": 1013,
        "alignment_formula": "((P-u_int)%P)/m",
        "metrics_json": json.dumps(metrics, sort_keys=True, separators=(",", ":")),
    }
    with tempfile.TemporaryDirectory(prefix=".a071-parity-", dir=target.parent) as name:
        temporary = pathlib.Path(name) / target.name
        registry.write_table(
            frame,
            temporary,
            produced_by="a071_parity_stage0",
            config=config,
            extra=extra,
        )
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        try:
            os.link(temporary, target)
        except FileExistsError as exc:
            raise ValueError(f"output already exists: {target}") from exc


def run(args):
    _validate_created_utc(args.created_utc)
    output = pathlib.Path(args.output_dir)
    if not output.is_dir():
        raise ValueError(f"output directory does not exist: {output}")
    target = output / "parity_scaleup_joint.parquet"
    if os.path.lexists(target):
        raise ValueError(f"output already exists: {target}")
    runs, parity_rows, scaleup_rows, calibration, metrics, sources = _load_inputs(args)
    parity = _join_parity_metrics(_material_rows(runs), parity_rows)
    joint = pd.concat([parity, *scaleup_rows], ignore_index=True)
    if len(joint) != 540:
        raise ValueError("joint table must contain exactly 540 rows")
    _write_output(
        joint,
        target,
        created_utc=args.created_utc,
        source_sha256=sources,
        calibration=calibration,
        metrics=metrics,
    )
    parity_metrics = metrics["parity"]
    return {
        "calibration_count": calibration["count"],
        "calibration_max_abs_residual": calibration["max_abs_residual"],
        "endpoint_grid_sha256": _ENDPOINT_GRID_SHA,
        "output": str(target),
        "parity_capacity_forward": parity_metrics["pct_capacity_forward"]["mean"],
        "parity_soft10_all": parity_metrics["pct_soft10_all"]["mean"],
        "parity_soft10_forward": parity_metrics["pct_soft10_forward"]["mean"],
        "parity_soft10_forward_p": parity_metrics["pct_soft10_forward"][
            "wilcoxon_p"
        ],
        "rows": len(joint),
        "unflipped_calibration_passed": calibration["unflipped_passed"],
    }


def main(argv=None):
    args = build_parser().parse_args(argv)
    summary = run(args)
    line = json.dumps(summary, sort_keys=True, separators=(",", ":"))
    try:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()
    except BrokenPipeError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
