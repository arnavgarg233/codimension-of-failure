#!/usr/bin/env python3
"""Stage-0 item 0.7: re-derive the U1 closure from clean banked sources.

The five live plane-selection scale-up outcome and score pairs, the clean
displaced-fix candidate geometry, the clean displaced lookup, and the frozen
A071 endpoint-grid chain are the only inputs. The quarantined closure note is
refused by path. Nothing is simulated, nothing is appended to a receipt chain,
and the single output is written atomically and create-only.
"""

import argparse
import json
import os
import pathlib
import re
import tempfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from codimension.harness.a071_u1 import (
    ARMS,
    BALANCED_DISTANCE_TOL,
    C11_CAVEAT,
    CONDITIONS,
    DISPLACED_ARM,
    ENDPOINTS,
    HIGH_ARM,
    LOW_ARM,
    MIN_EDIT_SEPARATION,
    ancova_at_zero_gap,
    balanced_pair_summary,
    balanced_pairs,
    c11_diagnostics,
    distance_gap,
    score_at_edit,
)
from codimension.harness.hashing import canonical_hash, sha256_file

_OUTPUT_NAME = "u1_closure.json"
_R_PERT = 2.5
_N_GLASSES = 300
_N_ROWS = 900
_GLASSES_PER_CONDITION = 60
_N_CANDIDATE_PLANES = 64
_N_CANDIDATE_ROWS = _N_GLASSES * _N_CANDIDATE_PLANES
_EXPECTED_SHAS = {
    "base_n1024_t007": "59503677320432a4fcd8d909f9571a2d0e84b1a83742d56e82c7d8bf28b31eaa",
    "base_n1024_t007_plane_scores": "8733cb6c73081c41e170371315b4f51bbb623e8812251254611af2b0bc159dae",
    "depth_t005": "7ed3093a12e78c2c24eac9ca51f492915aa12b942217832a23b03de34e8ac413",
    "depth_t005_plane_scores": "5bf023c4a79eb221699b16149b1c4a7236e722c63ec48467f6b7d35ac4201467",
    "depth_t011": "c3b1de300030c6286b4cd7bf99c7e6dd63300d34f63f2455c52326dec2a299ed",
    "depth_t011_plane_scores": "d2cb3967af1caa3e907c548a08d0d02fcd7ae7995ebe4b608cf2ad49d6c0728f",
    "depth_t035": "017a6c45164be5c610b971578be4328c92887c99b5f9076a76db623030928c26",
    "depth_t035_plane_scores": "ec8a84a44afe4549b4556b90a74643ff80c1bb5c8738d536f9b5c857672c29c9",
    "size_n256": "1ab3f859bb273f9e5caf20af34467334d818d2016e25f5f84c8f785e5ee7127c",
    "size_n256_plane_scores": "5ce78a9eef12a2ace297eadc9a565f24b41996b692b4edff8e643a706c53a663",
}
_CANDIDATE_GEOMETRY_SHA = (
    "660a158f3f447d54b28a605072ed907c09f9989062a14d947d0ea9f2b801efa9"
)
_DISPLACED_LOOKUP_SHA = (
    "39c7c32806ac4873ce18003e83bb0db6c16900669734c8f1798e2221e99c48a4"
)
_ENDPOINT_GRID_SHA = (
    "c9fae1ee4d5a2fa9b98d66bf17d3877a247ccdba19110a421480831cb8cd34e9"
)
_RUN_COLUMNS = (
    "arm",
    "parent_id",
    "plane_score_source_plane",
    "dist_to_incumbent_band",
    "abs_placement_error",
    "captured",
    "target_is_reference_family",
    "band_period_ref",
    "r_pert",
    "L",
)
_SCORE_COLUMNS = (
    "parent_id",
    "family",
    "offset_index",
    "offset",
    "period",
    "normal_x",
    "normal_y",
    "plane_score",
    "rank",
    "n_in_slab",
    "selected_high",
    "selected_low",
    "L",
)
_GEOMETRY_COLUMNS = (
    "glass",
    "cond",
    "family",
    "offset_index",
    "offset",
    "period",
    "normal_x",
    "normal_y",
    "plane_score",
    "rank",
    "n_in_slab",
    "selected_high",
    "selected_low",
    "center_x",
    "center_y",
    "dist_to_incumbent_band",
)
_LOOKUP_COLUMNS = (
    "glass",
    "family",
    "offset_index",
    "cond",
    "offset",
    "period",
    "normal_x",
    "normal_y",
    "disp_plane_score",
    "disp_plane_rank",
    "disp_n_in_slab",
    "selected_high",
    "selected_low",
    "disp_center_x",
    "disp_center_y",
    "disp_dist_recomputed",
)
_SCORE_AT_EDIT_DEFINITION = (
    "the integrated softness of the plane each run actually edited: the source "
    "plane for the two selected arms, and the half-period shifted candidate "
    "plane recovered from the banked displaced lookup for the displaced arm"
)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="a071_u1_stage0.py",
        description="Re-derive the U1 closure from clean banked sources.",
    )
    parser.add_argument("--scaleup-dir", required=True)
    parser.add_argument("--candidate-geometry", required=True)
    parser.add_argument("--displaced-lookup", required=True)
    parser.add_argument("--endpoint-grid", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--created-utc", required=True)
    return parser


def _assert_inputs_not_quarantined(paths):
    for given in paths:
        resolved = pathlib.Path(given).resolve()
        lowered = tuple(part.lower() for part in resolved.parts)
        if (
            any("quarantine" in part for part in lowered)
            or any(part.startswith("20260802t0305_") for part in lowered)
            or any("canonical_u1_closure" in part for part in lowered)
            or any("portfolio_plan_20260802" in part for part in lowered)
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


def _validate_output(output_dir):
    output = pathlib.Path(output_dir)
    if not output.is_dir():
        raise ValueError(f"output directory does not exist: {output}")
    target = output / _OUTPUT_NAME
    if os.path.lexists(target):
        raise ValueError(f"output already exists: {target}")
    return output, target


def _scaleup_paths(scaleup_dir):
    root = pathlib.Path(scaleup_dir)
    if not root.is_dir():
        raise ValueError(f"scale-up directory does not exist: {root}")
    paths = {}
    for condition in CONDITIONS:
        paths[condition] = root / f"{condition}.parquet"
        paths[f"{condition}_plane_scores"] = root / f"{condition}_plane_scores.parquet"
    for name, path in paths.items():
        if not path.is_file():
            raise ValueError(f"scale-up input does not exist: {path}")
    return paths


def _verify_sha(path, expected, label):
    digest = sha256_file(path)
    if digest != expected:
        raise ValueError(f"{label} SHA-256 mismatch: {digest} != {expected}")


def _read_json(path, label):
    try:
        payload = json.loads(path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read {label} JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} JSON must contain an object")
    return payload


def _validate_endpoint_grid(payload):
    """Pin the frozen A071 endpoint grid by the semantic SHA of its one record."""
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
    return _ENDPOINT_GRID_SHA


def _load_runs(scaleup_dir):
    paths = _scaleup_paths(scaleup_dir)
    frames = []
    for condition in CONDITIONS:
        frame = pd.read_parquet(paths[condition])
        missing = [column for column in _RUN_COLUMNS if column not in frame.columns]
        if missing:
            raise ValueError(f"{condition} outcomes are missing columns: {missing}")
        frame = frame.assign(cond=condition)
        frames.append(frame)
    runs = pd.concat(frames, ignore_index=True)
    runs["glass"] = runs["cond"].astype(str) + "/" + runs["parent_id"].astype(str)
    runs["arm"] = runs["arm"].astype(str)
    runs["captured"] = runs["captured"].astype(float)
    return runs.sort_values(["glass", "arm"]).reset_index(drop=True)


def _load_scores(scaleup_dir):
    paths = _scaleup_paths(scaleup_dir)
    frames = []
    for condition in CONDITIONS:
        frame = pd.read_parquet(paths[f"{condition}_plane_scores"])
        missing = [column for column in _SCORE_COLUMNS if column not in frame.columns]
        if missing:
            raise ValueError(f"{condition} scores are missing columns: {missing}")
        frame = frame.assign(cond=condition)
        frames.append(frame)
    scores = pd.concat(frames, ignore_index=True)
    scores["glass"] = scores["cond"].astype(str) + "/" + scores["parent_id"].astype(str)
    scores["family"] = scores["family"].astype(str)
    return scores


def _validate_runs(runs):
    if len(runs) != _N_ROWS:
        raise ValueError(f"scale-up outcomes must contain exactly {_N_ROWS} runs")
    if runs["glass"].nunique() != _N_GLASSES:
        raise ValueError(f"scale-up outcomes must cover exactly {_N_GLASSES} glasses")
    per_condition = runs.groupby("cond")["glass"].nunique()
    if sorted(per_condition.index) != sorted(CONDITIONS) or not (
        per_condition == _GLASSES_PER_CONDITION
    ).all():
        raise ValueError(
            f"every condition must contribute {_GLASSES_PER_CONDITION} glasses"
        )
    arms = runs.groupby("glass")["arm"].apply(lambda values: tuple(sorted(values)))
    if not (arms == tuple(sorted(ARMS))).all():
        raise ValueError(f"every glass must carry exactly the three arms {ARMS}")
    if runs["plane_score_source_plane"].isna().any():
        raise ValueError("source-plane scores must be present in every run")
    for column in (
        "dist_to_incumbent_band",
        "abs_placement_error",
        "captured",
        "band_period_ref",
        "L",
    ):
        values = runs[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"runs {column} must be finite")
    radii = np.unique(runs["r_pert"].to_numpy(dtype=float))
    if radii.tolist() != [_R_PERT] or 2.0 * _R_PERT != MIN_EDIT_SEPARATION:
        raise ValueError("edit radius must pin the minimum separation at 5.0")
    lengths = runs.groupby("glass")["L"].nunique()
    if not (lengths == 1).all():
        raise ValueError("every glass must have one box length")
    return runs


def _validate_scores(scores, runs):
    if len(scores) != _N_CANDIDATE_ROWS:
        raise ValueError(f"scale-up scores must contain exactly {_N_CANDIDATE_ROWS:,} rows")
    if set(scores["glass"]) != set(runs["glass"]):
        raise ValueError("scale-up scores and outcomes must cover the same glasses")
    per_glass = scores.groupby("glass").size()
    if not (per_glass == _N_CANDIDATE_PLANES).all():
        raise ValueError(
            f"every glass must score exactly {_N_CANDIDATE_PLANES} candidate planes"
        )
    return scores


def _validate_candidate_geometry(candidates, runs):
    if tuple(candidates.columns) != _GEOMETRY_COLUMNS:
        raise ValueError("candidate geometry schema mismatch")
    if len(candidates) != _N_CANDIDATE_ROWS:
        raise ValueError(
            f"candidate geometry must contain exactly {_N_CANDIDATE_ROWS:,} rows"
        )
    if set(candidates["glass"]) != set(runs["glass"]):
        raise ValueError("candidate geometry and outcomes must cover the same glasses")
    per_glass = candidates.groupby("glass").size()
    if not (per_glass == _N_CANDIDATE_PLANES).all():
        raise ValueError(
            f"every glass must carry exactly {_N_CANDIDATE_PLANES} candidate planes"
        )
    for column in ("plane_score", "dist_to_incumbent_band", "center_x", "center_y"):
        if not np.isfinite(candidates[column].to_numpy(dtype=float)).all():
            raise ValueError(f"candidate geometry {column} must be finite")
    return candidates


def _validate_displaced_lookup(lookup, runs):
    if tuple(lookup.columns) != _LOOKUP_COLUMNS:
        raise ValueError("displaced lookup schema mismatch")
    if len(lookup) != _N_GLASSES:
        raise ValueError(f"displaced lookup must contain exactly {_N_GLASSES} rows")
    if lookup["glass"].nunique() != _N_GLASSES:
        raise ValueError("displaced lookup glasses must be unique")
    if set(lookup["glass"]) != set(runs["glass"]):
        raise ValueError("displaced lookup and outcomes must cover the same glasses")
    for column in ("disp_plane_score", "disp_plane_rank"):
        if not np.isfinite(lookup[column].to_numpy(dtype=float)).all():
            raise ValueError(f"displaced lookup {column} must be finite")
    return lookup


def _cross_check_candidate_geometry(candidates, scores):
    merged = candidates.merge(
        scores[
            [
                "glass",
                "family",
                "offset_index",
                "offset",
                "period",
                "normal_x",
                "normal_y",
                "plane_score",
                "rank",
                "n_in_slab",
                "selected_high",
                "selected_low",
                "L",
            ]
        ],
        on=["glass", "family", "offset_index"],
        how="left",
        validate="1:1",
        suffixes=("", "_live"),
    )
    if len(merged) != len(candidates) or merged["plane_score_live"].isna().any():
        raise ValueError("candidate geometry rows are not all in the live score files")
    for column in (
        "offset",
        "period",
        "normal_x",
        "normal_y",
        "plane_score",
        "rank",
        "n_in_slab",
    ):
        deviation = np.abs(
            merged[column].to_numpy(dtype=float)
            - merged[f"{column}_live"].to_numpy(dtype=float)
        ).max()
        if deviation != 0.0:
            raise ValueError(
                f"candidate geometry {column} disagrees with the live scores"
            )
    for column in ("selected_high", "selected_low"):
        if not (merged[column] == merged[f"{column}_live"]).all():
            raise ValueError(
                f"candidate geometry {column} disagrees with the live scores"
            )
    return merged


def _load_inputs(args):
    geometry_path = pathlib.Path(args.candidate_geometry)
    lookup_path = pathlib.Path(args.displaced_lookup)
    endpoint_path = pathlib.Path(args.endpoint_grid)
    scaleup = _scaleup_paths(args.scaleup_dir)
    _assert_inputs_not_quarantined(
        [geometry_path, lookup_path, endpoint_path, *scaleup.values()]
    )
    for path in (geometry_path, lookup_path, endpoint_path):
        if not path.is_file():
            raise ValueError(f"input file does not exist: {path}")
    for name, path in scaleup.items():
        _verify_sha(path, _EXPECTED_SHAS[name], name)
    _verify_sha(geometry_path, _CANDIDATE_GEOMETRY_SHA, "candidate geometry")
    _verify_sha(lookup_path, _DISPLACED_LOOKUP_SHA, "displaced lookup")
    _validate_endpoint_grid(_read_json(endpoint_path, "endpoint-grid"))
    runs = _validate_runs(_load_runs(args.scaleup_dir))
    scores = _validate_scores(_load_scores(args.scaleup_dir), runs)
    candidates = _validate_candidate_geometry(
        pd.read_parquet(geometry_path), runs
    )
    lookup = _validate_displaced_lookup(pd.read_parquet(lookup_path), runs)
    _cross_check_candidate_geometry(candidates, scores)
    shas = {
        "candidate_geometry_sha256": _CANDIDATE_GEOMETRY_SHA,
        "displaced_lookup_sha256": _DISPLACED_LOOKUP_SHA,
        "endpoint_grid_sha256": _ENDPOINT_GRID_SHA,
        "scaleup_outcomes_sha256": {
            condition: _EXPECTED_SHAS[condition] for condition in CONDITIONS
        },
        "scaleup_scores_sha256": {
            condition: _EXPECTED_SHAS[f"{condition}_plane_scores"]
            for condition in CONDITIONS
        },
    }
    return runs, candidates, lookup, shas


def _closure(runs, candidates, lookup, shas, created_utc):
    runs = runs.assign(score_at_edit=score_at_edit(runs, lookup))
    high = runs[runs["arm"] == HIGH_ARM].set_index("glass")
    low = runs[runs["arm"] == LOW_ARM].set_index("glass")
    displaced = runs[runs["arm"] == DISPLACED_ARM].set_index("glass")
    gap = distance_gap(high, displaced)
    ancova = {}
    for endpoint, alternative in ENDPOINTS:
        difference = high[endpoint].astype(float) - displaced[endpoint].reindex(
            high.index
        ).astype(float)
        ancova[endpoint] = ancova_at_zero_gap(
            difference, gap, alternative=alternative
        )
    pairs = balanced_pairs(candidates, high["L"].astype(float))
    high_low_gap = float(
        (
            high["score_at_edit"].astype(float)
            - low["score_at_edit"].reindex(high.index).astype(float)
        ).median()
    )
    balanced = balanced_pair_summary(pairs, high_low_gap)
    c11 = c11_diagnostics(high, low, displaced, lookup)
    incumbent = c11["half_period_identity"]["n_incumbent_family"]
    return {
        "analysis": "U1 clean balanced-control closure",
        "ancova_high_vs_displaced": ancova,
        "arms": list(ARMS),
        "balanced_high_low_pair": balanced,
        "bootstrap": {
            "note": (
                "each endpoint draws its own stream from the fixed seed, so the "
                "percentile bounds and the one-sided p carry the Monte Carlo "
                "noise of 10000 glass resamples"
            ),
            "resampling_unit": "glass",
        },
        "c11_diagnostics": c11,
        "caveats": [
            C11_CAVEAT,
            (
                f"the half-period identity holds exactly in {incumbent} of "
                f"{len(high)} glasses, where the treatment plane is in the "
                "incumbent family and the displaced arm is therefore distance "
                "anti-matched by construction"
            ),
            (
                "no distance-matched control claim is made for the displaced arm; "
                "the balanced high and low candidate pair is the construction "
                "that removes the geometric confound"
            ),
        ],
        "conditions": list(CONDITIONS),
        "created_utc": created_utc,
        "distance_gap_definition": (
            "dist_to_incumbent_band of the treatment arm minus that of the "
            "displaced control, per glass"
        ),
        "endpoints": {endpoint: alternative for endpoint, alternative in ENDPOINTS},
        "glasses_per_condition": {
            condition: int(count)
            for condition, count in runs.groupby("cond")["glass"]
            .nunique()
            .reindex(list(CONDITIONS))
            .items()
        },
        "inputs": shas,
        "n_candidate_planes_per_glass": _N_CANDIDATE_PLANES,
        "n_glasses": int(len(high)),
        "n_rows": int(len(runs)),
        "receipts_written": 0,
        "score_at_edit_definition": _SCORE_AT_EDIT_DEFINITION,
        "unit": "glass",
    }


def _write_closure(output, target, payload):
    body = json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
    with tempfile.TemporaryDirectory(prefix=".u1-closure-", dir=output) as temp_dir:
        temporary = pathlib.Path(temp_dir) / _OUTPUT_NAME
        temporary.write_text(body, encoding="utf-8")
        try:
            os.link(temporary, target)
        except FileExistsError as exc:
            raise ValueError(f"output already exists: {exc.filename}") from exc


def main(argv=None):
    args = build_parser().parse_args(argv)
    _validate_created_utc(args.created_utc)
    output, target = _validate_output(args.output_dir)
    runs, candidates, lookup, shas = _load_inputs(args)
    payload = _closure(runs, candidates, lookup, shas, args.created_utc)
    _write_closure(output, target, payload)
    summary = {
        "balanced_pairs_exist": payload["balanced_high_low_pair"][
            "exists_out_of_n_glasses"
        ],
        "captured_effect_at_zero_gap": payload["ancova_high_vs_displaced"]["captured"][
            "effect_at_zero_distance_gap"
        ],
        "error_effect_at_zero_gap": payload["ancova_high_vs_displaced"][
            "abs_placement_error"
        ]["effect_at_zero_distance_gap"],
        "endpoint_grid_sha256": payload["inputs"]["endpoint_grid_sha256"],
        "fraction_of_the_current_high_low_gap_retained": payload[
            "balanced_high_low_pair"
        ]["fraction_of_the_current_high_low_gap_retained"],
        "n_glasses": payload["n_glasses"],
        "n_rows": payload["n_rows"],
        "output": str(target),
        "receipts_written": 0,
    }
    print(json.dumps(summary, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
