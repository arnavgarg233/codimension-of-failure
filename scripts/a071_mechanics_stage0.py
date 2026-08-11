#!/usr/bin/env python3
import argparse
import json
import os
import pathlib
import re
import tempfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from codimension.harness import registry
from codimension.harness.a071_mechanics import (
    DENOMINATOR_DOSE,
    ENDPOINT_DOSES,
    ENDPOINT_GRID_SHA256,
    REQUIRED_COLUMNS,
    capture_counts,
    endpoint_metrics,
    registry_rows,
    retired_propensity_comparator,
)
from codimension.harness.hashing import canonical_hash, sha256_file

_EXPECTED_SHAS = {
    "dose_rows": "455933db8b4a4b45c72f9d1c6aab46c077c8c47fd8f27ee6be5d28058a7934d2",
    "baseline_rows": "f8822634cb61e91e769423ffeef3386076fa1020cdf33257e9b12a1eb0f4f30d",
}
_OUTPUT_NAME = "mechanics_baseline.parquet"
_SOFT10_FIELD = "soft_mode_trace_k10"
_PROPENSITY_FIELD = "propensity_trace"
_ARMS = ("high_softness_plane", "low_softness_plane")
_N_PARENTS = 30


def build_parser():
    parser = argparse.ArgumentParser(
        prog="a071_mechanics_stage0.py",
        description=(
            "Compute C4 exact-healed mechanics baselines from the banked "
            "soft10 dose rows, never from the propensity baseline."
        ),
    )
    parser.add_argument("--dose-rows", required=True)
    parser.add_argument("--baseline-rows", required=True)
    parser.add_argument(
        "--endpoint-grid",
        required=True,
        help="path to the frozen Stage-0 endpoint-grid chain JSON",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--created-utc", required=True)
    return parser


def _assert_inputs_not_quarantined(paths):
    for given in paths:
        resolved = pathlib.Path(given).resolve()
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


def _validate_endpoint_grid(path):
    try:
        payload = json.loads(path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("cannot read endpoint-grid JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("endpoint-grid JSON must contain an object")
    try:
        if payload["artifact"] != "endpoint_grid" or len(payload["records"]) != 1:
            raise ValueError
        endpoint = payload["records"][0]["payload"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("endpoint-grid chain schema mismatch") from exc
    digest = canonical_hash(endpoint)
    if digest != ENDPOINT_GRID_SHA256:
        raise ValueError(
            f"endpoint-grid semantic SHA-256 mismatch: {digest} != {ENDPOINT_GRID_SHA256}"
        )


def _validate_output(output_dir):
    output = pathlib.Path(output_dir)
    if not output.is_dir():
        raise ValueError(f"output directory does not exist: {output}")
    target = output / _OUTPUT_NAME
    if os.path.lexists(target):
        raise ValueError(f"output already exists: {target}")
    return output, target


def _dose_values(frame):
    return frame["dose"].to_numpy(dtype=float)


def _validate_dose_rows(frame):
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"dose rows schema mismatch: missing {missing}")
    if len(frame) != 240:
        raise ValueError("dose rows must contain exactly 240 rows")
    fields = frame["selector_field"].unique().tolist()
    if fields != [_SOFT10_FIELD]:
        raise ValueError("dose rows must use the soft10 field only")
    arms = sorted(frame["arm"].unique().tolist())
    if arms != sorted(_ARMS):
        raise ValueError("dose rows cohort arms mismatch")
    doses = _dose_values(frame)
    grid = (DENOMINATOR_DOSE, *ENDPOINT_DOSES)
    if any(not np.isclose(doses, dose, rtol=0.0, atol=1e-12).any() for dose in grid):
        raise ValueError("dose rows cohort dose grid mismatch")
    for dose in grid:
        subset = frame[np.isclose(doses, dose, rtol=0.0, atol=1e-12)]
        if len(subset) != 2 * _N_PARENTS or subset["parent_id"].nunique() != _N_PARENTS:
            raise ValueError("dose rows cohort must be 30 parents x 2 arms per dose")
        if subset.duplicated(subset=["parent_id", "arm"]).any():
            raise ValueError("dose rows cohort must hold one row per parent+arm+dose")
    for column in ("du_inherent", "peak_stress", "overshoot"):
        if not np.isfinite(frame[column].to_numpy(dtype=float)).all():
            raise ValueError(f"dose rows {column} must be finite")
    if not frame["captured"].isin([0, 1, 0.0, 1.0, False, True]).all():
        raise ValueError("dose rows captured must be 0/1")
    return frame


def _validate_baseline_rows(frame):
    missing = [
        column
        for column in ("parent_id", "arm", "dose", "selector_field", "peak_stress")
        if column not in frame.columns
    ]
    if missing:
        raise ValueError(f"baseline rows schema mismatch: missing {missing}")
    if len(frame) != 60:
        raise ValueError("baseline rows must contain exactly 60 rows")
    fields = frame["selector_field"].unique().tolist()
    if fields != [_PROPENSITY_FIELD]:
        raise ValueError("baseline rows must be the propensity comparator cohort")
    if not np.isclose(_dose_values(frame), 0.70, rtol=0.0, atol=1e-12).all():
        raise ValueError("baseline rows must all sit at dose 0.70")
    if frame.duplicated(subset=["parent_id", "arm"]).any():
        raise ValueError("baseline rows must hold one row per parent+arm")
    if not np.isfinite(frame["peak_stress"].to_numpy(dtype=float)).all():
        raise ValueError("baseline rows peak_stress must be finite")
    return frame


def _load_inputs(args):
    paths = {
        "dose_rows": pathlib.Path(args.dose_rows),
        "baseline_rows": pathlib.Path(args.baseline_rows),
        "endpoint_grid": pathlib.Path(args.endpoint_grid),
    }
    _assert_inputs_not_quarantined(paths.values())
    frames = {}
    for name, path in paths.items():
        if not path.is_file():
            raise ValueError(f"input file does not exist: {path}")
        if name not in _EXPECTED_SHAS:
            continue
        digest = sha256_file(path)
        if digest != _EXPECTED_SHAS[name]:
            raise ValueError(
                f"{name} SHA-256 mismatch: {digest} != {_EXPECTED_SHAS[name]}"
            )
        frames[name] = pd.read_parquet(path)
    _validate_endpoint_grid(paths["endpoint_grid"])
    return (
        _validate_dose_rows(frames["dose_rows"]),
        _validate_baseline_rows(frames["baseline_rows"]),
    )


def _write_output(output, target, frame, created_utc):
    config = {
        "analysis": "C4 exact-healed mechanics baseline",
        "created_utc": created_utc,
        "denominator": "dose-0.35 same parent+arm, soft10 field",
        "endpoint_doses": list(ENDPOINT_DOSES),
    }
    extra = {
        "source_dose_rows_sha256": _EXPECTED_SHAS["dose_rows"],
        "source_baseline_rows_sha256": _EXPECTED_SHAS["baseline_rows"],
        "endpoint_grid_sha256": ENDPOINT_GRID_SHA256,
        "n_new_runs": 0,
        "aqs_rows_written": 0,
        "codimension_created_utc": created_utc,
    }
    with tempfile.TemporaryDirectory(prefix=".mechanics-", dir=output) as temp_dir:
        temporary = pathlib.Path(temp_dir) / target.name
        registry.write_table(
            frame,
            temporary,
            produced_by="c4_exact_healed_mechanics",
            config=config,
            extra=extra,
        )
        try:
            os.link(temporary, target)
        except FileExistsError as exc:
            raise ValueError(f"output already exists: {exc.filename}") from exc


def main(argv=None):
    args = build_parser().parse_args(argv)
    _validate_created_utc(args.created_utc)
    output, target = _validate_output(args.output_dir)
    dose_rows, baseline_rows = _load_inputs(args)

    frame = registry_rows(dose_rows, baseline_rows)
    primary = endpoint_metrics(dose_rows, 0.70, wilcoxon=True)
    if (primary["n_denominator_healed"], primary["n_denominator"]) != (58, 60):
        raise ValueError("denominator healing must report exactly 58/60")
    capture = capture_counts(dose_rows)
    if capture[0.70] != (21, 60):
        raise ValueError("capture invariant must report exactly 21/60 at dose 0.70")
    comparator = retired_propensity_comparator(dose_rows, baseline_rows)

    _write_output(output, target, frame, args.created_utc)
    summary = {
        "aqs_rows_written": 0,
        "capture_invariant": "21/60",
        "denominator_healed": "58/60",
        "endpoint_grid_sha256": ENDPOINT_GRID_SHA256,
        "endpoint_sha256": sha256_file(target),
        "n_new_runs": 0,
        "output": str(target),
        "overshoot_ratio_mean": primary["overshoot_ratio_mean"],
        "peak_loss_pct": primary["peak_loss_pct"],
        "peak_ratio_mean": primary["peak_ratio_mean"],
        "peak_ratio_median": primary["peak_ratio_median"],
        "retired_defective_peak_loss_pct": comparator["peak_loss_pct"],
        "rows": int(len(frame)),
        "wilcoxon_pvalue": primary["wilcoxon_pvalue"],
        "wilcoxon_statistic": primary["wilcoxon_statistic"],
    }
    print(json.dumps(summary, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
