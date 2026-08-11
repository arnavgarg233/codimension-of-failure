#!/usr/bin/env python3
"""Deterministically recompute the five-rung annealing capture ladder."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

DEFAULT_INPUT = Path(
    "/Users/arnavgarg/BrittleDuct/results/plane_selection_scaleup"
)
DEFAULT_DEEP_INPUT = Path(
    "/Users/arnavgarg/A071_RESULTS/repo_results/plane_selection_scaleup/depth_t0035.parquet"
)
ARM = "high_softness_plane"
CAPTURE_TOLERANCE = 1.5
ANCHOR_ABS_TOLERANCE = 5e-5
RUNG_SPECS = (
    ("depth_t035", 0.35, "release"),
    ("depth_t011", 0.11, "release"),
    ("base_n1024_t007", 0.07, "release"),
    ("depth_t005", 0.05, "release"),
    ("depth_t0035", 0.035, "consolidated_archive"),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_bytes(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def all_exact(values: pd.Series, expected: float) -> bool:
    array = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
    return bool(np.all(np.isfinite(array)) and np.all(array == expected))


def recompute(input_dir: Path, deep_input: Path) -> dict[str, object]:
    input_dir = input_dir.resolve()
    deep_input = deep_input.resolve()
    input_files: dict[str, dict[str, object]] = {}
    rung_results: list[dict[str, object]] = []
    checks: dict[str, bool] = {}

    for key, expected_temperature, source in RUNG_SPECS:
        path = (
            deep_input
            if source == "consolidated_archive"
            else input_dir / f"{key}.parquet"
        )
        if not path.is_file():
            raise FileNotFoundError(path)
        input_files[key] = {
            "path": str(path),
            "source": source,
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }

        frame = pd.read_parquet(path)
        required = {
            "T_prep",
            "abs_placement_error",
            "arm",
            "band_period_target",
            "capture_chance",
            "capture_tol",
            "captured",
            "edit_is_on_target_plane",
            "halfwidth",
            "is_treatment",
            "n",
            "parent_id",
            "selector_variant",
        }
        missing = sorted(required - set(frame.columns))
        if missing:
            raise RuntimeError(f"{key}: missing columns {missing}")

        treatment = frame.loc[frame["arm"].astype(str) == ARM].copy()
        errors = pd.to_numeric(
            treatment["abs_placement_error"], errors="coerce"
        ).to_numpy(dtype=np.float64)
        periods = pd.to_numeric(
            treatment["band_period_target"], errors="coerce"
        ).to_numpy(dtype=np.float64)
        tolerances = pd.to_numeric(
            treatment["capture_tol"], errors="coerce"
        ).to_numpy(dtype=np.float64)
        if not (
            np.all(np.isfinite(errors))
            and np.all(np.isfinite(periods))
            and np.all(periods > 0.0)
            and np.all(np.isfinite(tolerances))
        ):
            raise RuntimeError(f"{key}: non-finite endpoint geometry")

        captured = errors <= CAPTURE_TOLERANCE
        chance_per_parent = np.minimum(
            1.0, 2.0 * CAPTURE_TOLERANCE / periods
        )
        recorded_captured = pd.to_numeric(
            treatment["captured"], errors="coerce"
        ).to_numpy(dtype=np.float64)
        recorded_chance = pd.to_numeric(
            treatment["capture_chance"], errors="coerce"
        ).to_numpy(dtype=np.float64)

        n_parents = int(treatment["parent_id"].nunique())
        capture_count = int(np.count_nonzero(captured))
        capture_rate = float(capture_count / n_parents)
        chance_level = float(chance_per_parent.mean())
        lift = float(capture_rate - chance_level)
        check_prefix = f"{key}."
        per_rung_checks = {
            "source_has_180_rows": len(frame) == 180,
            "source_has_60_parents": frame["parent_id"].nunique() == 60,
            "three_arms_per_parent": bool(
                (frame.groupby("parent_id")["arm"].nunique() == 3).all()
            ),
            "one_treatment_row_per_parent": (
                len(treatment) == 60
                and n_parents == 60
                and bool((treatment.groupby("parent_id").size() == 1).all())
            ),
            "n_is_1024": bool((treatment["n"].astype(int) == 1024).all()),
            "temperature_exact": all_exact(
                treatment["T_prep"], expected_temperature
            ),
            "arm_is_treatment": bool(treatment["is_treatment"].astype(bool).all()),
            "edit_is_on_target_plane": bool(
                treatment["edit_is_on_target_plane"].astype(bool).all()
            ),
            "cross_family_selector": bool(
                (treatment["selector_variant"].astype(str) == "cross_family").all()
            ),
            "halfwidth_is_1p5": all_exact(
                treatment["halfwidth"], CAPTURE_TOLERANCE
            ),
            "capture_tolerance_is_1p5": bool(
                np.all(tolerances == CAPTURE_TOLERANCE)
            ),
            "capture_indicator_recomputed": bool(
                np.array_equal(recorded_captured.astype(bool), captured)
                and np.all(recorded_captured == captured.astype(np.float64))
            ),
            "chance_recomputed_from_period": bool(
                np.max(np.abs(recorded_chance - chance_per_parent)) <= 1e-15
            ),
        }
        checks.update(
            {check_prefix + name: passed for name, passed in per_rung_checks.items()}
        )

        rung_results.append(
            {
                "condition_key": key,
                "source": source,
                "T_prep": expected_temperature,
                "annealing_depth_rank": len(rung_results) + 1,
                "n_parent_glasses": n_parents,
                "capture_count": capture_count,
                "capture_rate": capture_rate,
                "chance_level_parent_mean": chance_level,
                "lift_capture_minus_chance": lift,
                "tolerance": {
                    "value_diameters": CAPTURE_TOLERANCE,
                    "comparison": "abs_placement_error <= tolerance",
                    "chance_formula_per_parent": "min(1, 2*tolerance/band_period_target)",
                },
                "conditioning": {
                    "arm": ARM,
                    "selector_variant": "cross_family",
                    "endpoint_frame": "target plane family",
                    "included": "all 60 parent glasses, one treatment row per parent",
                    "not_conditioned_on": [
                        "plane switching",
                        "target family",
                        "localisation strength",
                        "incumbent distance",
                        "capture outcome",
                    ],
                },
            }
        )

    temperatures = np.asarray(
        [row["T_prep"] for row in rung_results], dtype=np.float64
    )
    depth_ranks = np.asarray(
        [row["annealing_depth_rank"] for row in rung_results], dtype=np.float64
    )
    capture_rates = np.asarray(
        [row["capture_rate"] for row in rung_results], dtype=np.float64
    )
    lifts = np.asarray(
        [row["lift_capture_minus_chance"] for row in rung_results],
        dtype=np.float64,
    )
    rank_correlations = {
        "n_rungs": len(rung_results),
        "capture_rate_vs_T_prep_spearman_rho": float(
            spearmanr(temperatures, capture_rates).statistic
        ),
        "lift_vs_T_prep_spearman_rho": float(
            spearmanr(temperatures, lifts).statistic
        ),
        "capture_rate_vs_increasing_annealing_depth_spearman_rho": float(
            spearmanr(depth_ranks, capture_rates).statistic
        ),
        "lift_vs_increasing_annealing_depth_spearman_rho": float(
            spearmanr(depth_ranks, lifts).statistic
        ),
        "interpretation": "descriptive rank ordering across five rungs, not a scaling law",
    }
    base = next(
        row for row in rung_results if row["condition_key"] == "base_n1024_t007"
    )
    base_reconciliation = {
        "independent_reported": {
            "capture_rate": 0.2167,
            "chance_level": 0.0955,
            "reported_decimal_places": 4,
        },
        "recomputed_exact": {
            "capture_rate": base["capture_rate"],
            "chance_level": base["chance_level_parent_mean"],
        },
        "absolute_tolerance_for_four_decimal_anchor": ANCHOR_ABS_TOLERANCE,
        "capture_matches": bool(
            abs(float(base["capture_rate"]) - 0.2167) <= ANCHOR_ABS_TOLERANCE
        ),
        "chance_matches": bool(
            abs(float(base["chance_level_parent_mean"]) - 0.0955)
            <= ANCHOR_ABS_TOLERANCE
        ),
    }
    checks["base.capture_anchor_reproduced"] = base_reconciliation[
        "capture_matches"
    ]
    checks["base.chance_anchor_reproduced"] = base_reconciliation[
        "chance_matches"
    ]
    checks["rank.capture_monotone_with_depth"] = (
        abs(
            float(
                rank_correlations[
                    "capture_rate_vs_increasing_annealing_depth_spearman_rho"
                ]
            )
            - 1.0
        )
        <= 1e-15
    )
    checks["rank.lift_monotone_with_depth"] = (
        abs(
            float(
                rank_correlations[
                    "lift_vs_increasing_annealing_depth_spearman_rho"
                ]
            )
            - 1.0
        )
        <= 1e-15
    )

    failed = sorted(name for name, passed in checks.items() if not passed)
    result: dict[str, object] = {
        "schema_version": 1,
        "panel": "annealing_capture_ladder",
        "status": "VERIFIED" if not failed else "FAILED",
        "seed": None,
        "seed_note": "no random operation or resampling is used",
        "independent_unit": "parent glass",
        "n_parent_glass_units_total": int(
            sum(int(row["n_parent_glasses"]) for row in rung_results)
        ),
        "input_files": input_files,
        "producer": {
            "path": str(Path(__file__).resolve()),
            "sha256": sha256_file(Path(__file__).resolve()),
        },
        "method": {
            "rungs": [key for key, _, _ in RUNG_SPECS],
            "release_tree_note": "the completed T_prep 0.035 rung is read from the consolidated archive because it is absent from the release tree",
            "aggregation": "one high-softness treatment row per parent, then parent mean",
            "capture_recomputed_from": "abs_placement_error and fixed 1.5-diameter tolerance",
            "chance_recomputed_from": "per-parent target-family band period",
        },
        "rungs": rung_results,
        "rank_correlations": rank_correlations,
        "base_reconciliation": base_reconciliation,
        "checks": checks,
        "discrepancies": failed,
    }
    result["output_sha256"] = {
        "payload_sha256": hashlib.sha256(canonical_bytes(result)).hexdigest(),
        "scope": "canonical JSON of this object with output_sha256 omitted",
    }
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--deep-input", type=Path, default=DEFAULT_DEEP_INPUT)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = recompute(args.input_dir, args.deep_input)
    write_json(args.output, result)
    print(result["status"])
    return 0 if result["status"] == "VERIFIED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
