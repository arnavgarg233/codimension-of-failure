#!/usr/bin/env python3
"""Deterministically recompute the matched-count compact blob comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

DEFAULT_MAP = Path(
    "/Users/arnavgarg/BrittleDuct/results/controllability_map.parquet"
)
DEFAULT_SCORES = Path(
    "/Users/arnavgarg/BrittleDuct/results/controllability_incumbent_scores.parquet"
)
HALFWIDTH = 1.5
BOOTSTRAP_SEED = 20_260_728
BOOTSTRAP_RESAMPLES = 5_000
SAFE_ROUNDED = {
    "point": {
        "rho": 0.0328,
        "ci_low": -0.0238,
        "ci_high": 0.0881,
        "decimals": 4,
    },
    "plane": {
        "rho": 0.2385,
        "ci_low": 0.1484,
        "ci_high": 0.3227,
        "decimals": 4,
    },
}
LEGACY_RECOMPUTE_ROUNDED = {
    "blob": {"rho": 0.105, "ci_low": 0.031, "ci_high": 0.175},
    "plane_minus_blob": {"rho": 0.133, "ci_low": 0.059, "ci_high": 0.210},
    "blob_given_plane": {"rho": 0.003, "ci_low": -0.066, "ci_high": 0.068},
}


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


def plane_mask(
    sites: np.ndarray,
    normal: np.ndarray,
    offset: float,
    period: float,
    gamma: float,
) -> np.ndarray:
    norm = float(np.hypot(normal[0], normal[1]))
    if not math.isfinite(norm) or norm <= 0.0:
        raise RuntimeError("non-finite plane normal")
    unit = normal / norm
    deformed_x = sites[:, 0] + gamma * sites[:, 1]
    coordinate = np.mod(deformed_x * unit[0] + sites[:, 1] * unit[1], period)
    distance = np.mod(coordinate - offset + 0.5 * period, period) - 0.5 * period
    return np.abs(distance) <= HALFWIDTH


def affine_offset(
    centre: np.ndarray, normal: np.ndarray, period: float, gamma: float
) -> float:
    deformed = np.asarray(
        [centre[0] + gamma * centre[1], centre[1]], dtype=np.float64
    )
    return float(np.mod(deformed @ normal, period))


def compact_blob_indices(
    sites: np.ndarray,
    site_indices: np.ndarray,
    centre: np.ndarray,
    length: float,
    gamma: float,
    k: int,
) -> np.ndarray:
    deformed_x = sites[:, 0] + gamma * sites[:, 1]
    centre_x = centre[0] + gamma * centre[1]
    dx = deformed_x - centre_x
    dy = sites[:, 1] - centre[1]

    image_y = np.round(dy / length)
    dy = dy - image_y * length
    dx = dx - image_y * gamma * length
    dx = dx - np.round(dx / length) * length
    distance_squared = dx * dx + dy * dy

    order = np.lexsort((site_indices, distance_squared))
    return order[:k]


def partial_spearman(x: np.ndarray, y: np.ndarray, covariate: np.ndarray) -> float:
    ranked = [rankdata(value, method="average") for value in (x, y, covariate)]
    design = np.column_stack([np.ones(len(x), dtype=np.float64), ranked[2]])
    residual_x = ranked[0] - design @ np.linalg.lstsq(
        design, ranked[0], rcond=None
    )[0]
    residual_y = ranked[1] - design @ np.linalg.lstsq(
        design, ranked[1], rcond=None
    )[0]
    value = float(np.corrcoef(residual_x, residual_y)[0, 1])
    if not math.isfinite(value):
        raise RuntimeError("non-finite partial Spearman coefficient")
    return value


def summarize(
    parent_values: np.ndarray, bootstrap_indices: np.ndarray
) -> dict[str, object]:
    draws = parent_values[bootstrap_indices].mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return {
        "n_parent_glasses": int(len(parent_values)),
        "rho": float(parent_values.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "interval": "percentile parent bootstrap, 2.5 to 97.5 percent",
        "seed": BOOTSTRAP_SEED,
        "n_resamples": BOOTSTRAP_RESAMPLES,
    }


def rounded_match(summary: dict[str, object], expected: dict[str, float], decimals: int) -> bool:
    return all(
        round(float(summary[name]), decimals) == float(expected[name])
        for name in ("rho", "ci_low", "ci_high")
    )


def recompute(map_path: Path, scores_path: Path) -> dict[str, object]:
    map_path = map_path.resolve()
    scores_path = scores_path.resolve()
    map_frame = pd.read_parquet(map_path)
    scores_frame = pd.read_parquet(scores_path)

    map_required = {
        "L",
        "band_normal_ref_x",
        "band_normal_ref_y",
        "band_period_ref",
        "chi",
        "gamma_field",
        "local_propensity_mean",
        "parent_id",
        "parent_index",
        "tile_center_x",
        "tile_center_y",
    }
    score_required = {
        "local_propensity_mean",
        "parent_id",
        "parent_index",
        "site_index",
        "site_kind",
        "site_x",
        "site_y",
    }
    missing_map = sorted(map_required - set(map_frame.columns))
    missing_scores = sorted(score_required - set(scores_frame.columns))
    if missing_map or missing_scores:
        raise RuntimeError(
            f"missing columns: map={missing_map}, incumbent_scores={missing_scores}"
        )

    parents = np.sort(map_frame["parent_index"].unique())
    if not np.array_equal(parents, np.sort(scores_frame["parent_index"].unique())):
        raise RuntimeError("parent inventories do not match")

    analysis_parts: list[pd.DataFrame] = []
    matched_counts: list[int] = []
    for parent in parents:
        mapped = map_frame.loc[map_frame["parent_index"] == parent].copy()
        grid = scores_frame.loc[
            (scores_frame["parent_index"] == parent)
            & (scores_frame["site_kind"].astype(str) == "score_grid")
        ].sort_values("site_index", kind="mergesort")
        if len(mapped) != 36 or len(grid) != 256:
            raise RuntimeError(
                f"parent {parent}: expected 36 map rows and 256 score sites"
            )
        if grid["site_index"].duplicated().any():
            raise RuntimeError(f"parent {parent}: duplicate score-grid site index")

        sites = grid[["site_x", "site_y"]].to_numpy(dtype=np.float64)
        site_indices = grid["site_index"].to_numpy(dtype=np.int64)
        field = grid["local_propensity_mean"].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(sites)) or not np.all(np.isfinite(field)):
            raise RuntimeError(f"parent {parent}: non-finite score grid")

        plane_scores: list[float] = []
        blob_scores: list[float] = []
        for row in mapped.itertuples(index=False):
            centre = np.asarray(
                [row.tile_center_x, row.tile_center_y], dtype=np.float64
            )
            normal = np.asarray(
                [row.band_normal_ref_x, row.band_normal_ref_y], dtype=np.float64
            )
            length = float(row.L)
            period = float(row.band_period_ref)
            gamma = float(row.gamma_field)
            offset = affine_offset(centre, normal, period, gamma)
            slab = plane_mask(sites, normal, offset, period, gamma)
            k = int(np.count_nonzero(slab))
            if k < 3:
                raise RuntimeError(f"parent {parent}: slab has only {k} sites")
            nearest = compact_blob_indices(
                sites, site_indices, centre, length, gamma, k
            )
            if len(nearest) != k:
                raise RuntimeError("blob and slab counts differ")
            plane_scores.append(float(field[slab].mean()))
            blob_scores.append(float(field[nearest].mean()))
            matched_counts.append(k)

        mapped["propensity_point"] = pd.to_numeric(
            mapped["local_propensity_mean"], errors="raise"
        ).to_numpy(dtype=np.float64)
        mapped["propensity_plane"] = np.asarray(
            plane_scores, dtype=np.float64
        )
        mapped["propensity_blob"] = np.asarray(blob_scores, dtype=np.float64)
        analysis_parts.append(mapped)

    analysis = pd.concat(analysis_parts, ignore_index=True)
    coefficient_rows: list[dict[str, object]] = []
    point_values: list[float] = []
    plane_values: list[float] = []
    blob_values: list[float] = []
    blob_given_plane_values: list[float] = []
    plane_given_blob_values: list[float] = []

    for parent, group in analysis.groupby("parent_index", sort=True):
        outcome = group["chi"].to_numpy(dtype=np.float64)
        point = group["propensity_point"].to_numpy(dtype=np.float64)
        plane = group["propensity_plane"].to_numpy(dtype=np.float64)
        blob = group["propensity_blob"].to_numpy(dtype=np.float64)
        arrays = (outcome, point, plane, blob)
        if not all(np.all(np.isfinite(value)) for value in arrays):
            raise RuntimeError(f"parent {parent}: non-finite analysis value")

        point_rho = float(spearmanr(point, outcome).statistic)
        plane_rho = float(spearmanr(plane, outcome).statistic)
        blob_rho = float(spearmanr(blob, outcome).statistic)
        blob_given_plane = partial_spearman(blob, outcome, plane)
        plane_given_blob = partial_spearman(plane, outcome, blob)
        if not all(
            math.isfinite(value)
            for value in (
                point_rho,
                plane_rho,
                blob_rho,
                blob_given_plane,
                plane_given_blob,
            )
        ):
            raise RuntimeError(f"parent {parent}: non-finite coefficient")

        point_values.append(point_rho)
        plane_values.append(plane_rho)
        blob_values.append(blob_rho)
        blob_given_plane_values.append(blob_given_plane)
        plane_given_blob_values.append(plane_given_blob)
        coefficient_rows.append(
            {
                "parent_index": int(parent),
                "parent_id": str(group["parent_id"].iloc[0]),
                "point_rho": point_rho,
                "plane_rho": plane_rho,
                "blob_rho": blob_rho,
                "plane_minus_blob": float(plane_rho - blob_rho),
                "blob_given_plane_partial_rho": blob_given_plane,
                "plane_given_blob_partial_rho": plane_given_blob,
            }
        )

    point_array = np.asarray(point_values, dtype=np.float64)
    plane_array = np.asarray(plane_values, dtype=np.float64)
    blob_array = np.asarray(blob_values, dtype=np.float64)
    blob_given_plane_array = np.asarray(
        blob_given_plane_values, dtype=np.float64
    )
    plane_given_blob_array = np.asarray(
        plane_given_blob_values, dtype=np.float64
    )
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    bootstrap_indices = rng.integers(
        0,
        len(parents),
        size=(BOOTSTRAP_RESAMPLES, len(parents)),
    )

    point_summary = summarize(point_array, bootstrap_indices)
    plane_summary = summarize(plane_array, bootstrap_indices)
    blob_summary = summarize(blob_array, bootstrap_indices)
    plane_minus_blob = summarize(
        plane_array - blob_array, bootstrap_indices
    )
    plane_minus_blob["parents_with_positive_contrast"] = int(
        np.count_nonzero((plane_array - blob_array) > 0.0)
    )
    blob_given_plane = summarize(
        blob_given_plane_array, bootstrap_indices
    )
    plane_given_blob = summarize(
        plane_given_blob_array, bootstrap_indices
    )

    safe_reconciliation: dict[str, object] = {}
    for name, summary in (("point", point_summary), ("plane", plane_summary)):
        expected = SAFE_ROUNDED[name]
        decimals = int(expected["decimals"])
        safe_reconciliation[name] = {
            "safe_reported": expected,
            "recomputed_exact": {
                key: summary[key] for key in ("rho", "ci_low", "ci_high")
            },
            "matches_safe_rounding": rounded_match(summary, expected, decimals),
        }

    legacy_reconciliation: dict[str, object] = {}
    recomputed_summaries = {
        "blob": blob_summary,
        "plane_minus_blob": plane_minus_blob,
        "blob_given_plane": blob_given_plane,
    }
    for name, expected in LEGACY_RECOMPUTE_ROUNDED.items():
        summary = recomputed_summaries[name]
        legacy_reconciliation[name] = {
            "legacy_reported": expected,
            "recomputed_exact": {
                key: summary[key] for key in ("rho", "ci_low", "ci_high")
            },
            "matches_legacy_three_decimal_rounding": rounded_match(
                summary, expected, 3
            ),
        }

    count_values, count_frequencies = np.unique(
        np.asarray(matched_counts, dtype=np.int64), return_counts=True
    )
    count_distribution = {
        str(int(value)): int(frequency)
        for value, frequency in zip(count_values, count_frequencies)
    }
    plane_advantage = bool(float(plane_minus_blob["ci_low"]) > 0.0)
    checks = {
        "map_has_1080_nested_rows": len(map_frame) == 1080,
        "map_has_30_parents": len(parents) == 30,
        "map_has_36_rows_per_parent": bool(
            (map_frame.groupby("parent_index").size() == 36).all()
        ),
        "scores_have_8760_rows": len(scores_frame) == 8760,
        "scores_have_7680_grid_rows": int(
            (scores_frame["site_kind"].astype(str) == "score_grid").sum()
        )
        == 7680,
        "scores_have_1080_tile_rows": int(
            (scores_frame["site_kind"].astype(str) == "tile_center").sum()
        )
        == 1080,
        "scores_have_256_grid_sites_per_parent": bool(
            (
                scores_frame.loc[
                    scores_frame["site_kind"].astype(str) == "score_grid"
                ].groupby("parent_index").size()
                == 256
            ).all()
        ),
        "blob_site_count_matches_each_plane": len(matched_counts) == len(map_frame),
        "matched_counts_are_16_or_32": set(count_distribution) == {"16", "32"},
        "point_safe_value_unchanged": bool(
            safe_reconciliation["point"]["matches_safe_rounding"]
        ),
        "plane_safe_value_unchanged": bool(
            safe_reconciliation["plane"]["matches_safe_rounding"]
        ),
        "blob_legacy_value_reproduced": bool(
            legacy_reconciliation["blob"][
                "matches_legacy_three_decimal_rounding"
            ]
        ),
        "plane_minus_blob_legacy_value_reproduced": bool(
            legacy_reconciliation["plane_minus_blob"][
                "matches_legacy_three_decimal_rounding"
            ]
        ),
        "blob_given_plane_legacy_value_reproduced": bool(
            legacy_reconciliation["blob_given_plane"][
                "matches_legacy_three_decimal_rounding"
            ]
        ),
        "plane_advantage_survives_volume_matching": plane_advantage,
    }
    failed = sorted(name for name, passed in checks.items() if not passed)

    result: dict[str, object] = {
        "schema_version": 1,
        "panel": "matched_volume_blob_comparison",
        "status": "VERIFIED" if not failed else "FAILED",
        "independent_unit": "parent glass",
        "nested_rows_not_independent": True,
        "input_files": {
            "controllability_map": {
                "path": str(map_path),
                "sha256": sha256_file(map_path),
                "size_bytes": map_path.stat().st_size,
            },
            "controllability_incumbent_scores": {
                "path": str(scores_path),
                "sha256": sha256_file(scores_path),
                "size_bytes": scores_path.stat().st_size,
            },
        },
        "producer": {
            "path": str(Path(__file__).resolve()),
            "sha256": sha256_file(Path(__file__).resolve()),
        },
        "method": {
            "outcome": "chi",
            "read_statistic": "Spearman within each parent, then mean over parents",
            "plane": "mean score-grid propensity within a closed 1.5-diameter reference-normal slab through each tile centre",
            "blob": "same k score-grid sites nearest the tile centre in the physical sheared frame, with k equal to that row's slab site count",
            "blob_tie_break": "ascending score-grid site_index after distance_squared",
            "conditional_statistic": "partial Spearman after within-parent rank residualization",
            "bootstrap": {
                "unit": "parent glass",
                "seed": BOOTSTRAP_SEED,
                "n_resamples": BOOTSTRAP_RESAMPLES,
                "shared_resample_matrix_for_all_reads_and_contrasts": True,
                "interval": "percentile 95 percent",
            },
        },
        "unit_counts": {
            "n_parent_glasses": len(parents),
            "map_rows_nested": len(map_frame),
            "map_rows_per_parent": 36,
            "score_grid_rows_nested": 7680,
            "score_grid_rows_per_parent": 256,
            "tile_center_rows_nested": 1080,
            "matched_blob_site_count_distribution_over_map_rows": count_distribution,
            "matched_blob_site_count_mean": float(np.mean(matched_counts)),
        },
        "results": {
            "point_safe_read": point_summary,
            "plane_safe_read": plane_summary,
            "matched_volume_blob_read": blob_summary,
            "paired_plane_minus_blob": plane_minus_blob,
            "blob_given_plane": blob_given_plane,
            "plane_given_blob_corollary": plane_given_blob,
            "plane_advantage_survives_volume_matching": plane_advantage,
        },
        "safe_reconciliation": safe_reconciliation,
        "legacy_recompute_reconciliation": legacy_reconciliation,
        "parent_coefficients": coefficient_rows,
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
    parser.add_argument("--map", type=Path, default=DEFAULT_MAP)
    parser.add_argument("--scores", type=Path, default=DEFAULT_SCORES)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = recompute(args.map, args.scores)
    write_json(args.output, result)
    print(result["status"])
    return 0 if result["status"] == "VERIFIED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
