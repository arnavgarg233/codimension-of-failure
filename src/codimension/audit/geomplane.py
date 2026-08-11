"""Geometric-field control for the plane-integrated propensity result.

This module contains no campaign physics.  It computes two potential-free
particle fields on an undeformed periodic parent, evaluates them at the existing
controllability-map sites, and applies the plane geometry already implemented in
``codimension.selectors.planesel``.  The independent unit in every summary is the parent glass.
"""

from __future__ import annotations

import math
from typing import Mapping

import numpy as np
import pandas as pd
from scipy.spatial import Voronoi
from scipy.stats import rankdata, spearmanr

from codimension.instruments.descriptors import DescriptorConfig, compute_descriptors, descriptor_names
from codimension.perturb.controllability import local_mean_at_centres
from codimension.perturb.placement import affine_offset
from codimension.selectors.planesel import (
    DEFAULT_HALFWIDTH,
    FAMILIES,
    N_OFFSETS,
    OFFSET_GRID_PHASE,
    grid_plane_score,
)

FIELDS = ("voronoi_free_area", "coordination_number")
FIELD_HIGHER_IS_SOFTER = {
    "propensity": True,
    "voronoi_free_area": True,
    "coordination_number": False,
}
EXPECTED_SIGN = {
    "propensity": 1,
    "voronoi_free_area": 1,
    "coordination_number": -1,
}

COORDINATION_CUTOFF_RATIO = 1.4
SITE_AVERAGING_RADIUS = 2.5
BOOTSTRAP_RESAMPLES = 5_000
BOOTSTRAP_SEED = 20_260_728
REQUIRED_PARENTS = 30
REFERENCE_POINT_RHO = 0.033
REFERENCE_PLANE_RHO = 0.242

__all__ = [
    "BOOTSTRAP_RESAMPLES",
    "BOOTSTRAP_SEED",
    "COORDINATION_CUTOFF_RATIO",
    "EXPECTED_SIGN",
    "FIELDS",
    "FIELD_HIGHER_IS_SOFTER",
    "REFERENCE_PLANE_RHO",
    "REFERENCE_POINT_RHO",
    "REQUIRED_PARENTS",
    "SITE_AVERAGING_RADIUS",
    "analyze_read",
    "bootstrap_parent_mean",
    "coordination_number",
    "geometric_particle_fields",
    "local_fields_at_sites",
    "partial_spearman",
    "periodic_voronoi_cell_areas",
    "plane_read_for_map",
    "propensity_validation",
    "voronoi_free_area",
    "within_parent_correlations",
]


def _positions(pos, L: float) -> tuple[np.ndarray, float]:
    p = np.asarray(pos, dtype=np.float64)
    length = float(L)
    if p.ndim != 2 or p.shape[1:] != (2,) or len(p) < 4:
        raise ValueError("pos must have shape (N, 2) with N >= 4")
    if not np.all(np.isfinite(p)):
        raise ValueError("pos must contain only finite values")
    if not math.isfinite(length) or length <= 0.0:
        raise ValueError("L must be positive and finite")
    return np.mod(p, length), length


def periodic_voronoi_cell_areas(pos, L: float) -> np.ndarray:
    """Ordinary Voronoi-cell areas on a square periodic box.

    A 3-by-3 image tiling makes every central-image region bounded.  Only the
    central regions are measured, and their areas must partition the box.
    """

    p, length = _positions(pos, L)
    shifts = np.asarray(
        [(i * length, j * length) for i in (-1, 0, 1) for j in (-1, 0, 1)],
        dtype=np.float64,
    )
    tiled = np.concatenate([p + shift for shift in shifts], axis=0)
    central_block = int(np.flatnonzero(np.all(shifts == 0.0, axis=1))[0])
    central_start = central_block * len(p)
    vor = Voronoi(tiled)

    area = np.full(len(p), np.nan, dtype=np.float64)
    for particle in range(len(p)):
        region_id = vor.point_region[central_start + particle]
        region = vor.regions[region_id]
        if not region or -1 in region:
            raise RuntimeError("periodic Voronoi construction produced an unbounded cell")
        polygon = vor.vertices[np.asarray(region, dtype=np.int64)]
        x = polygon[:, 0]
        y = polygon[:, 1]
        area[particle] = 0.5 * abs(
            float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
        )

    if not np.all(np.isfinite(area)) or np.any(area <= 0.0):
        raise RuntimeError("periodic Voronoi construction produced an invalid area")
    if not np.isclose(area.sum(), length * length, rtol=2e-10, atol=2e-10):
        raise RuntimeError(
            "periodic Voronoi areas do not partition the box: "
            f"sum={area.sum():.16g}, expected={length * length:.16g}"
        )
    return area


def voronoi_free_area(pos, diam, L: float) -> np.ndarray:
    """Periodic Voronoi-cell area minus particle disk area.

    Larger values mean looser local packing and are oriented as softer.
    """

    p, length = _positions(pos, L)
    d = np.asarray(diam, dtype=np.float64).reshape(-1)
    if d.shape != (len(p),) or not np.all(np.isfinite(d)) or np.any(d <= 0.0):
        raise ValueError("diam must be finite, positive, and match pos")
    return periodic_voronoi_cell_areas(p, length) - np.pi * (0.5 * d) ** 2


def coordination_number(pos, diam, L: float) -> np.ndarray:
    """Project-standard coordination count, ``r_ij / sigma_ij < 1.4``.

    This delegates to the existing descriptor inventory, whose neighbor count
    uses the model's fixed non-additive diameter mixing rule.  Higher values
    mean denser/stiffer local environments.
    """

    config = DescriptorConfig(radial_edges=(0.0, 1.0), m_values=())
    values = compute_descriptors(pos, diam, float(L), config)
    column = descriptor_names(config).index("neighbor_count")
    return np.ascontiguousarray(values[:, column], dtype=np.float64)


def geometric_particle_fields(pos, diam, L: float) -> dict[str, np.ndarray]:
    """Return both frozen potential-free particle fields."""

    return {
        "voronoi_free_area": voronoi_free_area(pos, diam, L),
        "coordination_number": coordination_number(pos, diam, L),
    }


def local_fields_at_sites(
    particle_fields: Mapping[str, np.ndarray],
    pos,
    L: float,
    sites,
    *,
    radius: float = SITE_AVERAGING_RADIUS,
) -> dict[str, np.ndarray]:
    """Average every particle field over the existing edit footprint at sites."""

    if not np.isclose(float(radius), SITE_AVERAGING_RADIUS, rtol=0.0, atol=0.0):
        raise ValueError(
            f"radius is frozen at SITE_AVERAGING_RADIUS={SITE_AVERAGING_RADIUS}"
        )
    expected = set(FIELDS)
    if set(particle_fields) != expected:
        raise ValueError(f"particle_fields must contain exactly {sorted(expected)}")
    return {
        field: local_mean_at_centres(
            particle_fields[field], pos, float(L), sites, float(radius)
        )
        for field in FIELDS
    }


def plane_read_for_map(
    map_df: pd.DataFrame,
    score_grid: pd.DataFrame,
    values,
    *,
    halfwidth: float = DEFAULT_HALFWIDTH,
) -> np.ndarray:
    """Plane-integrated score for each intervention row of one parent.

    The plane passes through the intervention tile in the incumbent/reference
    family.  ``grid_plane_score`` supplies the exact periodic slab estimator
    used by ``codimension.selectors.planesel`` and the published propensity validation.
    """

    if not np.isclose(float(halfwidth), DEFAULT_HALFWIDTH, rtol=0.0, atol=0.0):
        raise ValueError(f"halfwidth is frozen at {DEFAULT_HALFWIDTH}")
    if tuple(FAMILIES) != ("reference", "conjugate"):
        raise RuntimeError("codimension.selectors.planesel family inventory has changed")
    if int(N_OFFSETS) != 32 or float(OFFSET_GRID_PHASE) != 0.5:
        raise RuntimeError("codimension.selectors.planesel offset grid has changed")
    if map_df["parent_index"].nunique() != 1:
        raise ValueError("map_df must contain exactly one parent")
    if score_grid["parent_index"].nunique() != 1:
        raise ValueError("score_grid must contain exactly one parent")
    if int(map_df["parent_index"].iloc[0]) != int(score_grid["parent_index"].iloc[0]):
        raise ValueError("map_df and score_grid refer to different parents")

    grid = score_grid[["site_x", "site_y"]].to_numpy(dtype=np.float64)
    field = np.asarray(values, dtype=np.float64).reshape(-1)
    if field.shape != (len(grid),) or not np.all(np.isfinite(field)):
        raise ValueError("values must be finite and match score_grid")

    first = map_df.iloc[0]
    length = float(first["L"])
    normal = np.array(
        [first["band_normal_ref_x"], first["band_normal_ref_y"]], dtype=np.float64
    )
    period = float(first["band_period_ref"])
    gamma = float(first["gamma_field"])
    out = np.full(len(map_df), np.nan, dtype=np.float64)
    for k, row in enumerate(map_df.itertuples(index=False)):
        centre = np.array([row.tile_center_x, row.tile_center_y], dtype=np.float64)
        offset = affine_offset(centre, normal, period, gamma)
        out[k] = grid_plane_score(
            grid,
            length,
            field,
            normal,
            offset,
            DEFAULT_HALFWIDTH,
            period=period,
            gamma=gamma,
        )
    if not np.all(np.isfinite(out)):
        raise RuntimeError("one or more map planes had no finite score")
    return out


def partial_spearman(x, y, covariate) -> float:
    """Partial Spearman correlation after within-sample rank residualisation."""

    arrays = [np.asarray(value, dtype=np.float64).reshape(-1) for value in (x, y, covariate)]
    if len({len(value) for value in arrays}) != 1 or len(arrays[0]) < 3:
        raise ValueError("x, y, and covariate must have one shared length >= 3")
    if not all(np.all(np.isfinite(value)) for value in arrays):
        raise ValueError("x, y, and covariate must be finite")
    ranked = [rankdata(value, method="average") for value in arrays]
    design = np.column_stack([np.ones(len(ranked[2])), ranked[2]])
    residuals = [
        value - design @ np.linalg.lstsq(design, value, rcond=None)[0]
        for value in ranked[:2]
    ]
    if np.std(residuals[0]) == 0.0 or np.std(residuals[1]) == 0.0:
        return float("nan")
    return float(np.corrcoef(residuals[0], residuals[1])[0, 1])


def within_parent_correlations(
    frame: pd.DataFrame,
    score_col: str,
    *,
    outcome_col: str = "chi",
    covariate_col: str | None = None,
) -> pd.Series:
    """One raw or partial Spearman coefficient per independent parent."""

    columns = [score_col, outcome_col]
    if covariate_col is not None:
        columns.append(covariate_col)
    missing = [column for column in columns if column not in frame]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    if "parent_index" not in frame:
        raise ValueError("frame has no parent_index")

    result: dict[int, float] = {}
    for parent, group in frame.groupby("parent_index", sort=True):
        values = [group[column].to_numpy(dtype=np.float64) for column in columns]
        if not all(np.all(np.isfinite(value)) for value in values):
            raise ValueError(f"parent {parent} has non-finite analysis values")
        if covariate_col is None:
            rho = float(spearmanr(values[0], values[1]).statistic)
        else:
            rho = partial_spearman(values[0], values[1], values[2])
        if not math.isfinite(rho):
            raise RuntimeError(f"parent {parent} produced a non-finite correlation")
        result[int(parent)] = rho
    return pd.Series(result, dtype=np.float64, name=score_col)


def bootstrap_parent_mean(
    parent_values,
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float | int]:
    """Mean and percentile interval from resampling parent coefficients."""

    values = np.asarray(parent_values, dtype=np.float64).reshape(-1)
    if len(values) < 2 or not np.all(np.isfinite(values)):
        raise ValueError("parent_values must contain at least two finite values")
    if int(n_resamples) != BOOTSTRAP_RESAMPLES:
        raise ValueError(f"n_resamples is frozen at {BOOTSTRAP_RESAMPLES}")
    rng = np.random.default_rng(int(seed))
    indices = rng.integers(0, len(values), size=(int(n_resamples), len(values)))
    draws = values[indices].mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return {
        "n_parents": int(len(values)),
        "rho": float(values.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "n_resamples": int(n_resamples),
    }


def analyze_read(frame: pd.DataFrame, score_col: str) -> dict[str, dict[str, float | int]]:
    """Raw and incumbent-distance-partial parent-bootstrap summaries."""

    raw = within_parent_correlations(frame, score_col)
    partial = within_parent_correlations(
        frame,
        score_col,
        covariate_col="dist_to_incumbent_band",
    )
    return {
        "raw": bootstrap_parent_mean(raw.to_numpy()),
        "partial": bootstrap_parent_mean(partial.to_numpy()),
    }


def propensity_validation(
    map_df: pd.DataFrame, scores_df: pd.DataFrame
) -> dict[str, object]:
    """Reproduce the known point and plane propensity results, or fail closed."""

    parents = np.sort(map_df["parent_index"].unique())
    if len(parents) != REQUIRED_PARENTS:
        raise RuntimeError(
            f"validation requires {REQUIRED_PARENTS} parents, found {len(parents)}"
        )
    frame_parts: list[pd.DataFrame] = []
    for parent in parents:
        mapped = map_df[map_df["parent_index"] == parent].copy()
        grid = scores_df[
            (scores_df["parent_index"] == parent)
            & (scores_df["site_kind"] == "score_grid")
        ]
        mapped["propensity_point"] = mapped["local_propensity_mean"].to_numpy(
            dtype=np.float64
        )
        mapped["propensity_plane"] = plane_read_for_map(
            mapped, grid, grid["local_propensity_mean"].to_numpy(dtype=np.float64)
        )
        frame_parts.append(mapped)
    frame = pd.concat(frame_parts, ignore_index=True)
    point = analyze_read(frame, "propensity_point")
    plane = analyze_read(frame, "propensity_plane")
    p_raw = point["raw"]
    l_raw = plane["raw"]
    passed = bool(
        abs(float(p_raw["rho"]) - REFERENCE_POINT_RHO) <= 0.01
        and float(p_raw["ci_low"]) <= 0.0 <= float(p_raw["ci_high"])
        and abs(float(l_raw["rho"]) - REFERENCE_PLANE_RHO) <= 0.02
        and float(l_raw["ci_low"]) > 0.0
    )
    return {"passed": passed, "point": point, "plane": plane, "frame": frame}
