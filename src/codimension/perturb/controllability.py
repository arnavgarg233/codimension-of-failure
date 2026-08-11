"""The control-authority field chi(r), and its anti-correlation with softness.

This module maps the CAUSAL control-authority field of an undeformed glass:
for every tile of the box it plants one magnitude-matched edit, shears, and
measures how strongly the edit captures the global shear band toward that tile.
That per-tile capture score is ``chi``. The scientific claim it exists to test
is that ``chi`` is ANTI-correlated with local softness: the soft spots that
*predict* where a glass breaks are not the stiff-matrix sites that let you *choose* where it
breaks. The physical reason (Eshelby / Griffith under strain control) is that
the energy-release driving a planted nucleus scales with local STIFFNESS, so a
nucleus in stiff ground is driven hard while one in soft ground is elastically
screened.

WHAT IT REUSES (nothing here re-implements physics)
---------------------------------------------------
* :func:`codimension.engine.prepare.prepare_parent` -- parent glasses.
* :func:`codimension.instruments.thermal.thermal_labels` -- the harmonic caging / softness field
  ``propensity_trace`` on the undeformed inherent structure (its real API:
  ``(pos, diam, L, config) -> (labels, meta)``, deterministic, leakage-safe).
* :func:`codimension.perturb.placement.softness_proxy` -- the descriptor softness field.
* :func:`codimension.perturb.placement.apply_matched_shell_edit` +
  :func:`codimension.perturb.placement.edit_target_norm` -- the magnitude-matched shell edit;
  the injected displacement norm is renormalised to an exact target, so the
  edit magnitude is equal across every tile to float64 round-off.
* :func:`codimension.perturb.placement._shear_and_phenotype` -- the exact pilot pipeline
  (FIRE-relax -> ``aqs_shear(..., ref_gamma=flow_window[0])`` -> phenotype ->
  band). With ``flow_window=(0.15, 0.20)`` this shears with ``ref_gamma=0.15``
  as the protocol requires.
* :func:`codimension.perturb.placement.band_phase`, :func:`codimension.perturb.placement.affine_offset`,
  :func:`codimension.perturb.placement.placement_error` -- the band-phase / placement-error
  machinery that defines band capture.

chi, defined
------------
For tile ``t`` in a parent with reference band period ``P``, the edited run's
band is measured in the reference band family and its offset compared with the
tile centre's own advected offset::

    err_t   = placement_error(intended_offset_t, measured_offset_t, P)
    chi_t   = 1 - |err_t| / (P / 4)

``P/4`` is the analytic mean absolute error of a uniformly-random band position
(:func:`codimension.perturb.placement.chance_placement_error`), so ``chi = 0`` at chance,
``chi = 1`` at perfect capture, and ``chi < 0`` when the band lands on the far
side of the box from the tile. Normalising per parent by that parent's own
chance level is what makes ``chi`` comparable across glasses with different band
periods.

WHAT THE CLOSED-FORM COLLAPSE LAW NEEDS (``codimension.stats.collapse``)
----------------------------------------------------------
The law under test is ``chi = F_G[g0(r) + b * kappa(r) * gamma_c * A]``, a
ONE-parameter law: only the Eshelby number ``b`` is fitted. The first version of
this map could not test it, because it stored
``chi``, ``dose``, ``local_modulus_proxy`` and ``gamma_field`` but none of the
three unedited measurements the law consumes. All three are now recorded, and
every one of them is a function of the UNEDITED run alone -- see
:func:`unedited_site_columns`, which takes the stage-1 (unedited) payload as its
only data argument, so the edited run is structurally out of reach.

``g0`` -- the baseline energy-release advantage
    ``g0(r) = 0.5 * kappa(r) * gamma_c^2`` where ``kappa(r)`` is
    ``local_modulus_proxy`` (the reciprocal of the shell-mean harmonic caging
    amplitude ``propensity_trace`` over exactly the region the edit acts on,
    radius ``r_pert``) and ``gamma_c`` is the MEASURED critical strain of this
    parent's unedited reference shear.

    This is not a free choice of functional form: it is the ``A -> 0`` limit of
    the very expression whose first-order term the law already contains. Under
    Eshelby/Griffith at strain control the energy released by nucleating a band
    of transformation strain ``gamma`` at ``r`` is ``0.5 * kappa(r) * gamma^2``
    per unit area; adding an edit of amplitude ``A`` takes ``gamma_c ->
    gamma_c + b A`` and expanding gives
    ``0.5 kappa gamma_c^2 + b kappa gamma_c A + O(A^2)``, i.e. exactly
    ``g0 + b kappa gamma_c A``. So ``g0`` is forced by the law and carries no
    extra fitted freedom.

    UNITS. ``kappa`` is an inverse mean-square caging displacement, i.e. a
    stiffness proxy in units of ``1 / (length^2)`` in the model's reduced units
    (``propensity_trace`` is ``tr Pi_i``, a mean-square displacement per unit
    temperature). ``gamma_c`` is dimensionless. ``g0`` is therefore a
    PROXY energy-release density in units of ``1 / length^2``, and the single
    fitted ``b`` carries the conversion from proxy units to the real energy
    release. ``g0`` and the ``F_G`` score sample are in the same units by
    construction because they are the same function evaluated at different
    sites, which is the only thing the law's comparison requires.

``gamma_c`` -- the measured critical strain
    The strain of the LARGEST STRESS DROP of this parent's unedited reference
    shear, i.e. the band-formation event, taken straight off
    ``aqs_shear``/``_shear_and_phenotype``. It is constant within a parent and
    it costs no extra shear. It is deliberately NOT ``gamma_field``, which is
    the strain at which the phenotype/mobility field was evaluated (the top of
    the flow window). Both are kept, under distinct names, and
    ``gamma_c_source`` records the definition on every row.

the ``F_G`` sample -- the incumbent-score table
    Band selection is winner-take-all: the band goes to the site whose score is
    the MAXIMUM over the competing sites, so ``F_G`` is the CDF of that maximum
    in UNEDITED glasses. It therefore cannot be measured from the edited map at
    all. A second tidy artifact, ``results/controllability_incumbent_scores.parquet``
    (``produced_by = controllability_incumbent_scores``), records one row per
    (parent, unedited site) with that site's ``g0``, its ``local_modulus_proxy``,
    its measured unedited flow activity, and the parent's ``gamma_c``.
    :func:`codimension.stats.collapse.measure_FG` consumes it directly with
    ``score_col="g0"``, and the parent block maxima ``groupby('parent_id').g0.max()``
    are the extreme-value sample. Nothing is assumed to be Gumbel.

    A SEPARATE TABLE, not extra map columns, because the two artifacts have
    different meanings even though they happen to share a grain: the map is one
    row per EDITED shear, the score table is one row per UNEDITED site and
    contains no edited quantity whatsoever. Keeping them apart is what makes
    "did any edited quantity leak into F_G?" answerable by looking at a schema
    instead of at a provenance argument. It also lets the score sites be denser
    than the tiles (``n_score_sites``, default 256 against 36 tiles), which
    matters because the maximum over 36 sites is a poor estimate of the maximum
    over a glass.

    COST: **zero extra shears.** The site scores are functions of the harmonic
    propensity field and of the unedited reference shear, both of which are
    already computed once per parent for the band family. ``n_score_sites`` only
    buys arithmetic (``O(n_score_sites * N)``), never a shear, so raising it does
    not multiply the ~1080-shear production run.

chi IS NOT A PROBABILITY; two declared repairs, neither of them clipping
-----------------------------------------------------------------------
The real defect was that a CDF-valued law was being compared against ``chi``,
which is negative wherever the band lands on the far
side of the box (3 of 8 finite values on the first artifact, range -0.6715 to
0.8779). Clipping would silently delete exactly the observations that could
falsify the law, so it is not done. Instead both of the honest repairs are
recorded, and the raw ``chi`` and ``chi_causal`` columns are left untouched.

1. ``chi_unit`` -- a DECLARED, monotone, invertible link (the recommended
   continuous target). Because ``placement_error`` wraps into
   ``[-P/2, P/2]``, ``|err| <= P/2`` always and hence ``chi`` lies in
   ``[-1, 1]`` by construction, with no clipping required anywhere:

       chi_unit = (chi + 1) / 2 = 1 - |err| / (P / 2)          (link)
       chi      = 2 * chi_unit - 1                             (inverse)

   It is not merely a rescaling to fit the CDF's support: under a uniformly
   random band position ``|err| ~ U(0, P/2)``, so ``chi_unit ~ U(0, 1)``, and
   ``chi_unit`` is exactly *the probability that a chance band would have landed
   further from the tile than this one did*. That is a probability with a
   meaning, on the same footing as the CDF the law predicts, and it is 0.5 at
   chance rather than 0.

2. ``captured`` -- the probability the law is really about. ``captured`` is the
   0/1 realisation of the event "the edited band lands in the tile",
   ``|err| <= capture_tol`` with ``capture_tol`` the half-extent of the tile
   square projected onto the reference band normal. Passing
   ``chi_col="captured"`` to :mod:`codimension.stats.collapse` makes its mean squared
   residual the BRIER SCORE of the predicted probability -- a proper scoring
   rule for exactly this comparison -- and the target is a probability by
   construction. The probability itself is estimated across parents/repeats by
   :func:`capture_probability_over_parents`, whose resampling unit is the
   parent. ``capture_chance`` records the per-tile chance level so a capture
   rate is never read without its null.

Spawn-safety
------------
Both workers are module-level and picklable; both pools are created inside
:func:`map_controllability` with an explicit ``spawn`` context and
``max_workers = workers`` so at most ``workers`` processes run at once and macOS
never re-enters pool code at import (no ``setsid`` is used or needed).
"""

from __future__ import annotations

import math
import multiprocessing
import pathlib
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from codimension.engine.kernels import minimum_image
from codimension.engine.prepare import prepare_parent
from codimension.harness.config import SPEC_DIR, load_config
from codimension.harness.registry import write_table
from codimension.instruments.thermal import PropensityConfig, thermal_labels
from codimension.perturb.edits import R_PERT_DEFAULT
from codimension.perturb.placement import (
    FLOW_WINDOW,
    _shear_and_phenotype,
    affine_offset,
    apply_matched_shell_edit,
    band_phase,
    edit_target_norm,
    placement_error,
    softness_proxy,
)

__all__ = [
    "BASIN_TOL",
    "CAPTURE_DEFINITION",
    "CHI_UNIT_LINK",
    "DEFAULT_N_SCORE_SITES",
    "DEFAULT_SOFTNESS_FIELD",
    "G0_DEFINITION",
    "GAMMA_C_DEFINITION",
    "INCUMBENT_PRODUCED_BY",
    "PARTIAL_COVARIATES",
    "PRODUCED_BY",
    "UNEDITED_COLUMNS",
    "assign_tiles",
    "baseline_energy_release",
    "bootstrap_spearman_over_parents",
    "capture_indicator",
    "capture_probability_over_parents",
    "capture_tolerance",
    "chi_from_error",
    "chi_to_unit",
    "chi_unit_from_error",
    "decile_effect",
    "incumbent_score_table",
    "local_mean_at_centres",
    "map_controllability",
    "modulus_proxy",
    "partial_spearman",
    "summarize_controllability",
    "tile_grid",
    "tile_means",
    "unedited_site_columns",
    "unit_to_chi",
    "verify_tile_magnitude_matched",
    "write_controllability_report",
]

PRODUCED_BY = "controllability_map"

#: ``produced_by`` of the second artifact: the tidy per-site incumbent-score
#: table measured on UNEDITED glasses, from which ``F_G`` is estimated. It
#: contains no quantity derived from any edited run.
INCUMBENT_PRODUCED_BY = "controllability_incumbent_scores"

#: The harmonic caging softness field. Its MINIMUM is the stiffest site; the
#: whole claim is that control authority lives there, not at the maximum.
DEFAULT_SOFTNESS_FIELD = "propensity_trace"

#: An edit that changes the inherent-structure energy per particle by less than
#: this was elastically reversible and cannot have moved the band.
BASIN_TOL = 1.0e-10

#: The covariates the partial correlation regresses out to pre-empt the two
#: standard referee objections: "you just found the middle of the box"
#: (distance to the box centre) and "louder edits capture more" (the realised
#: per-particle RMS displacement, which is the only magnitude that varies once
#: the total injected norm is matched across tiles).
PARTIAL_COVARIATES = ("dist_to_box_centre", "rms_displacement")

#: Number of UNEDITED site scores measured per parent for the ``F_G`` sample.
#: This costs ZERO extra shears -- the score is a function of the harmonic
#: propensity field and of the unedited reference shear, both already computed
#: once per parent -- so it does not multiply the production run. 256 rather than
#: the ~36 tiles because ``F_G`` is the CDF of a MAXIMUM over competing sites and
#: a maximum over 36 coarse tiles badly underestimates the maximum over a glass.
DEFAULT_N_SCORE_SITES = 256

#: The measured critical strain. NOT ``gamma_field``.
GAMMA_C_DEFINITION = "unedited_reference_max_stress_drop"

#: The site score. See the module docstring for the Eshelby/Griffith derivation
#: that forces this form and for the units.
G0_DEFINITION = "0.5 * local_modulus_proxy * gamma_c**2 (unedited run only)"

#: The declared monotone invertible link that carries ``chi`` onto the CDF's
#: support without clipping anything.
CHI_UNIT_LINK = "chi_unit = (chi + 1) / 2 = 1 - abs_placement_error / (band_period_ref / 2)"

#: The probability-valued target: the 0/1 event whose probability the law
#: predicts.
CAPTURE_DEFINITION = (
    "captured = abs_placement_error <= capture_tol, "
    "capture_tol = 0.5 * tile_width * (|n_x| + |n_y|)"
)

#: Every column of the map that is a function of the UNEDITED run alone. They
#: are all produced by :func:`unedited_site_columns`, whose only data argument is
#: the stage-1 (unedited) payload, so the edited run cannot reach them. The
#: leakage test asserts both facts.
UNEDITED_COLUMNS = (
    "g0",
    "gamma_c",
    "gamma_c_source",
    "incumbent_activity",
    "incumbent_g0",
    "incumbent_kappa",
    "incumbent_site_x",
    "incumbent_site_y",
    "local_activity_mean",
    "local_modulus_proxy",
    "n_score_sites",
    "score_max_g0",
)


# --------------------------------------------------------------------------- #
# Tiling
# --------------------------------------------------------------------------- #


def tile_grid(L: float, n_tiles: int) -> tuple[int, float, np.ndarray]:
    """Partition the square torus into a ``g x g`` grid, ``g = round(sqrt n)``.

    Returns ``(g, tile_width, centres)`` where ``centres`` has shape
    ``(g * g, 2)`` ordered row-major so that tile index ``i * g + j`` is column
    ``i`` (x) and row ``j`` (y). The realised tile count is ``g * g`` and may
    differ from the request when ``n_tiles`` is not a perfect square.
    """
    length = float(L)
    if not math.isfinite(length) or length <= 0.0:
        raise ValueError("L must be positive and finite")
    g = int(round(math.sqrt(int(n_tiles))))
    if g < 1:
        raise ValueError("n_tiles must be >= 1")
    width = length / g
    axis = (np.arange(g) + 0.5) * width
    cx, cy = np.meshgrid(axis, axis, indexing="ij")
    centres = np.column_stack([cx.ravel(), cy.ravel()]).astype(np.float64)
    return g, width, centres


def assign_tiles(pos, L: float, g: int) -> np.ndarray:
    """Index in ``[0, g*g)`` of the tile each particle falls in.

    Half-open cells ``[k w, (k+1) w)`` partition ``[0, L)^2`` exactly, so every
    wrapped particle lands in exactly one tile and the tiles neither overlap nor
    leave a gap. The index convention matches :func:`tile_grid`.
    """
    p = np.asarray(pos, dtype=np.float64)
    length = float(L)
    width = length / int(g)
    xi = np.clip((np.mod(p[:, 0], length) // width).astype(np.int64), 0, int(g) - 1)
    yi = np.clip((np.mod(p[:, 1], length) // width).astype(np.int64), 0, int(g) - 1)
    return xi * int(g) + yi


def tile_means(field, tile_index, n_tiles_total: int) -> np.ndarray:
    """Mean of ``field`` over the particles assigned to each tile (NaN if empty)."""
    f = np.asarray(field, dtype=np.float64).reshape(-1)
    idx = np.asarray(tile_index, dtype=np.int64).reshape(-1)
    counts = np.bincount(idx, minlength=int(n_tiles_total)).astype(np.float64)
    sums = np.bincount(idx, weights=f, minlength=int(n_tiles_total))
    out = np.full(int(n_tiles_total), np.nan, dtype=np.float64)
    nz = counts > 0
    out[nz] = sums[nz] / counts[nz]
    return out


def local_mean_at_centres(field, pos, L: float, centres, radius: float) -> np.ndarray:
    """Mean of ``field`` over particles within ``radius`` of each centre.

    This is the softness of exactly the region the matched shell edit acts on:
    the edit displaces all particles within ``r_pert`` of the tile centre, so
    the ``radius = r_pert`` mean here is the "local softness the edit sees".
    Uses the same Lees-Edwards minimum image as the engine at zero strain.
    """
    f = np.asarray(field, dtype=np.float64).reshape(-1)
    p = np.asarray(pos, dtype=np.float64)
    c = np.asarray(centres, dtype=np.float64).reshape(-1, 2)
    r2 = float(radius) ** 2
    out = np.full(len(c), np.nan, dtype=np.float64)
    for k in range(len(c)):
        dx, dy = minimum_image(p[:, 0] - c[k, 0], p[:, 1] - c[k, 1], float(L), 0.0)
        mask = (dx * dx + dy * dy) < r2
        if np.any(mask):
            out[k] = float(f[mask].mean())
    return out


# --------------------------------------------------------------------------- #
# chi and analysis primitives
# --------------------------------------------------------------------------- #


def chi_from_error(abs_error: float, period: float) -> float:
    """``chi = 1 - |err| / (period / 4)``; NaN if the band was undefined."""
    e = float(abs_error)
    p = float(period)
    if not math.isfinite(e) or not math.isfinite(p) or p <= 0.0:
        return float("nan")
    chance = p / 4.0
    if chance <= 0.0:
        return float("nan")
    return float(1.0 - e / chance)


def chi_unit_from_error(abs_error: float, period: float) -> float:
    """``chi_unit = 1 - |err| / (period / 2)``; the probability-valued target.

    This is the DECLARED link of the module docstring, evaluated exactly rather
    than through ``chi`` so that no rounding can push it outside ``[0, 1]``:
    :func:`codimension.perturb.placement.placement_error` wraps into ``[-period/2, period/2)``,
    so ``|err| <= period/2`` holds by construction and the result lies in
    ``[0, 1]`` with NO clipping. It equals ``(chi + 1) / 2`` identically.

    Its meaning is a probability, not just a rescaling: under a uniformly random
    band position ``|err| ~ U(0, period/2)``, so ``chi_unit`` is the probability
    that a chance band would have landed FURTHER from the tile than this one
    did. Chance is 0.5, perfect capture is 1, the far side of the box is 0.
    """
    e = float(abs_error)
    p = float(period)
    if not math.isfinite(e) or not math.isfinite(p) or p <= 0.0:
        return float("nan")
    return float(1.0 - e / (0.5 * p))


def chi_to_unit(chi):
    """Forward link ``chi -> (chi + 1) / 2``. Monotone and invertible."""
    return 0.5 * (np.asarray(chi, dtype=np.float64) + 1.0)


def unit_to_chi(chi_unit):
    """Inverse link ``chi_unit -> 2 * chi_unit - 1``. Nothing is lost."""
    return 2.0 * np.asarray(chi_unit, dtype=np.float64) - 1.0


def capture_tolerance(tile_width: float, nhat) -> float:
    """Half-extent of the tile square projected onto the band normal.

    A band is a line, so "the band lands in the tile" is a statement about the
    ONE coordinate the band has: its offset along ``nhat``. The exact half-extent
    of an axis-aligned square of side ``w`` projected onto a unit vector ``n`` is
    ``0.5 * w * (|n_x| + |n_y|)``, which is what this returns. Declaring the
    tolerance geometrically rather than tuning it is what keeps ``captured`` an
    event and not a knob.
    """
    w = float(tile_width)
    n = np.asarray(nhat, dtype=np.float64).reshape(-1)
    if n.shape != (2,) or not math.isfinite(w) or w <= 0.0:
        return float("nan")
    if not np.all(np.isfinite(n)):
        return float("nan")
    return float(0.5 * w * (abs(n[0]) + abs(n[1])))


def capture_indicator(abs_error: float, tol: float) -> float:
    """``1.0`` if the band landed in the tile, ``0.0`` if not, NaN if undefined.

    A Bernoulli realisation of exactly the event whose probability the collapse
    law predicts. Passing this column to :mod:`codimension.stats.collapse` as ``chi_col``
    makes its mean squared residual the Brier score of the predicted
    probability, which is a proper scoring rule and needs no link at all.
    """
    e = float(abs_error)
    t = float(tol)
    if not math.isfinite(e) or not math.isfinite(t) or t < 0.0:
        return float("nan")
    return 1.0 if e <= t else 0.0


def modulus_proxy(propensity) -> np.ndarray:
    """``kappa = 1 / propensity_trace``: the local STIFFNESS proxy.

    ``propensity_trace`` is a mean-square caging displacement, so its reciprocal
    is the harmonic stiffness of the cage. Non-positive or non-finite propensity
    gives NaN rather than a silently huge stiffness.
    """
    p = np.asarray(propensity, dtype=np.float64)
    out = np.full(p.shape, np.nan, dtype=np.float64)
    ok = np.isfinite(p) & (p > 0.0)
    out[ok] = 1.0 / p[ok]
    return out


def baseline_energy_release(kappa, gamma_c: float) -> np.ndarray:
    """``g0 = 0.5 * kappa * gamma_c**2``: the site's UNEDITED energy-release
    advantage.

    The ``A -> 0`` limit of the Eshelby/Griffith expression whose ``O(A)`` term
    is the law's own ``b * kappa * gamma_c * A`` (module docstring), so the form
    is forced rather than chosen and introduces no second fitted parameter.
    Units: proxy energy-release density, ``1 / length^2`` in the model's reduced
    units, the same units as every entry of the ``F_G`` score sample because it
    is the same function evaluated at a different site.

    ``gamma_c`` MUST be the measured critical strain of the unedited reference
    shear. Passing ``gamma_field`` here would conflate the strain at which the
    mobility field was evaluated with the strain at which the glass failed,
    which ``codimension.stats.collapse`` explicitly refused to do.
    """
    k = np.asarray(kappa, dtype=np.float64)
    g = float(gamma_c)
    if not math.isfinite(g):
        return np.full(k.shape, np.nan, dtype=np.float64)
    return 0.5 * k * g * g


def _finite_rows(*columns) -> np.ndarray:
    arrays = [np.asarray(c, dtype=np.float64).reshape(-1) for c in columns]
    n = len(arrays[0])
    mask = np.ones(n, dtype=bool)
    for a in arrays:
        if len(a) != n:
            raise ValueError("all columns must have the same length")
        mask &= np.isfinite(a)
    return mask


def partial_spearman(x, y, *covariates) -> float:
    """Spearman partial correlation of ``x`` and ``y`` controlling for
    ``covariates``.

    Rank-transforms every variable, regresses the ranked ``x`` and ranked ``y``
    on an intercept plus the ranked covariates by ordinary least squares, and
    returns the Pearson correlation of the two residual vectors. This is the
    standard linear partial correlation applied to ranks, and it is identical
    to the precision-matrix formula ``-Rinv[x,y] / sqrt(Rinv[x,x] Rinv[y,y])``
    computed from the Spearman correlation matrix -- the test validates it
    against exactly that closed form.

    Non-finite rows (in any column) are dropped jointly before ranking.
    """
    mask = _finite_rows(x, y, *covariates)
    xr = rankdata(np.asarray(x, dtype=np.float64).reshape(-1)[mask])
    yr = rankdata(np.asarray(y, dtype=np.float64).reshape(-1)[mask])
    if xr.size < 3 or np.ptp(xr) == 0.0 or np.ptp(yr) == 0.0:
        return float("nan")
    if not covariates:
        return float(np.corrcoef(xr, yr)[0, 1])
    cols = [rankdata(np.asarray(c, dtype=np.float64).reshape(-1)[mask]) for c in covariates]
    design = np.column_stack([np.ones(xr.size), *cols])
    # Residualise both ranked variables against the ranked covariates.
    beta_x, *_ = np.linalg.lstsq(design, xr, rcond=None)
    beta_y, *_ = np.linalg.lstsq(design, yr, rcond=None)
    rx = xr - design @ beta_x
    ry = yr - design @ beta_y
    if np.ptp(rx) == 0.0 or np.ptp(ry) == 0.0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def _pooled_spearman(df: pd.DataFrame, x: str, y: str) -> float:
    a = df[x].to_numpy(dtype=float)
    b = df[y].to_numpy(dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3 or np.ptp(a[mask]) == 0.0 or np.ptp(b[mask]) == 0.0:
        return float("nan")
    return float(spearmanr(a[mask], b[mask]).statistic)


def bootstrap_spearman_over_parents(
    df: pd.DataFrame,
    x: str,
    y: str,
    *,
    parent_col: str = "parent_id",
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Bootstrap CI for the pooled Spearman ``rho[x, y]`` resampling PARENTS.

    The resampling unit is the parent, not the tile: tiles within one glass are
    not independent, so a tile-level bootstrap would understate the CI. Each
    replicate draws ``n_parents`` parents with replacement, pools their tiles,
    and recomputes the pooled Spearman. Returns the point estimate, the CI, and
    the number of parents.
    """
    parents = [str(p) for p in pd.unique(df[parent_col])]
    groups = {p: df[df[parent_col].astype(str) == p] for p in parents}
    point = _pooled_spearman(df, x, y)
    rng = np.random.default_rng(int(seed))
    n_par = len(parents)
    boot = []
    for _ in range(int(n_boot)):
        pick = rng.choice(n_par, size=n_par, replace=True)
        sample = pd.concat([groups[parents[i]] for i in pick], ignore_index=True)
        r = _pooled_spearman(sample, x, y)
        if math.isfinite(r):
            boot.append(r)
    boot = np.asarray(boot, dtype=float)
    lo = float(np.quantile(boot, alpha / 2.0)) if boot.size else float("nan")
    hi = float(np.quantile(boot, 1.0 - alpha / 2.0)) if boot.size else float("nan")
    return {
        "statistic": "spearman",
        "x": x,
        "y": y,
        "point": point,
        "ci_low": lo,
        "ci_high": hi,
        "alpha": float(alpha),
        "n_parents": int(n_par),
        "n_boot": int(boot.size),
    }


def capture_probability_over_parents(
    df: pd.DataFrame,
    *,
    capture_col: str = "captured",
    chance_col: str = "capture_chance",
    parent_col: str = "parent_id",
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Estimate P(the band lands in the tile) with a PARENT bootstrap.

    This is the quantity the collapse law is actually a statement about, and
    unlike ``chi`` it is a probability by construction: each row contributes a
    0/1 realisation of the event, and the probability is the expectation over
    parents and tiles. The resampling unit is the parent, never the tile.

    ``chance``, when the column is present, is the mean per-tile chance level
    ``2 * capture_tol / period`` under a uniformly random band position, so the
    capture rate is never reported without the null it must beat.
    """
    if capture_col not in df.columns:
        return {
            "estimand": "P(band lands in the tile)",
            "available": False,
            "reason": f"missing {capture_col!r}",
        }
    parents = [str(p) for p in pd.unique(df[parent_col])]
    groups = {p: df[df[parent_col].astype(str) == p] for p in parents}

    def _rate(frame: pd.DataFrame) -> float:
        v = frame[capture_col].to_numpy(dtype=float)
        v = v[np.isfinite(v)]
        return float(v.mean()) if v.size else float("nan")

    point = _rate(df)
    rng = np.random.default_rng(int(seed))
    boot = []
    for _ in range(int(n_boot)):
        pick = rng.choice(len(parents), size=len(parents), replace=True)
        r = _rate(pd.concat([groups[parents[i]] for i in pick], ignore_index=True))
        if math.isfinite(r):
            boot.append(r)
    boot = np.asarray(boot, dtype=float)
    chance = float("nan")
    if chance_col in df.columns:
        c = df[chance_col].to_numpy(dtype=float)
        c = c[np.isfinite(c)]
        chance = float(c.mean()) if c.size else float("nan")
    return {
        "estimand": "P(band lands in the tile)",
        "available": True,
        "capture_col": capture_col,
        "point": point,
        "ci_low": float(np.quantile(boot, alpha / 2.0)) if boot.size else float("nan"),
        "ci_high": (
            float(np.quantile(boot, 1.0 - alpha / 2.0)) if boot.size else float("nan")
        ),
        "chance": chance,
        "alpha": float(alpha),
        "n_parents": int(len(parents)),
        "n_boot": int(boot.size),
        "resampling_unit": "parent",
    }


def decile_effect(
    df: pd.DataFrame, *, chi_col: str = "chi", softness_col: str, q: float = 0.1
) -> dict:
    """Mean ``chi`` at the stiffest decile of tiles minus the softest decile.

    Stiffest = lowest softness (bottom ``q`` quantile); softest = highest
    softness (top ``q`` quantile). The claim predicts a POSITIVE difference:
    control authority is higher in the stiff decile.
    """
    s = df[softness_col].to_numpy(dtype=float)
    c = df[chi_col].to_numpy(dtype=float)
    mask = np.isfinite(s) & np.isfinite(c)
    s, c = s[mask], c[mask]
    if s.size < 2:
        return {
            "q": float(q),
            "chi_stiffest_decile_mean": float("nan"),
            "chi_softest_decile_mean": float("nan"),
            "difference_stiff_minus_soft": float("nan"),
            "n_stiff": 0,
            "n_soft": 0,
        }
    lo = float(np.quantile(s, q))
    hi = float(np.quantile(s, 1.0 - q))
    stiff = c[s <= lo]
    soft = c[s >= hi]
    m_stiff = float(stiff.mean()) if stiff.size else float("nan")
    m_soft = float(soft.mean()) if soft.size else float("nan")
    return {
        "q": float(q),
        "chi_stiffest_decile_mean": m_stiff,
        "chi_softest_decile_mean": m_soft,
        "difference_stiff_minus_soft": float(m_stiff - m_soft),
        "n_stiff": int(stiff.size),
        "n_soft": int(soft.size),
    }


def verify_tile_magnitude_matched(
    df: pd.DataFrame, *, rtol: float = 1e-9, parent_col: str = "parent_id"
) -> dict:
    """Verify the edit magnitude is equal across every tile of each parent.

    Checks the realised total displacement norm and the nominal amplitude, per
    parent, and reports the worst relative spread rather than assuming a match.
    """
    worst_norm = 0.0
    worst_amp = 0.0
    per_parent = {}
    for pid, grp in df.groupby(parent_col):
        norms = grp["total_disp_norm"].to_numpy(dtype=float)
        amps = grp["edit_amplitude"].to_numpy(dtype=float)
        if norms.size == 0:
            continue
        mean_norm = float(np.mean(norms))
        spread_norm = (norms.max() - norms.min()) / mean_norm if mean_norm > 0 else 0.0
        mean_amp = float(np.mean(amps))
        spread_amp = (amps.max() - amps.min()) / mean_amp if mean_amp > 0 else 0.0
        per_parent[str(pid)] = {
            "n_tiles": int(norms.size),
            "total_disp_norm_mean": mean_norm,
            "total_disp_norm_rel_spread": float(spread_norm),
            "amplitude_rel_spread": float(spread_amp),
        }
        worst_norm = max(worst_norm, float(spread_norm))
        worst_amp = max(worst_amp, float(spread_amp))
    return {
        "rtol": float(rtol),
        "worst_total_disp_norm_rel_spread": float(worst_norm),
        "worst_amplitude_rel_spread": float(worst_amp),
        "matched": bool(worst_norm <= rtol and worst_amp <= rtol),
        "per_parent": per_parent,
    }


# --------------------------------------------------------------------------- #
# The unedited measurements the collapse law consumes
# --------------------------------------------------------------------------- #


def unedited_site_columns(payload: dict, tile_index: int) -> dict:
    """Every map column that must come from the UNEDITED run, and nothing else.

    THE LEAKAGE FIREWALL. ``payload`` is the stage-1 record produced by
    :func:`_reference_worker`, which shears the parent WITHOUT any edit; the
    edited run is not an argument, so no edited quantity can reach ``g0``,
    ``gamma_c`` or the incumbent scores even by accident. If any of these were
    computed from the edited run the law would be circular -- ``chi`` would be
    predicting a quantity that already knew the answer -- so this is enforced
    structurally rather than by convention, and ``tests/test_controllability.py``
    asserts both that the columns are exactly :data:`UNEDITED_COLUMNS` and that
    they are unchanged when the edited run is changed arbitrarily.

    ``chi`` itself is the ONLY thing in the map that is allowed to come from the
    edited run.
    """
    t = int(tile_index)
    kappa = float(payload["kappa_tile"][t])
    return {
        # The measured critical strain of THIS parent's unedited shear. Not
        # gamma_field, which is the strain the mobility field was evaluated at.
        "gamma_c": float(payload["gamma_c"]),
        "gamma_c_source": str(GAMMA_C_DEFINITION),
        # kappa(r): the local stiffness proxy the Eshelby drive scales with.
        "local_modulus_proxy": kappa,
        # g0(r): the site's baseline energy-release advantage, unedited.
        "g0": float(payload["g0_tile"][t]),
        # The unedited flow activity in exactly the shell the edit acts on:
        # a measured, non-geometric description of how favoured the site already
        # was. Reported as a diagnostic; it is NOT the score fed to F_G.
        "local_activity_mean": float(payload["activity_tile"][t]),
        # The incumbent site: where the unedited band actually concentrated
        # flow. Its kappa is the sample codimension.stats.collapse.test_corollaries wants for
        # ``band_kappa``; one value per parent, constant across that parent's
        # tiles.
        "incumbent_kappa": float(payload["incumbent_kappa"]),
        "incumbent_g0": float(payload["incumbent_g0"]),
        "incumbent_activity": float(payload["incumbent_activity"]),
        "incumbent_site_x": float(payload["incumbent_site"][0]),
        "incumbent_site_y": float(payload["incumbent_site"][1]),
        # Provenance of the F_G sample that lives in the companion table.
        "score_max_g0": float(payload["score_max_g0"]),
        "n_score_sites": int(payload["n_score_sites"]),
    }


def incumbent_score_table(payloads) -> pd.DataFrame:
    """The tidy UNEDITED per-site score table from which ``F_G`` is measured.

    One row per (parent, site). ``site_kind`` is ``"score_grid"`` for the dense
    ``n_score_sites`` grid and ``"tile_center"`` for the map's own tile centres,
    so the sample can be restricted to either without a second run. Every column
    is a function of the unedited reference shear and the undeformed inherent
    structure; there is no edited quantity in the schema at all, which is the
    point of keeping it in its own artifact.

    Feed it to :func:`codimension.stats.collapse.measure_FG` with ``score_col="g0"``. Because
    band selection is a winner-take-all maximum over competing sites, the
    extreme-value sample is the per-parent block maximum,
    ``table.groupby("parent_id")["g0"].max()``, which is also carried on every
    row as ``score_max_g0`` -- and, since the sites are recorded individually and
    not only as maxima, a maximum over any resampled site subset can be formed
    downstream with no parametric assumption anywhere.
    """
    rows: list[dict] = []
    for payload in payloads:
        common = {
            "parent_index": int(payload["parent_index"]),
            "parent_id": str(payload["parent_id"]),
            "parent_seed": int(payload["parent_seed"]),
            "n": int(payload["n"]),
            "T_prep": float(payload["T_prep"]),
            "L": float(payload["L"]),
            "r_pert": float(payload["r_pert"]),
            "softness_field": str(payload["softness_field"]),
            # No edited run touches this table. Stated in the data, not only in
            # the docstring, so a reader of the parquet alone can check it.
            "edit_applied": False,
            "gamma_c": float(payload["gamma_c"]),
            "gamma_c_source": str(GAMMA_C_DEFINITION),
            "gamma_field": float(payload["gamma_field"]),
            "g0_definition": str(G0_DEFINITION),
            "band_normal_ref_x": float(payload["nhat_ref"][0]),
            "band_normal_ref_y": float(payload["nhat_ref"][1]),
            "band_period_ref": float(payload["period_ref"]),
            "band_offset_ref": float(payload["offset_ref"]),
            "n_score_sites": int(payload["n_score_sites"]),
            "score_grid_g": int(payload["score_grid_g"]),
            "score_max_g0": float(payload["score_max_g0"]),
            "incumbent_site_index": int(payload["incumbent_site_index"]),
        }
        blocks = (
            (
                "score_grid",
                payload["score_centres"],
                payload["prop_score"],
                payload["kappa_score"],
                payload["g0_score"],
                payload["activity_score"],
                payload["dist_score"],
            ),
            (
                "tile_center",
                payload["centres"],
                payload["prop_shell"],
                payload["kappa_tile"],
                payload["g0_tile"],
                payload["activity_tile"],
                payload["dist_tile_to_band"],
            ),
        )
        for kind, centres, prop, kappa, g0, activity, dist in blocks:
            centres = np.asarray(centres, dtype=np.float64)
            for k in range(len(centres)):
                rows.append(
                    {
                        **common,
                        "site_kind": kind,
                        "site_index": int(k),
                        "site_x": float(centres[k, 0]),
                        "site_y": float(centres[k, 1]),
                        "local_propensity_mean": float(prop[k]),
                        "local_modulus_proxy": float(kappa[k]),
                        "g0": float(g0[k]),
                        "local_activity_mean": float(activity[k]),
                        "dist_to_incumbent_band": float(dist[k]),
                        "is_incumbent_site": bool(
                            kind == "score_grid"
                            and int(k) == int(payload["incumbent_site_index"])
                        ),
                    }
                )
    if not rows:
        return pd.DataFrame()
    return (
        pd.DataFrame(rows)
        .sort_values(["parent_index", "site_kind", "site_index"])
        .reset_index(drop=True)
    )


# --------------------------------------------------------------------------- #
# Seeds
# --------------------------------------------------------------------------- #


def _parent_seed(index: int, seed0: int) -> int:
    return int(seed0 + 1013 * int(index))


def _edit_seed(index: int, seed0: int) -> int:
    """One edit seed per parent, shared by every tile of that parent, so the
    edit is the *same* random shell everywhere and only its centre moves."""
    return int(seed0 + 1013 * int(index) + 500_000)


# --------------------------------------------------------------------------- #
# Stage 1: prepare each parent, shear it unedited, build the softness fields
# --------------------------------------------------------------------------- #


def _reference_worker(job) -> dict:
    """Module-level, picklable stage-1 worker (macOS spawn safe).

    The last element is the AQS ``stepper``. It is POSITIONAL and REQUIRED
    rather than optional-with-a-default, so a caller that builds this tuple and
    forgets it fails immediately on the unpack instead of silently reverting the
    shear to FIRE after paying for the swap-MC preparation.
    """
    (
        index,
        n,
        T_prep,
        seed,
        n_sweeps_equil,
        n_sweeps_prod,
        gamma_max,
        dgamma,
        ftol,
        flow_window,
        dose,
        r_pert,
        n_tiles,
        e_seed,
        softness_field,
        n_score_sites,
        stepper,
    ) = job
    t0 = time.perf_counter()
    rec = prepare_parent(
        n=n,
        T_prep=T_prep,
        seed=seed,
        n_sweeps_equil=n_sweeps_equil,
        n_sweeps_prod=n_sweeps_prod,
    )
    pos = np.ascontiguousarray(rec["pos"], dtype=np.float64)
    diam = np.ascontiguousarray(rec["diam"], dtype=np.float64)
    L = float(rec["L"])

    # Unedited reference shear -> the incumbent band family.
    run = _shear_and_phenotype(
        pos, diam, L, gamma_max=gamma_max, dgamma=dgamma, ftol=ftol,
        flow_window=flow_window, stepper=str(stepper),
    )
    nhat_ref = np.array(
        [run["band_normal_own_x"], run["band_normal_own_y"]], dtype=np.float64
    )
    period_ref = float(run["band_period_own"])
    offset_ref = float(run["band_offset_own"])
    snr_ref = float(run["band_snr_own"])
    gamma_field = float(run["gamma_field"])

    # THE MEASURED CRITICAL STRAIN, from this unedited reference shear: the
    # strain of the largest stress drop, i.e. the band-formation event. It is
    # deliberately not gamma_field, which is only the strain at which the
    # mobility field was evaluated (the top of the flow window); codimension.stats.collapse
    # refused to conflate the two and both are kept under distinct names. It
    # costs no extra shear because the unedited shear is already run here to
    # define the reference band family.
    gamma_c = float(run["gamma_at_max_drop"])

    # Softness fields on the UNDEFORMED inherent structure. thermal_labels
    # raises if this is not a mechanical minimum; prepare_parent FIRE-relaxed it.
    labels, _ = thermal_labels(pos, diam, L, PropensityConfig())
    propensity = np.ascontiguousarray(labels[softness_field], dtype=np.float64)
    proxy = np.ascontiguousarray(softness_proxy(pos, diam, L), dtype=np.float64)

    g, width, centres = tile_grid(L, n_tiles)
    n_tiles_total = int(g * g)
    tile_of = assign_tiles(pos, L, g)

    prop_shell = local_mean_at_centres(propensity, pos, L, centres, r_pert)
    proxy_shell = local_mean_at_centres(proxy, pos, L, centres, r_pert)
    prop_tile = tile_means(propensity, tile_of, n_tiles_total)
    proxy_tile = tile_means(proxy, tile_of, n_tiles_total)
    counts = np.bincount(tile_of, minlength=n_tiles_total).astype(np.int64)

    box_centre = np.array([0.5 * L, 0.5 * L], dtype=np.float64)
    dist_centre = np.hypot(centres[:, 0] - box_centre[0], centres[:, 1] - box_centre[1])

    # ---------------------------------------------------------------- #
    # The three unedited measurements the closed-form collapse law needs.
    # Every line below reads only `run` (the UNEDITED shear), `propensity`
    # (the undeformed inherent structure) and geometry. No edit exists yet
    # at this point in the pipeline, which is what makes the law non-circular.
    # ---------------------------------------------------------------- #

    # The unedited accumulated flow-window mobility, averaged over exactly the
    # shell the edit will act on. Indexed by particle identity, so averaging it
    # over the particles near a PARENT-frame site is the right pairing.
    acc_unedited = np.asarray(run["acc"], dtype=np.float64).reshape(-1)
    activity_tile = local_mean_at_centres(acc_unedited, pos, L, centres, r_pert)

    kappa_tile = modulus_proxy(prop_shell)
    g0_tile = baseline_energy_release(kappa_tile, gamma_c)

    # A denser set of competing sites, for the extreme-value sample only. This
    # buys arithmetic, never a shear: the score is a function of quantities that
    # have already been computed once for this parent.
    score_grid_g, _, score_centres = tile_grid(L, int(n_score_sites))
    prop_score = local_mean_at_centres(propensity, pos, L, score_centres, r_pert)
    activity_score = local_mean_at_centres(
        acc_unedited, pos, L, score_centres, r_pert
    )
    kappa_score = modulus_proxy(prop_score)
    g0_score = baseline_energy_release(kappa_score, gamma_c)

    # Geometry, recorded as geometry and never relabelled as an energy release:
    # how far each site sits from the band the UNEDITED glass actually chose.
    def _dist_to_band(cs):
        out = np.full(len(cs), np.nan, dtype=np.float64)
        for k in range(len(cs)):
            intended = affine_offset(cs[k], nhat_ref, period_ref, gamma_field)
            err = placement_error(intended, offset_ref, period_ref)
            if math.isfinite(err):
                out[k] = abs(err)
        return out

    dist_tile_to_band = _dist_to_band(centres)
    dist_score = _dist_to_band(score_centres)

    # The incumbent site: the competing site that actually won in the unedited
    # glass, identified by the measured flow activity rather than by geometry.
    finite_activity = np.where(np.isfinite(activity_score), activity_score, -np.inf)
    incumbent_index = int(np.argmax(finite_activity))
    score_max = g0_score[np.isfinite(g0_score)]

    return {
        "parent_index": int(index),
        "parent_id": str(rec["parent_id"]),
        "parent_seed": int(seed),
        "n": int(n),
        "T_prep": float(T_prep),
        "L": L,
        "pos": pos,
        "diam": diam,
        "u_inherent_before": float(rec["u_inherent"]),
        "pressure_before": float(rec["pressure"]),
        "equilibrated": bool(rec["equilibrated"]),
        "drift_z": float(rec["drift_z"]),
        "nhat_ref": nhat_ref,
        "period_ref": period_ref,
        "offset_ref": offset_ref,
        "snr_ref": snr_ref,
        "gamma_field": gamma_field,
        "gamma_c": gamma_c,
        "band_field_source_ref": str(run["band_field_source"]),
        "g": int(g),
        "tile_width": float(width),
        "n_tiles_total": n_tiles_total,
        "centres": centres,
        "dist_centre": dist_centre,
        "prop_shell": prop_shell,
        "proxy_shell": proxy_shell,
        "prop_tile": prop_tile,
        "proxy_tile": proxy_tile,
        "counts": counts,
        "edit_seed": int(e_seed),
        "softness_field": str(softness_field),
        "r_pert": float(r_pert),
        # --- unedited measurements for the collapse law --- #
        "kappa_tile": kappa_tile,
        "g0_tile": g0_tile,
        "activity_tile": activity_tile,
        "dist_tile_to_band": dist_tile_to_band,
        "score_grid_g": int(score_grid_g),
        "n_score_sites": int(score_grid_g * score_grid_g),
        "score_centres": score_centres,
        "prop_score": prop_score,
        "kappa_score": kappa_score,
        "g0_score": g0_score,
        "activity_score": activity_score,
        "dist_score": dist_score,
        "score_max_g0": float(score_max.max()) if score_max.size else float("nan"),
        "incumbent_site_index": incumbent_index,
        "incumbent_site": score_centres[incumbent_index].copy(),
        "incumbent_kappa": float(kappa_score[incumbent_index]),
        "incumbent_g0": float(g0_score[incumbent_index]),
        "incumbent_activity": float(activity_score[incumbent_index]),
        "wall_seconds_reference": float(time.perf_counter() - t0),
    }


# --------------------------------------------------------------------------- #
# Stage 2: one matched edit in one tile
# --------------------------------------------------------------------------- #


def _tile_worker(job) -> dict:
    """Module-level, picklable stage-2 worker: chi for one tile of one parent."""
    (
        payload,
        tile_index,
        gamma_max,
        dgamma,
        ftol,
        flow_window,
        dose,
        r_pert,
        target_norm,
    ) = job
    t0 = time.perf_counter()
    pos = np.ascontiguousarray(payload["pos"], dtype=np.float64)
    diam = np.ascontiguousarray(payload["diam"], dtype=np.float64)
    L = float(payload["L"])
    centre = np.asarray(payload["centres"][tile_index], dtype=np.float64)
    nhat_ref = np.asarray(payload["nhat_ref"], dtype=np.float64)
    period_ref = float(payload["period_ref"])
    gamma_field = float(payload["gamma_field"])

    edited, prov = apply_matched_shell_edit(
        pos,
        L,
        centre,
        delta=float(dose),
        r_pert=float(r_pert),
        seed=int(payload["edit_seed"]),
        target_norm=float(target_norm),
    )
    run = _shear_and_phenotype(
        edited, diam, L, gamma_max=gamma_max, dgamma=dgamma, ftol=ftol, flow_window=flow_window
    )

    # The edited band is measured in the REFERENCE family so intended and
    # measured offsets are comparable; the tile centre is advected into the
    # sheared frame the same way (affine_offset), exactly as the pilot does.
    _, per_ref, measured_offset, measured_snr = band_phase(
        run["acc"], run["pos_field"], L, run["gamma_field"], nhat=nhat_ref, period=period_ref
    )
    intended_offset = affine_offset(centre, nhat_ref, period_ref, gamma_field)
    err = placement_error(intended_offset, measured_offset, period_ref)
    abs_err = float(abs(err)) if math.isfinite(err) else float("nan")
    chi = chi_from_error(abs_err, period_ref)

    # Distance from the tile to the incumbent (unedited) band along the normal:
    # an extra geometric covariate for the robustness partial.
    incumbent_err = placement_error(intended_offset, float(payload["offset_ref"]), period_ref)
    dist_incumbent = float(abs(incumbent_err)) if math.isfinite(incumbent_err) else float("nan")

    # A CAUSAL control-authority score: how much closer to the tile the edit
    # pulled the band than it sat WITHOUT the edit, normalised by chance. This
    # subtracts the "band was already near the tile" baseline that plain capture
    # (chi) silently rewards; chi_causal > 0 iff the edit genuinely relocated the
    # band toward the tile. Argued in the report as the cleaner definition.
    chi_causal = float("nan")
    if math.isfinite(abs_err) and math.isfinite(dist_incumbent) and period_ref > 0.0:
        chi_causal = float((dist_incumbent - abs_err) / (period_ref / 4.0))

    # The two probability-valued readings of the SAME measurement, added because
    # a CDF-valued law cannot be compared against chi, which is negative
    # whenever the band lands on the far side of the box. Neither clips: chi is
    # in [-1, 1] by construction (placement_error wraps into [-P/2, P/2]), so
    # the link is exact, and `captured` is a 0/1 event and not a rescaling at
    # all. The raw chi and chi_causal above are untouched.
    chi_unit = chi_unit_from_error(abs_err, period_ref)
    capture_tol = capture_tolerance(float(payload["tile_width"]), nhat_ref)
    captured = capture_indicator(abs_err, capture_tol)
    capture_chance = (
        float(min(1.0, 2.0 * capture_tol / period_ref))
        if math.isfinite(capture_tol) and math.isfinite(period_ref) and period_ref > 0.0
        else float("nan")
    )

    u_before = float(payload["u_inherent_before"])
    u_after = float(run["u_inherent_after"])
    du = u_after - u_before

    prop_shell = float(payload["prop_shell"][tile_index])
    row = {
        "parent_index": int(payload["parent_index"]),
        "parent_id": str(payload["parent_id"]),
        "parent_seed": int(payload["parent_seed"]),
        "n": int(payload["n"]),
        "T_prep": float(payload["T_prep"]),
        "L": L,
        "dose": float(dose),
        "r_pert": float(r_pert),
        "softness_field": str(payload["softness_field"]),
        # Tile geometry.
        "tile_index": int(tile_index),
        "tile_row": int(tile_index % int(payload["g"])),
        "tile_col": int(tile_index // int(payload["g"])),
        "n_tiles_total": int(payload["n_tiles_total"]),
        "tile_width": float(payload["tile_width"]),
        "tile_center_x": float(centre[0]),
        "tile_center_y": float(centre[1]),
        "dist_to_box_centre": float(payload["dist_centre"][tile_index]),
        "dist_to_incumbent_band": dist_incumbent,
        "n_in_tile": int(payload["counts"][tile_index]),
        # Softness / modulus.
        "local_propensity_mean": prop_shell,
        "local_softness_proxy_mean": float(payload["proxy_shell"][tile_index]),
        "local_propensity_tile_mean": float(payload["prop_tile"][tile_index]),
        "local_softness_proxy_tile_mean": float(payload["proxy_tile"][tile_index]),
        # NOTE: local_modulus_proxy (kappa) now comes from
        # unedited_site_columns() with the rest of the unedited measurements, so
        # that every input to the collapse law is produced in one place that
        # cannot see the edited run.
        "edited_shear_modulus": float(run["shear_modulus"]),
        # Edit provenance.
        "operator": str(prov["operator"]),
        "edit_center_x": float(prov["center"][0]),
        "edit_center_y": float(prov["center"][1]),
        "edit_amplitude": float(prov["amplitude"]),
        "rms_displacement": float(prov["rms_displacement"]),
        "com_shift": float(prov["com_shift"]),
        "n_affected": int(prov["n_affected"]),
        "total_disp_norm": float(prov["total_disp_norm"]),
        "nominal_total_disp_norm": float(prov["nominal_total_disp_norm"]),
        "magnitude_scale": float(prov["magnitude_scale"]),
        "edit_seed": int(payload["edit_seed"]),
        # Reference band.
        "band_normal_ref_x": float(nhat_ref[0]),
        "band_normal_ref_y": float(nhat_ref[1]),
        "band_period_ref": period_ref,
        "band_offset_ref": float(payload["offset_ref"]),
        "band_snr_ref": float(payload["snr_ref"]),
        "gamma_field": gamma_field,
        "band_field_source_ref": str(payload["band_field_source_ref"]),
        # Edited band.
        "band_normal_own_x": float(run["band_normal_own_x"]),
        "band_normal_own_y": float(run["band_normal_own_y"]),
        "band_period_own": float(run["band_period_own"]),
        "band_offset_own": float(run["band_offset_own"]),
        "band_snr_own": float(run["band_snr_own"]),
        "band_field_source": str(run["band_field_source"]),
        "intended_offset": float(intended_offset),
        "measured_offset": float(measured_offset),
        "measured_snr_ref_family": float(measured_snr),
        "placement_error": float(err) if math.isfinite(err) else float("nan"),
        "abs_placement_error": abs_err,
        "chance_abs": float(period_ref / 4.0) if math.isfinite(period_ref) else float("nan"),
        "chi": chi,
        "chi_causal": chi_causal,
        # Probability-valued targets for the CDF-valued collapse law.
        "chi_unit": chi_unit,
        "chi_unit_link": str(CHI_UNIT_LINK),
        "captured": captured,
        "capture_tol": capture_tol,
        "capture_chance": capture_chance,
        "capture_definition": str(CAPTURE_DEFINITION),
        # Explicitly an EDITED-run quantity, named so it can never be mistaken
        # for gamma_c. Useful for asking whether the edit moved the failure
        # strain; never an input to g0 or F_G.
        "gamma_at_max_drop_edited": float(run["gamma_at_max_drop"]),
        # Energetics.
        "u_inherent_before": u_before,
        "u_inherent_after": u_after,
        "du_inherent": float(du),
        "pressure_before": float(payload["pressure_before"]),
        "pressure_after": float(run["pressure_after"]),
        "basin_changed": bool(abs(du) > BASIN_TOL),
        "minimize_fmax": float(run["minimize_fmax"]),
        "n_unconverged": int(run["n_unconverged"]),
        "worst_fmax": float(run["worst_fmax"]),
        "equilibrated": bool(payload["equilibrated"]),
        "drift_z": float(payload["drift_z"]),
        "wall_seconds": float(time.perf_counter() - t0),
    }
    # The unedited measurements the collapse law consumes, from a function that
    # cannot see `run`, `edited` or `prov`. Fail closed if the two declarations
    # ever drift apart, because a silently renamed g0 is a wrong number rather
    # than a missing one.
    unedited = unedited_site_columns(payload, tile_index)
    if tuple(sorted(unedited)) != UNEDITED_COLUMNS:
        raise RuntimeError(
            "unedited_site_columns drifted from UNEDITED_COLUMNS; the set of "
            "columns guaranteed leakage-free must stay exactly declared"
        )
    overlap = set(unedited) & set(row)
    if overlap:
        raise RuntimeError(
            f"unedited columns {sorted(overlap)} are also written by the edited "
            "tile worker; exactly one producer is allowed"
        )
    row.update(unedited)
    return row


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #


def _finite_stats(df: pd.DataFrame, column: str) -> dict:
    if column not in df.columns:
        return {"present": False}
    v = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float)
    finite = v[np.isfinite(v)]
    return {
        "present": True,
        "finite_fraction": float(np.mean(np.isfinite(v))) if v.size else float("nan"),
        "min": float(finite.min()) if finite.size else float("nan"),
        "max": float(finite.max()) if finite.size else float("nan"),
        "mean": float(finite.mean()) if finite.size else float("nan"),
        "n_finite": int(finite.size),
    }


def _collapse_law_inputs(df: pd.DataFrame, *, n_boot: int = 2000, seed: int = 0) -> dict:
    """Whether the map can actually feed ``codimension.stats.collapse``, and on what target.

    Reported so that the preflight question -- "does the artifact on disk
    contain the unedited measurements the law consumes?" -- is answered by the
    artifact's own report instead of by inspection.
    """
    chi_stats = _finite_stats(df, "chi")
    unit_stats = _finite_stats(df, "chi_unit")
    in_unit_interval = None
    if unit_stats.get("present") and unit_stats["n_finite"]:
        in_unit_interval = bool(
            unit_stats["min"] >= 0.0 and unit_stats["max"] <= 1.0
        )
    return {
        "law": "chi = F_G(g0 + b * kappa * gamma_c * A)",
        "g0": {**_finite_stats(df, "g0"), "definition": G0_DEFINITION},
        "gamma_c": {**_finite_stats(df, "gamma_c"), "definition": GAMMA_C_DEFINITION},
        "gamma_field_is_not_gamma_c": bool(
            "gamma_c" in df.columns
            and "gamma_field" in df.columns
            and not np.allclose(
                pd.to_numeric(df["gamma_c"], errors="coerce").to_numpy(dtype=float),
                pd.to_numeric(df["gamma_field"], errors="coerce").to_numpy(dtype=float),
                equal_nan=True,
            )
        ),
        "kappa": _finite_stats(df, "local_modulus_proxy"),
        "incumbent_kappa": _finite_stats(df, "incumbent_kappa"),
        "chi_raw": chi_stats,
        "chi_raw_is_a_probability": bool(
            chi_stats.get("present")
            and chi_stats.get("n_finite", 0) > 0
            and chi_stats["min"] >= 0.0
            and chi_stats["max"] <= 1.0
        ),
        "chi_unit": {**unit_stats, "link": CHI_UNIT_LINK},
        "chi_unit_in_unit_interval": in_unit_interval,
        "capture": {
            **_finite_stats(df, "captured"),
            "definition": CAPTURE_DEFINITION,
            "probability": capture_probability_over_parents(
                df, n_boot=n_boot, seed=seed
            ),
        },
        "n_score_sites": (
            int(pd.to_numeric(df["n_score_sites"], errors="coerce").max())
            if "n_score_sites" in df.columns and len(df)
            else 0
        ),
        "extra_shears_for_FG_per_parent": 0,
    }


def summarize_controllability(
    df: pd.DataFrame,
    *,
    softness_col: str = "local_propensity_mean",
    chi_col: str = "chi",
    partial_covariates: Sequence[str] = PARTIAL_COVARIATES,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """Every number the report exists to produce.

    * Raw pooled Spearman ``rho[chi, softness]`` (claim: NEGATIVE) with a
      bootstrap CI over PARENTS.
    * The partial correlation ``rho[chi, softness | covariates]`` regressing out
      distance-to-box-centre and the edit-magnitude residual, reported beside
      the raw number.
    * The effect size: mean ``chi`` at the stiffest decile minus the softest.
    """
    raw = _pooled_spearman(df, softness_col, chi_col)
    boot = bootstrap_spearman_over_parents(
        df, softness_col, chi_col, n_boot=n_boot, seed=seed
    )

    covs = [df[c].to_numpy(dtype=float) for c in partial_covariates if c in df.columns]
    partial = partial_spearman(
        df[chi_col].to_numpy(dtype=float),
        df[softness_col].to_numpy(dtype=float),
        *covs,
    )
    # A robustness partial that also removes distance-to-incumbent and the
    # post-minimisation energy change, in case a referee prefers those.
    robust_names = [
        c
        for c in (*partial_covariates, "dist_to_incumbent_band", "du_inherent")
        if c in df.columns
    ]
    partial_robust = partial_spearman(
        df[chi_col].to_numpy(dtype=float),
        df[softness_col].to_numpy(dtype=float),
        *[df[c].to_numpy(dtype=float) for c in robust_names],
    )

    per_parent = {}
    for pid, grp in df.groupby("parent_id"):
        per_parent[str(pid)] = _pooled_spearman(grp, softness_col, chi_col)

    effect = decile_effect(df, chi_col=chi_col, softness_col=softness_col)
    mag = verify_tile_magnitude_matched(df)

    chi_vals = df[chi_col].to_numpy(dtype=float)
    chi_vals = chi_vals[np.isfinite(chi_vals)]
    return {
        "collapse_law_inputs": _collapse_law_inputs(df, n_boot=n_boot, seed=seed),
        "produced_by": PRODUCED_BY,
        "softness_col": softness_col,
        "chi_col": chi_col,
        "n_parents": int(df["parent_id"].nunique()),
        "n_tiles_total": int(df["tile_index"].nunique()) if "tile_index" in df else 0,
        "n_rows": int(len(df)),
        "chi_finite_fraction": float(np.mean(np.isfinite(df[chi_col].to_numpy(dtype=float)))),
        "chi_mean": float(chi_vals.mean()) if chi_vals.size else float("nan"),
        "chi_median": float(np.median(chi_vals)) if chi_vals.size else float("nan"),
        "raw_spearman": raw,
        "raw_spearman_bootstrap": boot,
        "partial_spearman": partial,
        "partial_covariates": tuple(c for c in partial_covariates if c in df.columns),
        "partial_spearman_robust": partial_robust,
        "partial_covariates_robust": tuple(robust_names),
        "per_parent_spearman": per_parent,
        "decile_effect": effect,
        "magnitude": mag,
    }


def _fmt(v, prec: int = 4) -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(f):
        return "nan"
    return f"{f:.{prec}f}"


def write_controllability_report(
    df: pd.DataFrame,
    path,
    *,
    softness_col: str = "local_propensity_mean",
    n_boot: int = 2000,
    seed: int = 0,
    scale_note: str = "",
) -> str:
    """Write the controllability-map report and return its text."""
    s = summarize_controllability(
        df, softness_col=softness_col, n_boot=n_boot, seed=seed
    )
    boot = s["raw_spearman_bootstrap"]
    eff = s["decile_effect"]
    mag = s["magnitude"]
    lines: list[str] = []
    add = lines.append

    add("# Controllability map: chi(r) vs softness")
    add("")
    add("Produced by codimension.perturb.controllability.map_controllability.")
    add(f"Artifact: results/controllability_map.parquet (produced_by={PRODUCED_BY}).")
    if scale_note:
        add("")
        add(scale_note)
    add("")
    add(
        f"{s['n_parents']} parents x up to {s['n_tiles_total']} tiles "
        f"= {s['n_rows']} matched-edit shears. "
        f"chi finite on {_fmt(100 * s['chi_finite_fraction'], 1)}% of tiles."
    )
    add(f"Softness field for the correlation: {softness_col} (harmonic caging trace; "
        "its MINIMUM is the stiffest site).")
    add("")
    add("## chi, defined")
    add("")
    add("Per tile, the edited run's band is measured in the reference band family and")
    add("its offset compared with the tile centre's advected offset:")
    add("    err = placement_error(intended_offset, measured_offset, period)")
    add("    chi = 1 - |err| / (period / 4)")
    add("chi = 0 at chance, chi = 1 at perfect capture, chi < 0 on the far side.")
    add("")
    add("## 1. Raw correlation chi vs softness (claim: NEGATIVE)")
    add("")
    add(f"pooled Spearman rho[softness, chi] : {_fmt(s['raw_spearman'])}")
    add(
        f"bootstrap {int((1 - boot['alpha']) * 100)}% CI over parents "
        f"({boot['n_parents']} parents, {boot['n_boot']} resamples) : "
        f"[{_fmt(boot['ci_low'])}, {_fmt(boot['ci_high'])}]"
    )
    add("")
    add("The bootstrap unit is the PARENT, not the tile: tiles within a glass are not")
    add("independent, so a tile-level bootstrap would understate the interval.")
    add("")
    add("Per-parent Spearman:")
    for pid, r in s["per_parent_spearman"].items():
        add(f"  {pid:<28}{_fmt(r)}")
    add("")
    add("## 2. Partial correlation (pre-empting the trivial-geometry objection)")
    add("")
    add("A referee will say 'you just found the middle of the box' or 'louder edits")
    add("capture more'. The partial correlation regresses both objections out:")
    add(f"  covariates            : {', '.join(s['partial_covariates'])}")
    add(f"  raw     rho[soft, chi] : {_fmt(s['raw_spearman'])}")
    add(f"  partial rho[soft, chi] : {_fmt(s['partial_spearman'])}")
    add("")
    add("Robustness partial, additionally removing distance-to-incumbent-band and the")
    add("post-minimisation energy change du_inherent:")
    add(f"  covariates            : {', '.join(s['partial_covariates_robust'])}")
    add(f"  partial rho[soft, chi] : {_fmt(s['partial_spearman_robust'])}")
    add("")
    add("Note: the edit magnitude (total injected norm) is matched across tiles to")
    add(f"float64 round-off (worst relative spread {mag['worst_total_disp_norm_rel_spread']:.2e}),")
    add("so the only 'loudness' that varies is the realised per-particle RMS")
    add("(rms_displacement), which is what the partial removes.")
    add("")
    add("## 3. Effect size: stiffest vs softest decile of tiles")
    add("")
    add(f"  chi at stiffest decile (lowest softness) : {_fmt(eff['chi_stiffest_decile_mean'])} "
        f"(n={eff['n_stiff']})")
    add(f"  chi at softest  decile (highest softness): {_fmt(eff['chi_softest_decile_mean'])} "
        f"(n={eff['n_soft']})")
    add(f"  difference (stiff - soft, claim POSITIVE): {_fmt(eff['difference_stiff_minus_soft'])}")
    add("")
    add("## 4. Edit magnitude equality (verified, not assumed)")
    add("")
    add(f"  worst relative spread, |dr| : {mag['worst_total_disp_norm_rel_spread']:.3e}")
    add(f"  worst relative spread, ampl.: {mag['worst_amplitude_rel_spread']:.3e}")
    add(f"  tolerance                   : {mag['rtol']:.1e}")
    add(f"  MATCHED                     : {mag['matched']}")
    add("")

    law = s["collapse_law_inputs"]
    add("## 5. Inputs to the closed-form collapse law, and the chi-support repair")
    add("")
    add(f"Law under test (codimension.stats.collapse): {law['law']}")
    add("")
    add("The first artifact could not test this, because it recorded chi, dose,")
    add("local_modulus_proxy and gamma_field but none")
    add("of the three UNEDITED measurements the law consumes. All three are recorded")
    add("now, and all three come from a function whose only data argument is the")
    add("unedited stage-1 payload, so the edited run cannot reach them. chi is the")
    add("only column in the map derived from an edited run.")
    add("")
    add("g0 (baseline energy-release advantage, unedited)")
    add(f"  definition : {law['g0']['definition']}")
    add("  derivation : the A -> 0 limit of the same Eshelby/Griffith expression whose")
    add("               O(A) term is the law's own b*kappa*gamma_c*A, so the form is")
    add("               forced and adds no fitted freedom.")
    add("  units      : proxy energy-release density, 1/length^2 in reduced units")
    add("               (kappa is an inverse mean-square caging displacement); the")
    add("               single fitted b carries the conversion.")
    if law["g0"].get("present"):
        add(
            f"  measured   : {law['g0']['n_finite']} finite, "
            f"range [{_fmt(law['g0']['min'], 6)}, {_fmt(law['g0']['max'], 6)}]"
        )
    else:
        add("  measured   : COLUMN ABSENT")
    add("")
    add("gamma_c (measured critical strain)")
    add(f"  definition : {law['gamma_c']['definition']}")
    add("  i.e. the strain of the largest stress drop of the UNEDITED reference shear")
    add("  (the band-formation event). It is NOT gamma_field, which is the strain the")
    add("  phenotype/mobility field was evaluated at. Both are kept, distinctly named.")
    if law["gamma_c"].get("present"):
        add(
            f"  measured   : range [{_fmt(law['gamma_c']['min'])}, "
            f"{_fmt(law['gamma_c']['max'])}]"
        )
        add(f"  distinct from gamma_field  : {law['gamma_field_is_not_gamma_c']}")
    else:
        add("  measured   : COLUMN ABSENT")
    add("")
    add("F_G (extreme-value CDF of the site score)")
    add("  Band selection is winner-take-all, so F_G is the CDF of the site-score")
    add("  MAXIMUM over competing sites in UNEDITED glasses, and cannot be measured")
    add("  from the edited map at all. It is measured from the companion artifact")
    add("  results/controllability_incumbent_scores.parquet")
    add(f"  (produced_by = {INCUMBENT_PRODUCED_BY}), one row per (parent, unedited")
    add("  site), via codimension.stats.collapse.measure_FG(score_col='g0'); the extreme-value")
    add("  sample is the per-parent block maximum groupby('parent_id').g0.max().")
    add("  Nothing is assumed to be Gumbel.")
    add(f"  sites scored per parent : {law['n_score_sites']}")
    add(f"  EXTRA SHEARS per parent : {law['extra_shears_for_FG_per_parent']}")
    add("  (the score is a function of the harmonic propensity field and of the")
    add("  unedited reference shear, both already computed once per parent).")
    add("")
    add("### chi is not a probability: the declared repair, without clipping")
    add("")
    add("A CDF-valued law predicts values in [0, 1]. chi does not live there: it is")
    add("negative wherever the band lands on the far side of the box.")
    if law["chi_raw"].get("present"):
        add(
            f"  raw chi range            : [{_fmt(law['chi_raw']['min'])}, "
            f"{_fmt(law['chi_raw']['max'])}]"
        )
        add(f"  raw chi is a probability : {law['chi_raw_is_a_probability']}")
    add("")
    add("Clipping is refused: it would delete exactly the observations that could")
    add("falsify the law. Two honest targets are recorded instead, and the raw chi")
    add("and chi_causal columns are left untouched.")
    add("")
    add("1. chi_unit -- a DECLARED, monotone, invertible link:")
    add(f"     {law['chi_unit']['link']}")
    add("     inverse: chi = 2 * chi_unit - 1")
    add("   Because placement_error wraps into [-P/2, P/2], |err| <= P/2 holds by")
    add("   construction, so chi lies in [-1, 1] and chi_unit in [0, 1] exactly --")
    add("   nothing is clipped anywhere. It is a probability with a meaning, not a")
    add("   rescaling: under a uniformly random band position chi_unit is the")
    add("   probability that a chance band would have landed further from the tile")
    add("   than this one did, and it is 0.5 at chance.")
    if law["chi_unit"].get("present"):
        add(
            f"   measured chi_unit range : [{_fmt(law['chi_unit']['min'])}, "
            f"{_fmt(law['chi_unit']['max'])}]  in [0,1]: "
            f"{law['chi_unit_in_unit_interval']}"
        )
    else:
        add("   measured chi_unit range : COLUMN ABSENT")
    add("")
    add("2. captured -- the probability the law is really about:")
    add(f"     {law['capture']['definition']}")
    add("   A 0/1 realisation of the event 'the edited band lands in the tile'.")
    add("   Passing chi_col='captured' to codimension.stats.collapse makes its mean squared")
    add("   residual the BRIER SCORE of the predicted probability, a proper scoring")
    add("   rule, with no link required at all. The probability itself is estimated")
    add("   across parents with a PARENT bootstrap.")
    prob = law["capture"].get("probability", {})
    if prob.get("available"):
        add(
            f"   P(capture) = {_fmt(prob['point'])} "
            f"[{_fmt(prob['ci_low'])}, {_fmt(prob['ci_high'])}] "
            f"over {prob['n_parents']} parents; chance = {_fmt(prob['chance'])}"
        )
    else:
        add("   P(capture): COLUMN ABSENT")
    add("")

    text = "\n".join(lines) + "\n"
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return text


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #


def map_controllability(
    root,
    *,
    n: int = 1024,
    n_parents: int = 6,
    T_prep: float = 0.07,
    n_sweeps: int = 100_000,
    n_tiles: int = 36,
    dose: float = 0.7,
    workers: int = 8,
    seed0: int = 800_000,
    gamma_max: float = 0.20,
    dgamma: float = 1e-4,
    ftol: float = 1e-10,
    flow_window=FLOW_WINDOW,
    r_pert: float = R_PERT_DEFAULT,
    softness_field: str = DEFAULT_SOFTNESS_FIELD,
    n_score_sites: int = DEFAULT_N_SCORE_SITES,
    n_boot: int = 2000,
    write: bool = True,
) -> pd.DataFrame:
    """Map the control-authority field chi(r) over ``n_parents`` glasses.

    For each parent: prepare it, shear it unedited (reference band), and build
    the harmonic-propensity and softness-proxy fields on the undeformed inherent
    structure. Then tile the box into ~``n_tiles`` regions and, in each tile,
    plant ONE magnitude-matched shell edit at the tile centre, shear with
    ``aqs_shear(..., ref_gamma=flow_window[0])`` (0.15 for the default window),
    and score band capture chi.

    ``n_parents`` defaults to 6 for a test-scale run; pass 30 for the real one.
    This is ~``n_parents * n_tiles`` shears. Both process pools are created here
    with an explicit spawn context and ``max_workers = workers``.

    ``n_score_sites`` sets how many UNEDITED sites per parent are scored for the
    empirical ``F_G`` sample. It costs **no extra shears at any value** -- the
    score is a function of the harmonic propensity field and of the unedited
    reference shear, both already computed once per parent -- so it does not
    scale the shear budget of the production run.

    Returns the per-tile DataFrame with the unedited incumbent-score table
    attached as ``df.attrs["incumbent_scores"]``. When ``write`` is True it also
    writes ``results/controllability_map.parquet``,
    ``results/controllability_incumbent_scores.parquet`` (both through
    :func:`codimension.harness.registry.write_table`) and the report
    ``results/reports/controllability_map.md``.
    """
    root = pathlib.Path(root)
    d = float(dose)
    if not math.isfinite(d) or d <= 0.0:
        raise ValueError("dose must be positive and finite")
    if int(workers) < 1:
        raise ValueError("workers must be >= 1")
    if int(n_score_sites) < 3:
        raise ValueError(
            "n_score_sites must be >= 3: an empirical extreme-value CDF cannot "
            "be measured from fewer competing sites"
        )
    n_sweeps_equil = int(n_sweeps)
    n_sweeps_prod = max(int(n_sweeps) // 5, 200)
    target_norm = edit_target_norm(d, r_pert)
    ctx = multiprocessing.get_context("spawn")

    stage1 = [
        (
            i,
            int(n),
            float(T_prep),
            _parent_seed(i, seed0),
            n_sweeps_equil,
            n_sweeps_prod,
            float(gamma_max),
            float(dgamma),
            float(ftol),
            tuple(flow_window),
            d,
            float(r_pert),
            int(n_tiles),
            _edit_seed(i, seed0),
            str(softness_field),
            int(n_score_sites),
            # Same reason as the du-selector campaign: this map is a completed
            # result and stays on the minimizer that produced it.
            "fire",
        )
        for i in range(int(n_parents))
    ]

    if int(workers) <= 1:
        payloads = [_reference_worker(job) for job in stage1]
    else:
        with ProcessPoolExecutor(max_workers=int(workers), mp_context=ctx) as ex:
            payloads = list(ex.map(_reference_worker, stage1))

    stage2 = []
    for payload in payloads:
        for tile_index in range(int(payload["n_tiles_total"])):
            stage2.append(
                (
                    payload,
                    int(tile_index),
                    float(gamma_max),
                    float(dgamma),
                    float(ftol),
                    tuple(flow_window),
                    d,
                    float(r_pert),
                    float(target_norm),
                )
            )

    if int(workers) <= 1:
        rows = [_tile_worker(job) for job in stage2]
    else:
        with ProcessPoolExecutor(max_workers=int(workers), mp_context=ctx) as ex:
            rows = list(ex.map(_tile_worker, stage2))

    df = pd.DataFrame(rows).sort_values(["parent_index", "tile_index"]).reset_index(drop=True)

    # The unedited incumbent-score sample F_G is measured from. Built from the
    # stage-1 payloads only, i.e. from glasses that were never edited.
    scores = incumbent_score_table(payloads)

    mag = verify_tile_magnitude_matched(df)
    df["magnitude_matched"] = bool(mag["matched"])
    df["magnitude_rel_spread"] = float(mag["worst_total_disp_norm_rel_spread"])
    df["magnitude_target_norm"] = float(target_norm)
    if not mag["matched"]:
        raise RuntimeError(
            "edit magnitude is not equal across tiles: worst relative spread "
            f"{mag['worst_total_disp_norm_rel_spread']:.3e} in total displacement "
            f"norm, {mag['worst_amplitude_rel_spread']:.3e} in amplitude. chi is only "
            "comparable across tiles at matched magnitude, so this is fatal."
        )

    if write:
        cfg = load_config(SPEC_DIR / "model_2d_poly.yaml")
        write_table(
            df,
            root / "results" / "controllability_map.parquet",
            produced_by=PRODUCED_BY,
            config=cfg,
            extra={
                "n": n,
                "n_parents": n_parents,
                "n_tiles_requested": n_tiles,
                "n_tiles_total": int(df["n_tiles_total"].iloc[0]) if len(df) else 0,
                "T_prep": T_prep,
                "dose": d,
                "softness_field": str(softness_field),
                "ref_gamma": float(flow_window[0]),
                "gamma_max": gamma_max,
                "magnitude_matched": str(mag["matched"]),
                "chi_definition": "1 - abs_placement_error / (band_period_ref / 4)",
                "chi_unit_link": CHI_UNIT_LINK,
                "capture_definition": CAPTURE_DEFINITION,
                "g0_definition": G0_DEFINITION,
                "gamma_c_definition": GAMMA_C_DEFINITION,
                "gamma_field_definition": (
                    "strain at which the phenotype/mobility field was evaluated; "
                    "NOT the critical strain"
                ),
                "n_score_sites_requested": int(n_score_sites),
                "n_score_sites": (
                    int(df["n_score_sites"].iloc[0]) if len(df) else 0
                ),
                "incumbent_scores_artifact": (
                    "results/controllability_incumbent_scores.parquet"
                ),
            },
        )
        write_table(
            scores,
            root / "results" / "controllability_incumbent_scores.parquet",
            produced_by=INCUMBENT_PRODUCED_BY,
            config=cfg,
            extra={
                "n": n,
                "n_parents": n_parents,
                "T_prep": T_prep,
                "softness_field": str(softness_field),
                "ref_gamma": float(flow_window[0]),
                "gamma_max": gamma_max,
                "n_score_sites_requested": int(n_score_sites),
                "n_score_sites": (
                    int(scores["n_score_sites"].iloc[0]) if len(scores) else 0
                ),
                "g0_definition": G0_DEFINITION,
                "gamma_c_definition": GAMMA_C_DEFINITION,
                "edit_applied": "False",
                "purpose": (
                    "empirical F_G: the CDF of the site-score MAXIMUM over "
                    "competing sites in UNEDITED glasses. Use "
                    "codimension.stats.collapse.measure_FG(score_col='g0'); the extreme-value "
                    "sample is the per-parent block maximum."
                ),
                "extra_shears_per_parent": "0",
            },
        )
        write_controllability_report(
            df,
            root / "results" / "reports" / "controllability_map.md",
            n_boot=n_boot,
            scale_note=(
                f"Run: n={n}, n_parents={n_parents}, n_tiles={n_tiles}, "
                f"T_prep={T_prep}, dose={d}, ref_gamma={float(flow_window[0])}."
            ),
        )
    # Attached after the writes: pandas would otherwise try to serialise the
    # nested frame into the parquet schema metadata and warn.
    df.attrs["incumbent_scores"] = scores
    return df
