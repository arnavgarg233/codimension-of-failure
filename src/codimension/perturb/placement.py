"""Placement pilot: an oracle ceiling, a within-parent noise floor, and a
placement-error endpoint.

This module needs no trained predictor field and it is a *pre-field apparatus
control*: it measures
the two denominators the confirmatory intervention leg is denominated in, and it
bounds from above what any placement rule could achieve.

Arms
----
``null``
    No placed edit. The pipeline is fully deterministic (see
    :data:`PIPELINE_IS_DETERMINISTIC`), so identical re-runs are bitwise
    identical and would report a within-parent spread of exactly zero. The null
    arm therefore applies a *physically meaningless* global jitter of RMS
    :data:`NULL_JITTER` (1e-8 diameters) with a different seed per replicate.
    See :data:`NULL_JITTER` for the justification.
``oracle``
    The edit centred on the band location actually measured in the unedited
    reference shear of the *same* parent. This uses information from the future
    and is flagged as such in every row (``is_oracle``,
    ``uses_future_information``). It is a ceiling, never a candidate rule.
``targeted_proxy``
    The edit centred on the peak of the coarse-grained SELECTOR field --
    by default :data:`DEFAULT_SELECTOR`, the trace of the harmonic propensity
    tensor of :mod:`codimension.instruments.thermal`. Purely static and computed from the
    undeformed inherent structure only: no mechanical and no future
    information. The selector is a parameter (:data:`SELECTORS`) and is
    recorded on every output row, so a table can never be ambiguous about which
    pointer produced it.
``displaced``
    The *identical* edit (same operator, same seed, same amplitude, same target
    displacement norm) translated by half the reference band period along the
    reference band normal, i.e. onto the anti-band. Matched in injected energy,
    pressure, modulus and magnitude by construction rather than by regression.
    It reads the band *normal* from the reference run, so it too is flagged as
    using future information; that is legitimate for a control arm.
``matched_random``
    The same magnitude at a uniformly random location. Retained as a sixth arm
    even though ``displaced`` is a stronger single control, because (i) the
    frozen primary endpoint is stated against an energy-matched *random* edit,
    so dropping it would leave the registered contrast uninformed, and (ii)
    ``displaced`` is one specific location whose local structure is not
    controlled -- it can land on a soft spot by accident -- whereas the random
    arm marginalises over placement.
``low_score``
    The same magnitude at the *minimum* of the same static selector field.

Everything is deterministic given ``seed0``.

SITE SELECTION
--------------
``softness_proxy`` was the original pointer and is retained under its own name
as a BASELINE, not as the selector: its measured Spearman against early plastic
activity is +0.073, against +0.345 for ``tr Pi`` from
:func:`codimension.instruments.thermal.thermal_labels` on the same glass and target, a 4.7x
difference. The last pilot's targeted arm landed at chance because the pointer
was noise. Every row records the selector in use, both selectors' chosen sites,
and their rank correlation, so the two can be compared inside one table.
"""

from __future__ import annotations

import concurrent.futures as cf
import math
import pathlib
import time
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

from codimension.engine.kernels import energy_forces_stress, le_fold, minimum_image, neighbor_pairs
from codimension.engine.minimize import fire_minimize
from codimension.engine.model import C2, C4, NONADDITIVITY
from codimension.engine.prepare import prepare_parent
from codimension.engine.shear import aqs_shear, shear_modulus
from codimension.harness.config import SPEC_DIR, load_config, spec_path
from codimension.harness.registry import write_table
from codimension.instruments.descriptors import DescriptorConfig, compute_descriptors, descriptor_names
from codimension.instruments.phenotype import OBSERVABLES, SIGNS, band_axis
from codimension.instruments.phenotype import (
    accumulated_flow_displacement,
    failure_observables,
    flow_window_steps,
    require_flow_window_reference,
)
from codimension.instruments.thermal import PropensityConfig, thermal_labels
from codimension.perturb.edits import R_PERT_DEFAULT, o_shell, stratified_sites

__all__ = [
    "AMPLITUDE_SOLVE_RTOL",
    "ARMS",
    "ARM_USES_FUTURE_INFORMATION",
    "BASELINE_SELECTOR",
    "BASIN_TOL",
    "CROSSED_ENERGY_FACTOR",
    "DEFAULT_DOSE",
    "EVENT_TOP_FRACTION",
    "IGNITION_CALIBRATION_RULE",
    "IGNITION_COLUMNS",
    "IGNITION_ELASTIC_WINDOW",
    "IGNITION_K_GRID",
    "IGNITION_MAGNITUDE_K",
    "IGNITION_PR_GRID",
    "IGNITION_SPANNING_PR",
    "IGNITION_SPEC_NAME",
    "IGNITION_THRESHOLDS_ARE_PROVISIONAL",
    "MATCHED_ARMS",
    "MATCHED_ARMS_BY_MATCHING",
    "MATCHED_ARM_SITE",
    "MATCHED_TARGET_ARM",
    "MATCHINGS",
    "MATCHING_QUANTITY",
    "DEFAULT_SELECTOR",
    "MEASURED_SELECTOR_SPEARMAN",
    "NULL_JITTER",
    "ORACLE_ARMS",
    "PIPELINE_IS_DETERMINISTIC",
    "PAIRED_CONTRASTS",
    "PLACED_ARMS",
    "POWER_Z_SUM",
    "PROXY_TERMS",
    "R_CG",
    "REFERENCE_ARM",
    "SELECTORS",
    "SELECTOR_COLUMNS",
    "SELECTOR_DESCRIPTION",
    "SELECTOR_IS_DIRECTIONAL",
    "SELECTOR_SOURCE",
    "SIGMA_WITHIN_FLOOR_REL",
    "accumulated_flow_field",
    "affine_offset",
    "apply_matched_shell_edit",
    "apply_null_jitter",
    "band_phase",
    "between_parent_sd",
    "calibrate_ignition_thresholds",
    "chance_ignition_distance",
    "chance_placement_error",
    "coarse_grain",
    "dipole_invariants",
    "edit_reference_state",
    "edit_response",
    "edit_seed",
    "edit_target_norm",
    "elastic_dipole_tensor",
    "fit_ignition_thresholds",
    "ignition_distance_curve",
    "ignition_report",
    "load_ignition_thresholds",
    "matched_target",
    "parent_frame_shift",
    "parent_seed",
    "periodic_centroid",
    "periodic_distance",
    "placement_error",
    "run_matched_perturbation",
    "run_placement_pilot",
    "selector_field",
    "selector_provenance",
    "selector_report",
    "selector_sites",
    "sigma_within",
    "sigma_within_usable",
    "softness_proxy",
    "solve_edit_amplitude",
    "step_event_series",
    "summarize_matched_perturbation",
    "summarize_placement_pilot",
    "verify_dipole_matched",
    "verify_energy_matched",
    "verify_magnitude_matched",
    "virial_stress_tensor",
    "write_placement_summary",
]


# --------------------------------------------------------------------------- #
# Frozen-for-this-pilot constants
# --------------------------------------------------------------------------- #

#: The parent -> phenotype pipeline (``prepare_parent`` -> ``aqs_shear`` ->
#: ``failure_observables``) contains no stochastic element downstream of the
#: preparation seed: FIRE is a deterministic descent and AQS takes no seed. Two
#: runs of the same parent are bitwise identical. There is therefore no
#: "shear-protocol seed" to vary, and the null arm cannot be built from re-runs.
PIPELINE_IS_DETERMINISTIC = True

#: RMS per-particle displacement of the null-arm jitter, in diameter units.
#:
#: Justification for 1e-8: (i) it is nine orders of magnitude below the
#: nearest-neighbour distance and ~seven below the smallest cage rattle at any
#: temperature this model is prepared at, so it moves no particle out of its
#: basin -- re-minimisation returns ``u_inherent`` to within ~1e-13 per
#: particle, i.e. float64 round-off on an O(1) energy; (ii) it is therefore
#: physically meaningless *by construction*, which is exactly what a null edit
#: must be; and (iii) because athermal quasistatic plasticity is chaotic, it
#: still decorrelates the avalanche sequence, so the resulting spread is the
#: apparatus' own irreducible within-parent noise floor rather than a response
#: to a perturbation. The COM of the jitter is removed so no net translation is
#: injected.
NULL_JITTER = 1.0e-8

#: Deliberately supra-primary pilot dose (RMS displacement per affected
#: particle, in diameter units). This is a pilot maximising signal, not the
#: confirmatory dose.
#:
#: 0.70 rather than something smaller because the edit has a sharp reversibility
#: threshold that was measured, not guessed. Applying the matched shell edit at
#: four different sites on freshly prepared T_prep = 0.07 parents and
#: re-minimising:
#:
#:     dose   |du_inherent| per particle, N = 256        N = 1024
#:     0.20   3e-16  8e-17  4e-16  2e-16                 1e-16 ... 5e-16
#:     0.30   6e-17  5e-16  3e-16  6e-17                 1e-16 ... 7e-16
#:     0.50   5e-03  1e-05  3e-03  5e-03                 4e-04 ... 1e-03
#:     0.70   2e-02  1e-02  5e-03  6e-03                 9e-04 ... 3e-03
#:
#: At or below 0.30 FIRE returns the configuration to the *same* inherent
#: structure at every site, so the whole downstream trajectory is unchanged and
#: no arm can differ from any other: such a dose measures reversibility, not
#: placement. 0.50 is the first dose that reliably escapes the basin and 0.70 is
#: comfortably clear of the threshold at both system sizes while the response is
#: still growing (it saturates near ~1.0), so a lower confirmatory dose remains
#: available. ``basin_changed`` is recorded per row so this can never go
#: unnoticed again.
DEFAULT_DOSE = 0.70

#: Coarse-graining radius for both the oracle mobility field and the static
#: proxy. Set equal to the edit radius so that each score is averaged over
#: exactly the region the edit acts on.
R_CG = R_PERT_DEFAULT

FLOW_WINDOW = (0.15, 0.20)
BAND_MIN_SNR = 3.0

#: An edit that leaves the inherent-structure energy per particle unchanged to
#: within this tolerance was elastically reversible: FIRE returned it to the same
#: basin, so no arm can possibly move the phenotype. Recorded per row because a
#: pilot that finds every edit reversible has diagnosed the DOSE, not placement.
BASIN_TOL = 1.0e-10

#: Paired contrasts reported with their across-parent spread and the parent count
#: they would need. The first is the project's registered primary contrast; the
#: second is the strongest available control pair, being the identical edit in
#: the right and the wrong place.
PAIRED_CONTRASTS = (
    ("targeted_proxy", "matched_random"),
    ("oracle", "displaced"),
    ("oracle", "matched_random"),
    ("targeted_proxy", "low_score"),
)

#: Two-sided paired t-test, alpha = 0.05, 80% power: n ~ ((z_{1-a/2}+z_{1-b}) *
#: sd / delta)^2 = (2.802 sd / delta)^2. Normal approximation, so it is a floor
#: on the required n, not an exact number; adequate for sizing a design.
POWER_Z_SUM = 2.802

#: sigma_within is unusable as a denominator if it is smaller than this fraction
#: of the observable's own between-parent spread: at that point it is float64
#: round-off on a deterministic trajectory rather than a noise floor, and
#: dividing by it manufactures effect sizes of order 1e7.
SIGMA_WITHIN_FLOOR_REL = 1.0e-6

REFERENCE_ARM = "reference"
ARMS = (
    "null",
    "oracle",
    "targeted_proxy",
    "displaced",
    "matched_random",
    "low_score",
)
#: Arms that receive a placed edit of identical magnitude. ``null`` is excluded
#: (it has no placed edit) and ``reference`` is excluded (it has no edit).
PLACED_ARMS = ("oracle", "targeted_proxy", "displaced", "matched_random", "low_score")
ORACLE_ARMS = ("oracle",)

#: Arms whose *placement* is derived from a mechanical measurement of the same
#: parent's future. Both are control arms; neither is a candidate rule.
ARM_USES_FUTURE_INFORMATION = {
    REFERENCE_ARM: False,
    "null": False,
    "oracle": True,
    "targeted_proxy": False,
    "displaced": True,
    "matched_random": False,
    "low_score": False,
}

#: Declared static softness proxy: fixed descriptor columns with fixed
#: signs and unit weights, z-scored within the configuration. Nothing is fitted,
#: so there is no path by which an outcome can leak into the placement.
#:
#: ``neighbor_distance_mean`` is the mean neighbour separation in units of the
#: non-additive pair diameter: a loose cage is a soft cage. ``neighbor_count``
#: is the local coordination: under-coordinated particles are soft.  ``psi_6``
#: is the hexagonal bond-orientational order: locally ordered neighbourhoods are
#: stiff. All three are standard ingredients of free-volume / local-softness
#: order parameters and all three are functions of the undeformed inherent
#: structure alone.
PROXY_TERMS = (
    ("neighbor_distance_mean", +1.0),
    ("neighbor_count", -1.0),
    ("psi_6", -1.0),
)

#: Available site-selection scores. All three are functions of the undeformed
#: inherent structure alone; none is fitted to any outcome.
#:
#: ``propensity_trace``
#:     ``tr Pi_i`` from :func:`codimension.instruments.thermal.thermal_labels` -- the caging /
#:     softness MAGNITUDE, orientation-blind. The default selector.
#: ``propensity_xy``
#:     ``Pi_i^{xy}`` from the same tensor -- the DIRECTIONAL selector. It is
#:     the only component that distinguishes ``+xy`` from ``-xy`` loading,
#:     since the two extension axes of simple shear are orthogonal and their
#:     projections differ by exactly ``2 Pi_i^{xy}``. Under the ``mx`` element
#:     of :data:`codimension.stats.ensemble.ORIENTATIONS`, which reverses the sign of the
#:     shear, the trace is unchanged and this component changes sign.
#: ``softness_proxy``
#:     The declared fixed-weight static descriptor score of
#:     :func:`softness_proxy`. Retained as the BASELINE the others are compared
#:     against, never deleted.
SELECTORS = ("propensity_trace", "propensity_xy", "softness_proxy")

#: The scalar selector: the caging softness magnitude.
DEFAULT_SELECTOR = "propensity_trace"

#: The pointer the previous pilot used. Kept computable, and computed on every
#: parent alongside whichever selector is in use, so one table carries both.
BASELINE_SELECTOR = "softness_proxy"

SELECTOR_IS_DIRECTIONAL = {
    "propensity_trace": False,
    "propensity_xy": True,
    "softness_proxy": False,
}

SELECTOR_SOURCE = {
    "propensity_trace": "codimension.instruments.thermal.thermal_labels['propensity_trace']",
    "propensity_xy": "codimension.instruments.thermal.thermal_labels['propensity_xy']",
    "softness_proxy": "codimension.perturb.placement.softness_proxy",
}

SELECTOR_DESCRIPTION = {
    "propensity_trace": (
        "trace of the harmonic caging / directional-softness tensor; the "
        "orientation-blind caging softness magnitude"
    ),
    "propensity_xy": (
        "xy component of the same tensor; signed, and the only part that "
        "distinguishes the two signs of xy loading"
    ),
    "softness_proxy": (
        "fixed-weight static descriptor score (neighbour spacing, "
        "coordination, psi_6); the pre-existing baseline pointer"
    ),
}

#: Measured Spearman of each selector against early plastic activity on the
#: same glass and the same target. Recorded here so the reason for the default
#: is a number in the source rather than a memory. `propensity_xy` is signed
#: and directional, so a single scalar rank correlation against an unsigned
#: activity field is not the right figure of merit for it and is not quoted.
MEASURED_SELECTOR_SPEARMAN = {
    "softness_proxy": 0.073,
    "propensity_trace": 0.345,
}

#: Columns stamped onto EVERY row, reference and edited alike, so no row can be
#: read without knowing which pointer produced its placement.
SELECTOR_COLUMNS = (
    "selector",
    "selector_is_directional",
    "selector_source",
    "selector_site_index",
    "low_score_site_index",
    "selector_score_max",
    "selector_score_min",
    "baseline_selector",
    "baseline_site_index",
    "baseline_low_site_index",
    "selector_vs_baseline_spearman",
    "selector_changes_site",
)

_SEED_MODULUS = 2**63 - 1
_TWO_PI = 2.0 * math.pi


# --------------------------------------------------------------------------- #
# Matched-perturbation constants (Part 1: the arms are not energy-matched)
# --------------------------------------------------------------------------- #

#: The three invariants an edit can be matched on across arms.
#:
#: ``displacement_norm``
#:     The EXISTING matching: every arm injects the same total displacement norm
#:     ``sqrt(sum_i |dr_i|^2)`` (:func:`edit_target_norm`). Exact by
#:     construction, and kept.
#: ``inherent_energy``
#:     Every arm deposits the same ``du_inherent``, the per-particle change in
#:     inherent-structure energy after re-minimisation. Solved per site by
#:     bisecting the edit amplitude.
#: ``dipole``
#:     Every arm induces the same far-field ELASTIC DIPOLE. Two edits of equal
#:     dipole are indistinguishable to the rest of the solid at long range, so
#:     this is the honest definition of "the same perturbation".
#:
#: WHY ALL THREE, RATHER THAN A BEST ONE. Norm matching is what the pilot did,
#: and it NECESSARILY mismatches energy in the direction that tracks stiffness:
#: the same displacement at a stiffer site costs more energy (U ~ k x^2 / 2), so
#: the stiff arm receives more energy than the soft arm by construction. That is
#: intrinsic, not a bug, which is precisely why the fix is to report the same
#: contrast under three different invariants rather than to pick one.
MATCHINGS = ("displacement_norm", "inherent_energy", "dipole")

#: The row column each matching drives to a common value.
MATCHING_QUANTITY = {
    "displacement_norm": "total_disp_norm",
    "inherent_energy": "du_inherent",
    "dipole": "dipole_frobenius",
}

#: Arms of the matched-perturbation campaign. ``stiff`` and ``soft`` are the
#: MINIMUM and MAXIMUM of the same selector field that the placement pilot calls
#: ``low_score`` and ``targeted_proxy``; the names here say what they are rather
#: than how they rank, because the finding is that the stiff site is the one that
#: captures the band. ``crossed_soft_2x`` is the decisive arm: the SOFT site at
#: :data:`CROSSED_ENERGY_FACTOR` times the stiff site's matched quantity. If the
#: soft site still fails to capture the band on DOUBLE the energy, the energy
#: confound is dead as an explanation.
MATCHED_ARMS = ("stiff", "soft", "displaced", "crossed_soft_2x")

#: Which selector site each matched arm sits on.
MATCHED_ARM_SITE = {
    "stiff": "low",
    "soft": "high",
    "displaced": "displaced",
    "crossed_soft_2x": "high",
}

#: The crossed arm exists only where "twice as much" is meaningful, i.e. for the
#: two solved matchings. Under displacement-norm matching there is nothing to
#: solve, so the campaign runs three arms there and four elsewhere.
MATCHED_ARMS_BY_MATCHING = {
    "displacement_norm": ("stiff", "soft", "displaced"),
    "inherent_energy": ("stiff", "soft", "displaced", "crossed_soft_2x"),
    "dipole": ("stiff", "soft", "displaced", "crossed_soft_2x"),
}

#: Overdose factor of the crossed arm.
CROSSED_ENERGY_FACTOR = 2.0

#: The per-parent matching TARGET is whatever the norm-matched STIFF arm
#: achieves. Two reasons, both conservative against the headline: (i) the stiff
#: arm is the one the claim rests on, so leaving it untouched and rescaling the
#: soft arm means the correction can only ever help the soft arm; (ii) the soft
#: arm is currently UNDER-energised by 29%, so matching moves it UP, and the
#: crossed arm moves it up again by another factor of two.
MATCHED_TARGET_ARM = "stiff"

#: Relative tolerance the amplitude solve must reach on its matched quantity.
AMPLITUDE_SOLVE_RTOL = 1.0e-3
AMPLITUDE_SOLVE_MAX_ITER = 60
AMPLITUDE_BRACKET_MAX_EXPANSIONS = 14
#: Multiplicative bounds on the solved amplitude relative to the nominal dose.
AMPLITUDE_SCALE_MIN = 1.0e-3
AMPLITUDE_SCALE_MAX = 1.0e3
#: Bisection stops when the bracket has collapsed to this relative width in
#: log-amplitude. Reaching it WITHOUT reaching the target is the signature of a
#: discontinuity in the matched quantity -- an inherent-structure basin hop --
#: and is recorded as a FAILURE, never papered over with the nearest amplitude.
AMPLITUDE_BRACKET_MIN_LOG_WIDTH = 1.0e-12


# --------------------------------------------------------------------------- #
# Ignition-detector constants (Part 2: first event vs runaway event)
# --------------------------------------------------------------------------- #

#: Fraction of particles defining the "top decile" whose periodic centroid
#: locates an event.
EVENT_TOP_FRACTION = 0.1

#: Strain window used to set each run's OWN elastic scale, the median per-step
#: nonaffine displacement norm of steps that are still elastic. Every event
#: magnitude is reported relative to it, so a threshold is a dimensionless
#: multiple of the run's own elastic background and transfers between runs of
#: different size, dose and annealing depth without recalibration.
IGNITION_ELASTIC_WINDOW = (0.0, 0.02)

#: PROVISIONAL, and marked so. These MUST be overwritten by
#: :func:`calibrate_ignition_thresholds` from the UNEDITED reference runs of the
#: campaign before any edited arm is read, exactly as
#: :data:`codimension.harness.anchors.ANCHOR_TEMPERATURES` must be overwritten from the
#: feasibility bench. :func:`load_ignition_thresholds` is the fail-closed reader
#: and raises when the calibration is absent.
#:
#: These particular numbers are MEASURED rather than guessed, but on the wrong
#: system: three N = 256, T_prep = 0.10 glasses sheared at the production
#: protocol (``dgamma = 1e-4``, ``gamma_max = 0.20``) gave a pooled elastic-window
#: q99 of 2.37 and a pooled flow-window median participation ratio of 0.353. The
#: production system is N = 1024 at T_prep = 0.07 and is more localised, so both
#: will move; the campaign recalibrates on its own references.
IGNITION_MAGNITUDE_K = 2.37
IGNITION_SPANNING_PR = 0.353
IGNITION_THRESHOLDS_ARE_PROVISIONAL = True

#: The calibration RULE is frozen here even though its two numbers are not. Both
#: are pooled statistics of the unedited reference runs only.
IGNITION_CALIBRATION_RULE = {
    "magnitude_k": (
        "pooled quantile IGNITION_CALIBRATION_QUANTILE of the normalised "
        "per-step event magnitude over IGNITION_ELASTIC_WINDOW, across the "
        "UNEDITED reference runs only"
    ),
    "spanning_pr": (
        "pooled median per-step participation ratio over the post-yield flow "
        "window, across the UNEDITED reference runs only; an event is "
        "system-spanning when it is at least as delocalised as a typical "
        "flow-regime event"
    ),
}
IGNITION_CALIBRATION_QUANTILE = 0.99

#: Where the frozen thresholds live: a file name inside the packaged spec set
#: (:data:`codimension.harness.config.SPEC_DIR`).
IGNITION_SPEC_NAME = "ignition.yaml"

#: The threshold grids the FULL CURVE is reported over. The prediction under
#: test is an ORDERING of two arms, which is threshold-invariant if it is real,
#: so a single number is not enough evidence and is not reported alone.
IGNITION_K_GRID = (2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0)
IGNITION_PR_GRID = (0.02, 0.04, 0.06, 0.10, 0.15, 0.20, 0.30)

#: Flat columns the ignition detector contributes to a row.
IGNITION_COLUMNS = (
    "ignition_available",
    "ignition_elastic_scale",
    "ignition_found",
    "ignition_step",
    "ignition_strain",
    "ignition_x",
    "ignition_y",
    "ignition_magnitude_norm",
    "ignition_participation",
    "ignition_distance",
    "runaway_found",
    "runaway_step",
    "runaway_strain",
    "runaway_x",
    "runaway_y",
    "runaway_magnitude_norm",
    "runaway_participation",
    "runaway_distance",
)


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #


def _as_positions(pos: Any) -> np.ndarray:
    p = np.asarray(pos, dtype=np.float64)
    if p.ndim != 2 or p.shape[1:] != (2,) or p.shape[0] == 0:
        raise ValueError("pos must have shape (N, 2) with N > 0")
    return p


def _displacement(pos_before, pos_after, L: float, gamma: float = 0.0) -> np.ndarray:
    """Minimum-image displacement between two wrapped configurations."""
    a = _as_positions(pos_before)
    b = _as_positions(pos_after)
    dx, dy = minimum_image(b[:, 0] - a[:, 0], b[:, 1] - a[:, 1], float(L), float(gamma))
    return np.column_stack((dx, dy))


def coarse_grain(
    field, pos, L: float, *, gamma: float = 0.0, radius: float = R_CG, block: int = 256
) -> np.ndarray:
    """Average ``field`` over all particles within ``radius`` (self included).

    Uses the same Lees-Edwards minimum image as the engine, in bounded row
    blocks so the largest temporary is ``block x N``.
    """
    f = np.asarray(field, dtype=np.float64).reshape(-1)
    p = _as_positions(pos)
    if f.shape != (len(p),):
        raise ValueError("field must have shape (N,)")
    r2 = float(radius) ** 2
    if not math.isfinite(r2) or r2 <= 0.0:
        raise ValueError("radius must be positive and finite")
    out = np.empty(len(p), dtype=np.float64)
    for start in range(0, len(p), int(block)):
        stop = min(len(p), start + int(block))
        dx = p[start:stop, None, 0] - p[None, :, 0]
        dy = p[start:stop, None, 1] - p[None, :, 1]
        dx, dy = minimum_image(dx, dy, float(L), float(gamma))
        mask = (dx * dx + dy * dy) < r2
        count = mask.sum(axis=1).astype(np.float64)
        summed = mask.astype(np.float64) @ f
        out[start:stop] = np.where(
            count > 0.0, summed / np.maximum(count, 1.0), f[start:stop]
        )
    return out


def affine_offset(center, nhat, period: float, gamma: float) -> float:
    """Offset along ``nhat`` of the affine image at strain ``gamma`` of a point
    given in the undeformed parent frame.

    The stripe families of :func:`codimension.instruments.phenotype.band_axis` are reciprocal
    directions of the *sheared* cell, so a parent-frame edit centre has to be
    advected by ``x -> x + gamma y`` before it can be compared with a band
    position measured after shear. The result is independent of which periodic
    image of ``center`` is supplied, because the plane wave of a cell-periodic
    ``k`` is invariant under both cell vectors.
    """
    c = np.asarray(center, dtype=np.float64).reshape(-1)
    if c.shape != (2,):
        raise ValueError("center must be a length-2 coordinate")
    n = np.asarray(nhat, dtype=np.float64).reshape(-1)
    if n.shape != (2,):
        raise ValueError("nhat must be a length-2 vector")
    p = float(period)
    if not math.isfinite(p) or p <= 0.0:
        return float("nan")
    deformed = np.array([c[0] + float(gamma) * c[1], c[1]], dtype=np.float64)
    return float(np.mod(float(deformed @ n), p))


def parent_frame_shift(nhat, period: float, gamma: float, *, fraction: float = 0.5):
    """Parent-frame translation whose affine image shifts the band offset by
    ``fraction * period`` along ``nhat``.

    For the fundamental stripe family (``period == L``) and ``fraction == 0.5``
    this is exactly a half-box translation along the band normal. For a
    higher-order family it is half *that family's* period, which is the correct
    generalisation: a translation by a full period would land back on the band.
    """
    n = np.asarray(nhat, dtype=np.float64).reshape(-1)
    p = float(period)
    if n.shape != (2,) or not math.isfinite(p) or p <= 0.0:
        raise ValueError("nhat must be length-2 and period positive finite")
    s = float(fraction) * p * n
    # Inverse of the affine map [[1, gamma], [0, 1]].
    return np.array([s[0] - float(gamma) * s[1], s[1]], dtype=np.float64)


# --------------------------------------------------------------------------- #
# Band position and placement error
# --------------------------------------------------------------------------- #


def band_phase(
    d,
    pos,
    L: float,
    gamma: float = 0.0,
    *,
    nhat=None,
    period: float | None = None,
    min_snr: float = BAND_MIN_SNR,
):
    """Return ``(nhat, period, offset, snr)`` for a mobility field.

    ``codimension.instruments.phenotype.band_axis`` ranks the low-index stripe families of the cell
    by the mobility-weighted first-harmonic amplitude ``|sum w exp(i k.r)|`` and
    then discards ``arg`` of that sum. That argument is precisely the band's
    *position* along the normal, so this function reuses ``band_axis`` for the
    family ranking and recovers the phase:

        offset = (period / 2 pi) * atan2(im, re)   in [0, period)

    which is the mobility-weighted circular mean of the projection onto
    ``nhat``, i.e. the crest of the first harmonic. It is translation
    equivariant on the torus and defined for a band split by the periodic
    boundary.

    Pass ``nhat`` and ``period`` to evaluate a *given* family instead of the
    best-ranked one; that is required to compare a band offset measured in one
    run against an offset intended in another run's family.
    """
    d = np.asarray(d, dtype=np.float64).reshape(-1)
    p = _as_positions(pos)
    if d.shape != (len(p),):
        raise ValueError("d must have shape (N,)")
    w = d * d
    tot = float(w.sum())
    sq = float((w * w).sum())
    if not np.isfinite(tot) or tot <= 0.0 or sq <= 0.0:
        return np.array([0.0, 1.0]), float(L), float("nan"), float("nan")

    if nhat is None or period is None:
        nhat, period, _ = band_axis(d, p, float(L), float(gamma), min_snr=min_snr)
    n = np.asarray(nhat, dtype=np.float64).reshape(-1)
    per = float(period)
    if n.shape != (2,) or not math.isfinite(per) or per <= 0.0:
        raise ValueError("nhat must be length-2 and period positive finite")

    phase = (_TWO_PI / per) * (p @ n)
    re = float(np.sum(w * np.cos(phase)))
    im = float(np.sum(w * np.sin(phase)))
    amp = float(np.hypot(re, im)) / tot
    snr = float(amp * math.sqrt(tot * tot / sq))
    offset = float(np.mod((per / _TWO_PI) * math.atan2(im, re), per))
    return n, per, offset, snr


def placement_error(target_offset: float, measured_offset: float, period: float) -> float:
    """Signed periodic distance ``measured - target`` wrapped into
    ``[-period/2, period/2]``."""
    p = float(period)
    t = float(target_offset)
    m = float(measured_offset)
    if not math.isfinite(p) or p <= 0.0 or not math.isfinite(t) or not math.isfinite(m):
        return float("nan")
    return float(((m - t + 0.5 * p) % p) - 0.5 * p)


def chance_placement_error(
    periods: Iterable[float], *, n_draws: int = 20_000, seed: int = 0
) -> dict:
    """Monte-Carlo chance level for :func:`placement_error`.

    Draws intended and measured offsets independently and uniformly on each
    supplied period and reports the mean absolute and RMS wrapped error. For a
    uniform band position the analytic mean absolute error is ``period / 4``;
    this computes it rather than asserting it, using the periods actually
    observed in the pilot.
    """
    p = np.asarray(list(periods), dtype=np.float64).reshape(-1)
    p = p[np.isfinite(p) & (p > 0.0)]
    if p.size == 0:
        return {
            "n_periods": 0,
            "mean_period": float("nan"),
            "mean_abs": float("nan"),
            "rms": float("nan"),
            "analytic_mean_abs": float("nan"),
        }
    rng = np.random.default_rng(int(seed) % _SEED_MODULUS)
    draws = int(n_draws)
    target = rng.random((draws, p.size)) * p
    measured = rng.random((draws, p.size)) * p
    err = ((measured - target + 0.5 * p) % p) - 0.5 * p
    return {
        "n_periods": int(p.size),
        "mean_period": float(p.mean()),
        "mean_abs": float(np.abs(err).mean()),
        "rms": float(np.sqrt((err * err).mean())),
        "analytic_mean_abs": float(p.mean() / 4.0),
    }


# --------------------------------------------------------------------------- #
# Fields
# --------------------------------------------------------------------------- #


def accumulated_flow_field(aqs: dict, *, flow_window=FLOW_WINDOW, L=None):
    """Accumulated post-yield nonaffine displacement over the flow window.

    The *accumulated* flow-window field, not the single max-drop event field,
    carries the annealing signal in this system, so the band location is
    extracted from it. It is paired with ``positions_final`` and the final
    strain, which for the default window ``(0.15, 0.20)`` at
    ``gamma_max = 0.20`` is exactly the end of the window.

    ONE DEFINITION, SHARED WITH THE PHENOTYPE. This is
    :func:`codimension.instruments.phenotype.accumulated_flow_displacement` (the TRUE NET nonaffine
    displacement over the window, ``|r_i(g_hi) - A(g_hi - g_lo) r_i(g_lo)|``)
    and nothing else; the reason it is that quantity is documented there. The
    band OFFSET this pilot measures and the band WIDTH the phenotype scores must
    come off the same array, so this function no longer computes its own
    accumulator. It previously summed the per-step MAGNITUDES (a nonaffine path
    length), which is retained under the distinct name
    :func:`codimension.instruments.phenotype.nonaffine_path_length` as an ACTIVITY diagnostic and
    is not a second version of this field. The two fields correlate only
    0.77-0.87, so the offset and the width used to describe different objects.

    FAIL-CLOSED ON THE WINDOW, and only here. The net field is defined on
    ``[gamma_at_ref, gamma[-1]]``, so the run must have been sheared with
    ``aqs_shear(..., ref_gamma=flow_window[0])``, which
    :func:`_shear_and_phenotype` does, from the same ``flow_window`` argument. If
    a window that DOES contain flow steps meets a run that kept no matching
    reference, this raises
    (:func:`codimension.instruments.phenotype.require_flow_window_reference`) rather than dropping
    through to the event-field fallback: this pilot's endpoint is a band OFFSET,
    and an offset silently measured on a different field is a wrong number rather
    than a missing one. `failure_observables` deliberately degrades to NaN in the
    same situation, because `ensemble` and `anchors` shear without ``ref_gamma``
    and must not die on it.

    Falls back to the max-drop event field only when the window is too short to
    contain two flow-window steps (tiny test runs); the source is returned so
    every row records which field its band came from.
    """
    if flow_window_steps(aqs, flow_window).size >= 2:
        require_flow_window_reference(aqs, flow_window)
        acc, pos, gamma_field = accumulated_flow_displacement(
            aqs, flow_window=flow_window, L=L
        )
        if acc is not None:
            return acc, pos, gamma_field, "accumulated_flow_window"
    acc = np.asarray(aqs["nonaffine_at_max_drop"], dtype=np.float64)
    pos = np.asarray(aqs["positions_at_max_drop"], dtype=np.float64)
    return acc, pos, float(aqs["gamma_at_max_drop"]), "max_drop_event"


def softness_proxy(pos, diam, L: float, *, gamma: float = 0.0) -> np.ndarray:
    """Declared static local-softness score; higher means softer.

    NOW A BASELINE, NOT THE SELECTOR. Its measured Spearman against early
    plastic activity is +0.073 against +0.345 for ``tr Pi`` (see
    :data:`MEASURED_SELECTOR_SPEARMAN`), so it is retained under its own name
    to be compared against in one table -- see :func:`selector_report` -- and
    is no longer what chooses where the targeted edit goes.

    Leakage-safe by construction: the only inputs are the undeformed snapshot
    ``(pos, diam, L)``, the weights in :data:`PROXY_TERMS` are fixed constants,
    and nothing is fitted to any outcome.
    """
    config = DescriptorConfig()
    names = descriptor_names(config)
    values = compute_descriptors(pos, diam, float(L), config, float(gamma))
    score = np.zeros(values.shape[0], dtype=np.float64)
    for name, weight in PROXY_TERMS:
        if name not in names:
            raise KeyError(f"descriptor {name!r} is not in the descriptor inventory")
        column = values[:, names.index(name)]
        sd = float(column.std())
        if not np.isfinite(sd) or sd <= 0.0:
            continue
        score += float(weight) * (column - float(column.mean())) / sd
    return score


# --------------------------------------------------------------------------- #
# Site selection
# --------------------------------------------------------------------------- #


def _check_selector(selector: str) -> str:
    name = str(selector)
    if name not in SELECTORS:
        raise ValueError(f"unknown selector {name!r}; expected one of {SELECTORS}")
    return name


def selector_field(
    pos,
    diam,
    L: float,
    *,
    selector: str = DEFAULT_SELECTOR,
    propensity_config: PropensityConfig | None = None,
) -> np.ndarray:
    """Per-particle site-selection score; higher means "place the edit here".

    Every selector in :data:`SELECTORS` is a function of the undeformed
    ``(pos, diam, L)`` and of frozen definition constants only, so switching
    selector cannot introduce leakage. The two tensor selectors come from
    :func:`codimension.instruments.thermal.thermal_labels`, which requires an inherent structure
    and raises :class:`codimension.instruments.thermal.NotAnInherentStructure` if it is not given
    one; that is deliberate, since the pseudo-inverse of the Hessian has no
    cage interpretation at a saddle.
    """
    name = _check_selector(selector)
    if name == "softness_proxy":
        return np.asarray(softness_proxy(pos, diam, float(L)), dtype=np.float64)
    labels, _ = thermal_labels(pos, diam, float(L), propensity_config)
    return np.ascontiguousarray(labels[name], dtype=np.float64)


def selector_sites(
    pos,
    diam,
    L: float,
    *,
    selector: str = DEFAULT_SELECTOR,
    r_cg: float = R_CG,
    propensity_config: PropensityConfig | None = None,
) -> dict:
    """The raw and coarse-grained selector field and the sites it picks.

    Coarse-graining uses the same radius as the edit, so the score is averaged
    over exactly the region the edit acts on. ``high`` is the ``targeted_proxy``
    site and ``low`` is the ``low_score`` site, for whichever selector is in
    use; for the signed :data:`SELECTOR_IS_DIRECTIONAL` selector ``low`` is the
    site most compliant to the OPPOSITE sign of the loading rather than the
    least soft one, which is the correct generalisation of "the minimum of the
    current selector".
    """
    p = _as_positions(pos)
    score = selector_field(
        p, diam, L, selector=selector, propensity_config=propensity_config
    )
    score_cg = coarse_grain(score, p, float(L), gamma=0.0, radius=float(r_cg))
    high = int(np.argmax(score_cg))
    low = int(np.argmin(score_cg))
    name = _check_selector(selector)
    return {
        "selector": name,
        "is_directional": bool(SELECTOR_IS_DIRECTIONAL[name]),
        "source": SELECTOR_SOURCE[name],
        "score": score,
        "score_cg": score_cg,
        "high_index": high,
        "low_index": low,
        "high_center": p[high].copy(),
        "low_center": p[low].copy(),
        "score_max": float(score_cg[high]),
        "score_min": float(score_cg[low]),
    }


def _rank_correlation(a, b) -> float:
    x = np.asarray(a, dtype=np.float64).reshape(-1)
    y = np.asarray(b, dtype=np.float64).reshape(-1)
    if x.size < 3 or np.ptp(x) == 0.0 or np.ptp(y) == 0.0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def selector_report(
    pos,
    diam,
    L: float,
    *,
    selector: str = DEFAULT_SELECTOR,
    r_cg: float = R_CG,
    propensity_config: PropensityConfig | None = None,
) -> dict:
    """The selector in use, the baseline, and the row columns recording both.

    Returns the two site records plus ``columns``, the
    :data:`SELECTOR_COLUMNS` dict that is stamped onto every row of the pilot
    table. Computing the baseline on every parent is what lets one table answer
    "would the old pointer have chosen somewhere else?" without a second run.
    """
    sites = selector_sites(
        pos,
        diam,
        L,
        selector=selector,
        r_cg=r_cg,
        propensity_config=propensity_config,
    )
    baseline = (
        sites
        if sites["selector"] == BASELINE_SELECTOR
        else selector_sites(pos, diam, L, selector=BASELINE_SELECTOR, r_cg=r_cg)
    )
    columns = {
        "selector": sites["selector"],
        "selector_is_directional": bool(sites["is_directional"]),
        "selector_source": sites["source"],
        "selector_site_index": int(sites["high_index"]),
        "low_score_site_index": int(sites["low_index"]),
        "selector_score_max": float(sites["score_max"]),
        "selector_score_min": float(sites["score_min"]),
        "baseline_selector": str(BASELINE_SELECTOR),
        "baseline_site_index": int(baseline["high_index"]),
        "baseline_low_site_index": int(baseline["low_index"]),
        "selector_vs_baseline_spearman": _rank_correlation(
            sites["score_cg"], baseline["score_cg"]
        ),
        "selector_changes_site": bool(
            int(sites["high_index"]) != int(baseline["high_index"])
        ),
    }
    if set(columns) != set(SELECTOR_COLUMNS):
        raise RuntimeError(
            "selector row columns drifted from SELECTOR_COLUMNS; the recorded "
            "provenance of the pointer must stay exactly declared"
        )
    return {"sites": sites, "baseline": baseline, "columns": columns}


# --------------------------------------------------------------------------- #
# Magnitude-matched edits
# --------------------------------------------------------------------------- #


def edit_target_norm(delta: float, r_pert: float = R_PERT_DEFAULT, rho: float = 1.0) -> float:
    """Target total displacement norm ``sqrt(sum_i |dr_i|^2)`` for one edit.

    Set to ``delta * sqrt(rho * pi * r_pert^2)``: the nominal RMS displacement
    ``delta`` times the square root of the *expected* occupancy of the shell.
    Because the realised occupancy fluctuates with local density, matching the
    total norm rather than the per-particle amplitude is what keeps the injected
    elastic energy (which scales as ``sum |dr|^2`` at fixed stiffness) equal
    across arms. The realised per-particle RMS then varies slightly and is
    recorded per row.
    """
    d = float(delta)
    r = float(r_pert)
    if not math.isfinite(d) or d < 0.0:
        raise ValueError("delta must be finite and nonnegative")
    if not math.isfinite(r) or r <= 0.0:
        raise ValueError("r_pert must be positive and finite")
    return float(d * math.sqrt(float(rho) * math.pi * r * r))


def _provenance_from_displacement(
    *,
    operator: str,
    center,
    amplitude: float,
    displacement: np.ndarray,
    mask: np.ndarray,
    seed: int | None,
    r_pert: float | None,
    scale: float,
    nominal_norm: float,
) -> dict:
    sel = displacement[mask] if np.any(mask) else displacement[:0]
    rms = float(np.sqrt(np.mean(np.sum(sel * sel, axis=1)))) if len(sel) else 0.0
    com = float(np.linalg.norm(sel.mean(axis=0))) if len(sel) else 0.0
    c = np.asarray(center, dtype=np.float64).reshape(-1)
    return {
        "operator": operator,
        "center": [float(c[0]), float(c[1])],
        "amplitude": float(amplitude),
        "rms_displacement": rms,
        "com_shift": com,
        "seed": None if seed is None else int(seed),
        "n_affected": int(np.count_nonzero(mask)),
        "r_pert": None if r_pert is None else float(r_pert),
        "magnitude_scale": float(scale),
        "nominal_total_disp_norm": float(nominal_norm),
        "total_disp_norm": float(np.sqrt(float((displacement * displacement).sum()))),
    }


def apply_matched_shell_edit(
    pos,
    L: float,
    center,
    *,
    delta: float,
    r_pert: float = R_PERT_DEFAULT,
    seed: int,
    target_norm: float | None = None,
):
    """``codimension.perturb.edits.o_shell`` with the injected displacement norm renormalised.

    ``o_shell`` fixes the nominal per-particle amplitude, so the *total*
    injected displacement (hence the injected energy) still fluctuates with the
    number of particles that happen to fall inside the shell. Rescaling the
    displacement field to an exact ``target_norm`` makes the magnitude match
    across arms exact rather than approximate, which is what the frozen
    "energy-matched" endpoint requires. The rescale factor is recorded so the
    operation is auditable.
    """
    p = np.ascontiguousarray(_as_positions(pos))
    length = float(L)
    edited, prov = o_shell(p, center, float(delta), length, float(r_pert), seed=int(seed))
    disp = _displacement(p, edited, length)

    c = np.asarray(center, dtype=np.float64).reshape(-1)
    rx, ry = minimum_image(p[:, 0] - c[0], p[:, 1] - c[1], length, 0.0)
    mask = np.hypot(rx, ry) < float(r_pert)
    if int(np.count_nonzero(mask)) != int(prov["n_affected"]):
        raise RuntimeError(
            "shell mask disagrees with codimension.perturb.edits.o_shell provenance; "
            "the edit operator's affected set has changed"
        )

    nominal = float(np.sqrt(float((disp * disp).sum())))
    scale = 1.0
    if target_norm is not None:
        if nominal <= 0.0:
            raise ValueError("cannot renormalise a zero-magnitude edit")
        scale = float(target_norm) / nominal
        disp = disp * scale
    out = np.mod(p + disp, length)
    record = _provenance_from_displacement(
        operator="O_shell_norm_matched",
        center=c,
        amplitude=float(delta),
        displacement=disp,
        mask=mask,
        seed=int(seed),
        r_pert=float(r_pert),
        scale=scale,
        nominal_norm=nominal,
    )
    return np.ascontiguousarray(out), record


def apply_null_jitter(pos, L: float, *, delta: float = NULL_JITTER, seed: int):
    """Global COM-conserving Gaussian jitter of RMS ``delta`` per particle.

    This is the null arm's stand-in for a re-run: the pipeline is deterministic
    (:data:`PIPELINE_IS_DETERMINISTIC`), so re-runs are bitwise identical.
    See :data:`NULL_JITTER` for why ``delta = 1e-8`` is physically meaningless.
    """
    p = np.ascontiguousarray(_as_positions(pos))
    length = float(L)
    d = float(delta)
    if not math.isfinite(d) or d < 0.0:
        raise ValueError("delta must be finite and nonnegative")
    disp = np.zeros_like(p)
    if d > 0.0:
        rng = np.random.default_rng(int(seed) % _SEED_MODULUS)
        disp = rng.normal(loc=0.0, scale=d / math.sqrt(2.0), size=p.shape)
        disp -= disp.mean(axis=0, keepdims=True)
    out = np.mod(p + disp, length)
    mask = np.ones(len(p), dtype=bool) if d > 0.0 else np.zeros(len(p), dtype=bool)
    record = _provenance_from_displacement(
        operator="O_null_jitter" if d > 0.0 else "O_identity",
        center=[float("nan"), float("nan")],
        amplitude=d,
        displacement=disp,
        mask=mask,
        seed=int(seed),
        r_pert=None,
        scale=1.0,
        nominal_norm=float(np.sqrt(float((disp * disp).sum()))),
    )
    return np.ascontiguousarray(out), record


# --------------------------------------------------------------------------- #
# The far-field elastic dipole of an edit
# --------------------------------------------------------------------------- #


def virial_stress_tensor(pos, diam, L: float, gamma: float = 0.0) -> np.ndarray:
    """Full 2x2 virial stress tensor of a configuration.

    :func:`codimension.engine.kernels.energy_forces_stress` returns only ``sigma_xy`` and the
    pressure, i.e. the shear component and the trace; the dipole of a defect
    also needs the deviatoric normal component ``sigma_xx - sigma_yy``, so the
    tensor is assembled here from the neighbour list.

    NOT A SECOND POTENTIAL. The pair list, the minimum image, the fold and the
    non-additive mixing rule are all the engine's own
    (:func:`codimension.engine.kernels.neighbor_pairs`, :func:`codimension.engine.kernels.le_fold`,
    :func:`codimension.engine.kernels.minimum_image`, :data:`codimension.engine.model.NONADDITIVITY`), and
    ``dv/dr`` is the same expression the kernel uses. The two agree by test:
    ``sigma_xy`` here equals the kernel's ``sigma_xy`` and ``-(sigma_xx +
    sigma_yy) / 2`` equals the kernel's pressure, to round-off. If the model
    ever changes, that test fails rather than this function silently
    disagreeing with the engine.
    """
    p = np.ascontiguousarray(_as_positions(pos))
    d = np.ascontiguousarray(np.asarray(diam, dtype=np.float64).reshape(-1))
    if d.shape != (len(p),):
        raise ValueError("diam must have shape (N,)")
    length = float(L)
    shear = float(gamma)
    pairs = neighbor_pairs(p, d, length, shear)
    out = np.zeros((2, 2), dtype=np.float64)
    if len(pairs) == 0:
        return out
    folded = le_fold(p, length, shear)
    i, j = pairs[:, 0], pairs[:, 1]
    dx, dy = minimum_image(
        folded[i, 0] - folded[j, 0], folded[i, 1] - folded[j, 1], length, shear
    )
    r = np.hypot(dx, dy)
    sij = 0.5 * (d[i] + d[j]) * (1.0 - NONADDITIVITY * np.abs(d[i] - d[j]))
    x = r / sij
    x2 = x * x
    xm12 = x2**-6.0
    dvdr = (-12.0 * xm12 / x + 2.0 * C2 * x + 4.0 * C4 * x * x2) / sij
    coef = dvdr / r
    volume = length * length
    out[0, 0] = float(np.sum(coef * dx * dx)) / volume
    out[1, 1] = float(np.sum(coef * dy * dy)) / volume
    out[0, 1] = out[1, 0] = float(np.sum(coef * dx * dy)) / volume
    return out


def elastic_dipole_tensor(
    stress_before, stress_after, L: float
) -> np.ndarray:
    """Elastic dipole tensor of a defect: ``V * (sigma_after - sigma_before)``.

    The standard periodic-cell measurement of the force-dipole (Kanzaki) moment
    of a defect. Two defects with the same ``P_ij`` are indistinguishable to the
    rest of the solid at long range: the leading far-field displacement of a
    dipole in 2D is ``u_i(r) ~ -P_jk d_k G_ij(r)`` with ``G ~ log r``, hence
    ``|u| ~ |P| / r`` with the angular structure set by ``P``'s invariants.

    Measured on the RELAXED configurations, which is what makes it usable as a
    matching target: it is a linear-response quantity of the relaxed state and is
    monotone in the edit amplitude at small amplitude, whereas ``du_inherent`` is
    a staircase in amplitude because the edit changes inherent-structure basin.
    """
    a = np.asarray(stress_before, dtype=np.float64).reshape(2, 2)
    b = np.asarray(stress_after, dtype=np.float64).reshape(2, 2)
    return float(L) * float(L) * (b - a)


def dipole_invariants(P) -> dict:
    """Rotation invariants of a 2D dipole tensor.

    ``frobenius`` is the matching quantity: ``sqrt(sum_ij P_ij^2)``, an
    elastic-constant-free norm proportional to the angular RMS far-field
    displacement amplitude. ``iso`` (the dilatational part ``tr P / 2``) and
    ``dev`` (the deviatoric norm) are recorded alongside it so a referee who
    prefers to weight the two channels by the actual Lame constants can, without
    re-running anything.
    """
    p = np.asarray(P, dtype=np.float64).reshape(2, 2)
    iso = 0.5 * float(np.trace(p))
    dev = p - iso * np.eye(2)
    return {
        "dipole_xx": float(p[0, 0]),
        "dipole_yy": float(p[1, 1]),
        "dipole_xy": float(p[0, 1]),
        "dipole_frobenius": float(np.sqrt(float(np.sum(p * p)))),
        "dipole_iso": float(iso),
        "dipole_dev": float(np.sqrt(float(np.sum(dev * dev)))),
    }


# --------------------------------------------------------------------------- #
# Per-site amplitude solve
# --------------------------------------------------------------------------- #


def edit_reference_state(pos, diam, L: float) -> dict:
    """The unedited parent's energy per particle and stress tensor.

    Both matched quantities are DIFFERENCES against this state, so it is
    computed once per parent and passed into every amplitude evaluation.
    """
    p = np.ascontiguousarray(_as_positions(pos))
    d = np.ascontiguousarray(np.asarray(diam, dtype=np.float64).reshape(-1))
    U, _, _, _ = energy_forces_stress(p, d, float(L), 0.0)
    return {
        "u_inherent": float(U / len(d)),
        "stress": virial_stress_tensor(p, d, float(L)),
    }


def edit_response(
    pos,
    diam,
    L: float,
    center,
    *,
    target_norm: float,
    seed: int,
    delta: float = DEFAULT_DOSE,
    r_pert: float = R_PERT_DEFAULT,
    ftol: float = 1.0e-10,
    reference: dict | None = None,
    keep_inherent: bool = False,
) -> dict:
    """Apply one matched shell edit, re-minimise, and measure what it deposited.

    The single evaluation the amplitude solve bisects on. ``target_norm`` is the
    knob: :func:`apply_matched_shell_edit` rescales the seeded displacement field
    to exactly that norm, so at fixed seed the injected PATTERN is fixed and only
    its amplitude moves. That is what makes the solve one-dimensional.
    """
    p = np.ascontiguousarray(_as_positions(pos))
    d = np.ascontiguousarray(np.asarray(diam, dtype=np.float64).reshape(-1))
    length = float(L)
    ref = edit_reference_state(p, d, length) if reference is None else reference

    edited, prov = apply_matched_shell_edit(
        p,
        length,
        center,
        delta=float(delta),
        r_pert=float(r_pert),
        seed=int(seed),
        target_norm=float(target_norm),
    )
    inherent, info = fire_minimize(edited, d, length, 0.0, ftol=ftol)
    U, _, _, _ = energy_forces_stress(inherent, d, length, 0.0)
    du = float(U / len(d)) - float(ref["u_inherent"])
    stress = virial_stress_tensor(inherent, d, length)
    P = elastic_dipole_tensor(ref["stress"], stress, length)

    out = {
        "target_norm": float(target_norm),
        "du_inherent": float(du),
        "basin_changed": bool(abs(du) > BASIN_TOL),
        "minimize_fmax": float(info["fmax"]),
        "total_disp_norm": float(prov["total_disp_norm"]),
        "rms_displacement": float(prov["rms_displacement"]),
        "n_affected": int(prov["n_affected"]),
        "provenance": prov,
    }
    out.update(dipole_invariants(P))
    if keep_inherent:
        out["inherent"] = inherent
        out["edited"] = edited
    return out


def solve_edit_amplitude(
    pos,
    diam,
    L: float,
    center,
    *,
    matching: str,
    target: float,
    nominal_norm: float,
    seed: int,
    delta: float = DEFAULT_DOSE,
    r_pert: float = R_PERT_DEFAULT,
    ftol: float = 1.0e-10,
    reference: dict | None = None,
    rtol: float = AMPLITUDE_SOLVE_RTOL,
    max_iter: int = AMPLITUDE_SOLVE_MAX_ITER,
    max_expansions: int = AMPLITUDE_BRACKET_MAX_EXPANSIONS,
    scale_min: float = AMPLITUDE_SCALE_MIN,
    scale_max: float = AMPLITUDE_SCALE_MAX,
    bracket_min_log_width: float = AMPLITUDE_BRACKET_MIN_LOG_WIDTH,
    evaluate=None,
) -> dict:
    """Solve for the edit amplitude at THIS site that hits ``target``.

    Bisects the displacement-norm knob (as a multiple of ``nominal_norm``) on
    ``MATCHING_QUANTITY[matching]``. ``displacement_norm`` needs no solve: the
    knob IS the quantity, so it is returned exactly in one evaluation.

    IT CAN FAIL, AND IT SAYS SO. ``du_inherent`` is not a smooth function of the
    amplitude, because the edit changes inherent-structure basin (``basin_changed``
    is True at every site at the pilot dose) and a basin hop is a jump in the
    deposited energy. Bisection then drives the bracket to zero width straddling
    the jump without ever attaining the target. That outcome is reported as
    ``converged=False`` with ``reason='discontinuous'`` and the achieved value it
    actually reached; NO nearby amplitude is silently substituted, because an arm
    that was not matched must not be analysed as though it were. The dipole solve
    exists precisely so that a site whose energy solve fails still has a matched
    invariant.

    ``evaluate`` replaces the physical evaluator with any
    ``scale -> {quantity: value}`` callable. It exists so that the search itself
    -- bracketing, convergence, the bracket-collapse detection -- can be tested
    against analytic response curves, including a deliberately planted staircase
    that reproduces a basin hop, rather than only against a glass that happens
    to behave on the day.

    Returns the solve record; ``response`` carries the final
    :func:`edit_response`.
    """
    name = str(matching)
    if name not in MATCHINGS:
        raise ValueError(f"unknown matching {name!r}; expected one of {MATCHINGS}")
    key = MATCHING_QUANTITY[name]
    tgt = float(target)
    nominal = float(nominal_norm)
    if not math.isfinite(nominal) or nominal <= 0.0:
        raise ValueError("nominal_norm must be positive and finite")

    def _evaluate(scale: float) -> dict:
        if evaluate is not None:
            return evaluate(float(scale))
        return edit_response(
            pos,
            diam,
            L,
            center,
            target_norm=float(scale) * nominal,
            seed=seed,
            delta=delta,
            r_pert=r_pert,
            ftol=ftol,
            reference=reference,
        )

    def _record(scale, response, converged, reason, n_eval, lo, hi) -> dict:
        achieved = float(response[key])
        rel = (
            float(abs(achieved - tgt) / abs(tgt))
            if math.isfinite(tgt) and abs(tgt) > 0.0
            else float("nan")
        )
        return {
            "matching": name,
            "quantity": key,
            "target": tgt,
            "achieved": achieved,
            "rel_error": rel,
            "scale": float(scale),
            "target_norm": float(scale) * nominal,
            "nominal_norm": nominal,
            "converged": bool(converged),
            "reason": str(reason),
            "n_evaluations": int(n_eval),
            "bracket_lo": float(lo),
            "bracket_hi": float(hi),
            "rtol": float(rtol),
            "response": response,
        }

    if not math.isfinite(tgt) or tgt <= 0.0:
        response = _evaluate(1.0)
        return _record(
            1.0, response, False, "non_positive_target", 1, float("nan"), float("nan")
        )

    if name == "displacement_norm":
        scale = tgt / nominal
        response = _evaluate(scale)
        ok = abs(response[key] - tgt) <= float(rtol) * abs(tgt)
        return _record(
            scale, response, ok, "exact" if ok else "exact_solve_missed", 1, scale, scale
        )

    n_eval = 0
    scale = 1.0
    response = _evaluate(scale)
    n_eval += 1
    if abs(response[key] - tgt) <= float(rtol) * abs(tgt):
        return _record(scale, response, True, "converged", n_eval, scale, scale)

    # Bracket by geometric expansion from the nominal amplitude. The matched
    # quantity vanishes with the amplitude, so a target above the nominal value
    # is bracketed by doubling and one below it by halving.
    lo = hi = float(scale)
    lo_resp = hi_resp = response
    if response[key] < tgt:
        for _ in range(int(max_expansions)):
            hi = min(hi * 2.0, float(scale_max))
            hi_resp = _evaluate(hi)
            n_eval += 1
            if hi_resp[key] >= tgt or hi >= float(scale_max):
                break
        if hi_resp[key] < tgt:
            return _record(
                hi, hi_resp, False, "no_upper_bracket", n_eval, lo, hi
            )
        lo_resp = response
    else:
        for _ in range(int(max_expansions)):
            lo = max(lo * 0.5, float(scale_min))
            lo_resp = _evaluate(lo)
            n_eval += 1
            if lo_resp[key] <= tgt or lo <= float(scale_min):
                break
        if lo_resp[key] > tgt:
            return _record(
                lo, lo_resp, False, "no_lower_bracket", n_eval, lo, hi
            )
        hi_resp = response

    best_scale, best_resp = (
        (lo, lo_resp)
        if abs(lo_resp[key] - tgt) <= abs(hi_resp[key] - tgt)
        else (hi, hi_resp)
    )
    for _ in range(int(max_iter)):
        if abs(best_resp[key] - tgt) <= float(rtol) * abs(tgt):
            return _record(
                best_scale, best_resp, True, "converged", n_eval, lo, hi
            )
        if math.log(hi) - math.log(lo) <= float(bracket_min_log_width):
            # The bracket collapsed onto a jump in the matched quantity: an
            # inherent-structure basin hop. Not converged, and not substituted.
            return _record(
                best_scale, best_resp, False, "discontinuous", n_eval, lo, hi
            )
        mid = math.sqrt(lo * hi)
        mid_resp = _evaluate(mid)
        n_eval += 1
        if abs(mid_resp[key] - tgt) < abs(best_resp[key] - tgt):
            best_scale, best_resp = mid, mid_resp
        if mid_resp[key] < tgt:
            lo, lo_resp = mid, mid_resp
        else:
            hi, hi_resp = mid, mid_resp
    if abs(best_resp[key] - tgt) <= float(rtol) * abs(tgt):
        return _record(best_scale, best_resp, True, "converged", n_eval, lo, hi)
    return _record(best_scale, best_resp, False, "max_iter", n_eval, lo, hi)


# --------------------------------------------------------------------------- #
# Seeds
# --------------------------------------------------------------------------- #


def parent_seed(index: int, *, seed0: int = 700_000) -> int:
    return int(seed0 + 1013 * int(index))


def edit_seed(index: int, *, seed0: int = 700_000) -> int:
    """One edit seed per parent, shared by every placed arm.

    Sharing it is what makes ``displaced`` the *identical* edit rather than an
    independent draw of the same distribution.
    """
    return int(seed0 + 1013 * int(index) + 500_000)


# --------------------------------------------------------------------------- #
# Row construction
# --------------------------------------------------------------------------- #

_EDIT_COLUMNS = (
    "operator",
    "edit_center_x",
    "edit_center_y",
    "edit_amplitude",
    "rms_displacement",
    "com_shift",
    "n_affected",
    "total_disp_norm",
    "nominal_total_disp_norm",
    "magnitude_scale",
    "edit_seed",
    "r_pert",
)


def _edit_columns(prov: dict) -> dict:
    center = prov.get("center", [float("nan"), float("nan")])
    return {
        "operator": str(prov["operator"]),
        "edit_center_x": float(center[0]),
        "edit_center_y": float(center[1]),
        "edit_amplitude": float(prov["amplitude"]),
        "rms_displacement": float(prov["rms_displacement"]),
        "com_shift": float(prov["com_shift"]),
        "n_affected": int(prov["n_affected"]),
        "total_disp_norm": float(prov["total_disp_norm"]),
        "nominal_total_disp_norm": float(prov["nominal_total_disp_norm"]),
        "magnitude_scale": float(prov["magnitude_scale"]),
        "edit_seed": -1 if prov.get("seed") is None else int(prov["seed"]),
        "r_pert": float("nan") if prov.get("r_pert") is None else float(prov["r_pert"]),
    }


# --------------------------------------------------------------------------- #
# The ignition detector
# --------------------------------------------------------------------------- #


def _circular_mean(u, w) -> tuple[float, float]:
    """Weighted circular mean of reduced coordinates ``u`` in [0, 1).

    Returns ``(mean in [0, 1), resultant length in [0, 1])``. The resultant
    length is the concentration: 1 for coincident points, ~0 for points spread
    around the circle, at which point the mean is not a meaningful location and
    the caller can see that it is not.
    """
    uu = np.asarray(u, dtype=np.float64).reshape(-1)
    ww = np.asarray(w, dtype=np.float64).reshape(-1)
    tot = float(ww.sum())
    if uu.size == 0 or not math.isfinite(tot) or tot <= 0.0:
        return float("nan"), 0.0
    theta = _TWO_PI * uu
    re = float(np.sum(ww * np.cos(theta)))
    im = float(np.sum(ww * np.sin(theta)))
    return float(math.atan2(im, re) / _TWO_PI % 1.0), float(math.hypot(re, im) / tot)


def periodic_centroid(pos, weights, L: float, gamma: float = 0.0) -> np.ndarray:
    """Weighted centroid on the torus, via the circular mean in cell coordinates.

    THE CLASSIC BUG THIS AVOIDS. An arithmetic mean of coordinates is not defined
    on a periodic box: a cluster straddling ``x = 0`` has half its members near
    ``0`` and half near ``L``, and the arithmetic mean lands at ``L / 2``, on the
    far side of the box from every particle in it. Bands in this system routinely
    straddle the boundary -- that is exactly why
    :func:`codimension.instruments.phenotype.band_axis` ranks families by a first-harmonic
    amplitude rather than by a covariance -- so the event centroid must be
    circular too.

    Under Lees-Edwards the two cell vectors are ``(L, 0)`` and ``(gamma L, L)``,
    so the circular mean is taken in the REDUCED coordinates ``s2 = y / L`` and
    ``s1 = (x - gamma y) / L``, each of which is periodic with period 1, and the
    result is mapped back through the same cell vectors. Taking the circular mean
    of ``x`` directly would be wrong in a sheared cell for the same reason
    ``pos % L`` is wrong there.
    """
    p = _as_positions(pos)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if w.shape != (len(p),):
        raise ValueError("weights must have shape (N,)")
    length = float(L)
    if not math.isfinite(length) or length <= 0.0:
        raise ValueError("L must be positive and finite")
    g = float(gamma)
    s2 = np.mod(p[:, 1] / length, 1.0)
    s1 = np.mod((p[:, 0] - g * p[:, 1]) / length, 1.0)
    m1, _ = _circular_mean(s1, w)
    m2, _ = _circular_mean(s2, w)
    if not (math.isfinite(m1) and math.isfinite(m2)):
        return np.array([float("nan"), float("nan")])
    return np.array([length * (m1 + g * m2), length * m2], dtype=np.float64)


def periodic_distance(a, b, L: float, gamma: float = 0.0) -> float:
    """Minimum-image distance between two points. A PLAIN distance in the plane.

    This is what replaces the modular band-offset statistic. The offset lives on
    a band PERIOD and its chance level is a quarter period with an irreducible
    modular ambiguity (two bands one period apart are the same band); a distance
    to the edit centre has no such ambiguity, so it is strictly more powerful for
    the same data. Its chance level is :func:`chance_ignition_distance`.
    """
    p = np.asarray(a, dtype=np.float64).reshape(-1)
    q = np.asarray(b, dtype=np.float64).reshape(-1)
    if p.shape != (2,) or q.shape != (2,):
        raise ValueError("both points must be length-2 coordinates")
    if not np.all(np.isfinite(p)) or not np.all(np.isfinite(q)):
        return float("nan")
    dx, dy = minimum_image(
        np.array([p[0] - q[0]]),
        np.array([p[1] - q[1]]),
        float(L),
        float(gamma),
    )
    return float(math.hypot(float(dx[0]), float(dy[0])))


def chance_ignition_distance(
    L: float, *, n_draws: int = 20_000, seed: int = 0, gamma: float = 0.0
) -> dict:
    """Monte-Carlo chance level for :func:`periodic_distance` in a box of side L.

    Two independent uniform points on the torus. Computed rather than asserted,
    the same way :func:`chance_placement_error` computes the quarter-period.
    """
    length = float(L)
    rng = np.random.default_rng(int(seed) % _SEED_MODULUS)
    a = rng.random((int(n_draws), 2)) * length
    b = rng.random((int(n_draws), 2)) * length
    dx, dy = minimum_image(a[:, 0] - b[:, 0], a[:, 1] - b[:, 1], length, float(gamma))
    d = np.hypot(dx, dy)
    return {
        "L": length,
        "n_draws": int(n_draws),
        "mean": float(d.mean()),
        "median": float(np.median(d)),
        "rms": float(np.sqrt(float((d * d).mean()))),
    }


def step_event_series(
    aqs: dict,
    pos_frame,
    L: float,
    *,
    top_fraction: float = EVENT_TOP_FRACTION,
    gamma_frame: float = 0.0,
    elastic_window=IGNITION_ELASTIC_WINDOW,
) -> dict:
    """Per-AQS-step event magnitude, participation ratio and top-decile centroid.

    THE FIELD THIS READS WAS ALREADY BEING THROWN AWAY.
    :func:`codimension.engine.shear.aqs_shear` retains the whole per-step nonaffine
    displacement field as ``nonaffine_per_step``, shape ``(n_steps, N)`` float32,
    where row ``k`` is the per-particle nonaffine displacement MAGNITUDE carrying
    the configuration from ``gamma[k]`` to ``gamma[k + 1]``, so it is labelled by
    its END strain -- the same convention as
    :func:`codimension.instruments.phenotype.flow_window_steps`. The placement pipeline persisted
    only the post-yield accumulated field and discarded this, i.e. discarded the
    entire time-resolved history of where plasticity started.

    Per step:

    ``magnitude``
        ``||d_k||_2``, the L2 norm of the step's nonaffine field: the standard
        AQS event size.
    ``magnitude_norm``
        ``magnitude`` divided by this run's OWN elastic scale, the median
        magnitude over ``elastic_window``. Dimensionless, so a threshold is a
        multiple of the run's elastic background and transfers between runs.
    ``participation``
        :func:`codimension.instruments.phenotype.participation_ratio` of the step field: 1 for a
        uniform (elastic) step, ``1/N`` for a single-particle event. A
        system-spanning event is a HIGH-participation one.
    ``centroid_x`` / ``centroid_y``
        :func:`periodic_centroid` of the top ``top_fraction`` of particles by
        nonaffine displacement, weighted by ``d^2``.
    ``concentration``
        Resultant length of that circular mean; low values mean the top decile
        is spread over the box and its centroid is not a location.

    WHICH FRAME. ``pos_frame`` is the configuration the shear STARTED from and
    the centroid is read off it by particle identity, which is the frame the edit
    centre lives in and the same convention the oracle placement already uses
    (``_prepare_and_reference`` reads its centre as ``pos[argmax(acc_cg)]``).
    Distances to the edit centre are therefore plain parent-frame distances.
    """
    d_all = np.asarray(aqs["nonaffine_per_step"], dtype=np.float64)
    if d_all.ndim != 2:
        raise ValueError("nonaffine_per_step must have shape (n_steps, N)")
    p = _as_positions(pos_frame)
    n_steps, n_part = d_all.shape
    if n_part != len(p):
        raise ValueError("pos_frame must have one row per particle of the run")
    gamma = np.asarray(aqs["gamma"], dtype=np.float64)
    strain = gamma[1:][:n_steps]
    length = float(L)

    w_all = d_all * d_all
    s2 = w_all.sum(axis=1)
    s4 = (w_all * w_all).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        magnitude = np.sqrt(s2)
        participation = np.where(s4 > 0.0, s2 * s2 / (n_part * np.maximum(s4, 1e-300)), np.nan)

    m = min(n_part, max(1, int(math.ceil(float(top_fraction) * n_part))))
    idx = np.argpartition(d_all, n_part - m, axis=1)[:, n_part - m :]
    w = np.take_along_axis(w_all, idx, axis=1)

    g = float(gamma_frame)
    red2 = np.mod(p[:, 1] / length, 1.0)
    red1 = np.mod((p[:, 0] - g * p[:, 1]) / length, 1.0)
    tot = w.sum(axis=1)
    cx = np.full(n_steps, np.nan)
    cy = np.full(n_steps, np.nan)
    conc = np.zeros(n_steps)
    good = tot > 0.0
    if np.any(good):
        t1 = _TWO_PI * red1[idx]
        t2 = _TWO_PI * red2[idx]
        re1 = (w * np.cos(t1)).sum(axis=1)
        im1 = (w * np.sin(t1)).sum(axis=1)
        re2 = (w * np.cos(t2)).sum(axis=1)
        im2 = (w * np.sin(t2)).sum(axis=1)
        safe = np.where(good, tot, 1.0)
        m1 = np.mod(np.arctan2(im1, re1) / _TWO_PI, 1.0)
        m2 = np.mod(np.arctan2(im2, re2) / _TWO_PI, 1.0)
        cx = np.where(good, length * (m1 + g * m2), np.nan)
        cy = np.where(good, length * m2, np.nan)
        conc = np.where(
            good,
            0.5 * (np.hypot(re1, im1) + np.hypot(re2, im2)) / safe,
            0.0,
        )

    lo, hi = float(elastic_window[0]), float(elastic_window[1])
    elastic = (strain > lo) & (strain <= hi)
    scale = float(np.median(magnitude[elastic])) if np.any(elastic) else float("nan")
    available = bool(math.isfinite(scale) and scale > 0.0)
    norm = magnitude / scale if available else np.full(n_steps, np.nan)

    return {
        "n_steps": int(n_steps),
        "n_particles": int(n_part),
        "top_fraction": float(top_fraction),
        "elastic_window": (lo, hi),
        "elastic_scale": float(scale),
        "available": available,
        "strain": strain,
        "magnitude": magnitude,
        "magnitude_norm": norm,
        "participation": participation,
        "centroid_x": cx,
        "centroid_y": cy,
        "concentration": conc,
        "gamma_frame": g,
        "L": length,
    }


def _event_at(series: dict, k: int | None, prefix: str, center, L: float) -> dict:
    out = {
        f"{prefix}_found": False,
        f"{prefix}_step": -1,
        f"{prefix}_strain": float("nan"),
        f"{prefix}_x": float("nan"),
        f"{prefix}_y": float("nan"),
        f"{prefix}_magnitude_norm": float("nan"),
        f"{prefix}_participation": float("nan"),
        f"{prefix}_distance": float("nan"),
    }
    if k is None:
        return out
    k = int(k)
    point = np.array(
        [float(series["centroid_x"][k]), float(series["centroid_y"][k])],
        dtype=np.float64,
    )
    out.update(
        {
            f"{prefix}_found": True,
            f"{prefix}_step": k,
            f"{prefix}_strain": float(series["strain"][k]),
            f"{prefix}_x": float(point[0]),
            f"{prefix}_y": float(point[1]),
            f"{prefix}_magnitude_norm": float(series["magnitude_norm"][k]),
            f"{prefix}_participation": float(series["participation"][k]),
            f"{prefix}_distance": (
                float("nan")
                if center is None
                else periodic_distance(point, center, L, series.get("gamma_frame", 0.0))
            ),
        }
    )
    return out


def ignition_report(
    series: dict,
    center=None,
    *,
    magnitude_k: float = IGNITION_MAGNITUDE_K,
    spanning_pr: float = IGNITION_SPANNING_PR,
) -> dict:
    """The ignition site and the runaway site of one run, and their distances.

    IGNITION
        The first step whose normalised event magnitude reaches ``magnitude_k``.
        Where plasticity BEGINS.
    RUNAWAY
        The first step that is both an event by the same magnitude criterion AND
        system-spanning, its participation ratio reaching ``spanning_pr``. Where
        failure LOCALISES into the band. The magnitude criterion has to be
        carried along: an elastic step is DELOCALISED -- every particle relaxes a
        little -- so its participation ratio is far above a localized event's and
        clears any sane spanning threshold, and without the magnitude criterion
        every run would "run away" at its very first step.

    THE PREDICTION THIS TESTS. The soft site ignites FIRST -- lower local yield
    stress, so a smaller strain -- but its event does not run away; the stiff site
    ignites LATER and its event is the one that becomes the band. If that holds,
    softness tells you where plasticity begins and rigidity tells you which
    beginning becomes the failure, which reconciles the field's softness
    intuition with the inversion instead of contradicting it.
    """
    length = float(series.get("L", float("nan")))
    out = {
        "ignition_available": bool(series.get("available", False)),
        "ignition_elastic_scale": float(series.get("elastic_scale", float("nan"))),
        "ignition_magnitude_k": float(magnitude_k),
        "ignition_spanning_pr": float(spanning_pr),
    }
    if not series.get("available", False):
        out.update(_event_at(series, None, "ignition", center, length))
        out.update(_event_at(series, None, "runaway", center, length))
        return out

    norm = np.asarray(series["magnitude_norm"], dtype=np.float64)
    pr = np.asarray(series["participation"], dtype=np.float64)
    is_event = np.isfinite(norm) & (norm >= float(magnitude_k))
    spanning = is_event & np.isfinite(pr) & (pr >= float(spanning_pr))

    first_event = int(np.argmax(is_event)) if bool(is_event.any()) else None
    first_span = int(np.argmax(spanning)) if bool(spanning.any()) else None
    out.update(_event_at(series, first_event, "ignition", center, length))
    out.update(_event_at(series, first_span, "runaway", center, length))
    return out


def ignition_distance_curve(
    series: dict,
    center=None,
    *,
    k_grid=IGNITION_K_GRID,
    pr_grid=IGNITION_PR_GRID,
) -> list[dict]:
    """The FULL curve of ignition and runaway distance versus threshold.

    One row per ``(magnitude_k, spanning_pr)`` pair. The prediction under test is
    an ORDERING of the soft and stiff arms, which is threshold-invariant if it is
    real, so reporting a single number at a single threshold would be reporting
    the weakest available form of the evidence.
    """
    rows: list[dict] = []
    for k in k_grid:
        for pr in pr_grid:
            rows.append(ignition_report(series, center, magnitude_k=k, spanning_pr=pr))
    return rows


# --------------------------------------------------------------------------- #
# Ignition thresholds: once-only calibration on the UNEDITED reference runs
# --------------------------------------------------------------------------- #


def fit_ignition_thresholds(
    series_list: Sequence[dict],
    *,
    flow_window=FLOW_WINDOW,
    quantile: float = IGNITION_CALIBRATION_QUANTILE,
) -> dict:
    """Fit the two thresholds from unedited reference event series.

    The rule is :data:`IGNITION_CALIBRATION_RULE` and is frozen in the source
    even though its numbers are not: ``magnitude_k`` is the pooled ``quantile``
    of the normalised magnitude over the ELASTIC window, so an "event" is an
    excursion the elastic background essentially never produces; ``spanning_pr``
    is the pooled median participation ratio over the post-yield FLOW window, so
    "system-spanning" means "at least as delocalised as a typical flow-regime
    event". Neither number can be tuned against an edited arm, because no edited
    run is admitted here.
    """
    elastic_norms: list[np.ndarray] = []
    flow_pr: list[np.ndarray] = []
    n_used = 0
    for series in series_list:
        if not series.get("available", False):
            continue
        n_used += 1
        strain = np.asarray(series["strain"], dtype=np.float64)
        norm = np.asarray(series["magnitude_norm"], dtype=np.float64)
        pr = np.asarray(series["participation"], dtype=np.float64)
        lo, hi = series.get("elastic_window", IGNITION_ELASTIC_WINDOW)
        m = (strain > float(lo)) & (strain <= float(hi)) & np.isfinite(norm)
        if np.any(m):
            elastic_norms.append(norm[m])
        f = (
            (strain >= float(flow_window[0]))
            & (strain <= float(flow_window[1]))
            & np.isfinite(pr)
        )
        if np.any(f):
            flow_pr.append(pr[f])
    if not elastic_norms or not flow_pr:
        raise ValueError(
            "cannot calibrate ignition thresholds: no usable unedited reference "
            "series (an elastic window and a flow window are both required)"
        )
    k = float(np.quantile(np.concatenate(elastic_norms), float(quantile)))
    pr_span = float(np.median(np.concatenate(flow_pr)))
    return {
        "magnitude_k": k,
        "spanning_pr": pr_span,
        "quantile": float(quantile),
        "flow_window": [float(flow_window[0]), float(flow_window[1])],
        "elastic_window": list(IGNITION_ELASTIC_WINDOW),
        "top_fraction": float(EVENT_TOP_FRACTION),
        "n_reference_runs": int(n_used),
        "rule": dict(IGNITION_CALIBRATION_RULE),
        "fitted_on": "unedited reference runs only",
    }


def calibrate_ignition_thresholds(
    series_list: Sequence[dict], *, flow_window=FLOW_WINDOW, spec_dir=None
) -> dict:
    """Fit the ignition thresholds ONCE and freeze them into the spec.

    Mirrors :func:`codimension.harness.anchors.run_calibration` exactly, including its refusal:
    a calibration that is already present is never refitted, because refitting on
    new data would relabel exploratory analysis as confirmatory. ``spec_dir``
    redirects the write-once freeze at a scratch copy of the spec set.
    """
    path = spec_path(IGNITION_SPEC_NAME, spec_dir)
    existing = {}
    if path.exists():
        existing = yaml.safe_load(path.read_text()) or {}
    if existing.get("calibration") is not None:
        raise RuntimeError(
            f"{path}: ignition thresholds are already frozen; refusing to refit. "
            "Refitting on new data would relabel exploratory analysis as "
            "confirmatory."
        )
    calib = fit_ignition_thresholds(series_list, flow_window=flow_window)
    payload = {
        "rule": dict(IGNITION_CALIBRATION_RULE),
        "calibration": calib,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        yaml.safe_dump(payload, fh, sort_keys=False)
    return calib


def load_ignition_thresholds(*, strict: bool = True, spec_dir=None) -> dict:
    """Read the frozen ignition thresholds. FAIL-CLOSED by default.

    An ignition distance quoted at a threshold that was chosen after looking at
    the edited arms is not evidence, so the absence of a frozen calibration is an
    error rather than a fallback to the provisional module constants. Pass
    ``strict=False`` to get the provisional constants with
    ``provisional=True`` stamped on them, which is what the unit tests and the
    pre-calibration smoke runs use.
    """
    path = spec_path(IGNITION_SPEC_NAME, spec_dir)
    payload = {}
    if path.exists():
        payload = yaml.safe_load(path.read_text()) or {}
    calib = payload.get("calibration")
    if calib is None:
        if strict:
            raise FileNotFoundError(
                f"no frozen ignition thresholds at {path}; run "
                "codimension.perturb.placement.calibrate_ignition_thresholds on the UNEDITED "
                "reference runs before reading any edited arm. The module "
                "constants IGNITION_MAGNITUDE_K / IGNITION_SPANNING_PR are "
                "PROVISIONAL and must not be used for a reported number."
            )
        return {
            "magnitude_k": float(IGNITION_MAGNITUDE_K),
            "spanning_pr": float(IGNITION_SPANNING_PR),
            "provisional": True,
            "rule": dict(IGNITION_CALIBRATION_RULE),
        }
    out = dict(calib)
    out["provisional"] = False
    return out


def _shear_and_phenotype(
    pos_edited,
    diam,
    L: float,
    *,
    gamma_max: float,
    dgamma: float,
    ftol: float,
    flow_window,
    edit_center=None,
    detect_ignition: bool = True,
    magnitude_k: float = IGNITION_MAGNITUDE_K,
    spanning_pr: float = IGNITION_SPANNING_PR,
    stepper: str = "fire",
) -> dict:
    """Minimise the edited configuration, shear it, and phenotype the failure.

    ``ref_gamma`` is pinned to ``flow_window[0]``: the net accumulated field is
    defined on ``[flow_window[0], gamma_max]``, and the configuration at the
    lower end has to be retained while the shear is running. The consumers check
    the pairing fail-closed, so this line and ``flow_window`` cannot drift apart
    silently.

    IGNITION. ``aqs_shear`` already computes the whole per-step nonaffine field
    and this function used to consume only the post-yield accumulation of it.
    ``detect_ignition`` turns on :func:`step_event_series`, which costs one
    vectorised pass over an array that is already in memory (milliseconds against
    a shear of minutes) and adds the ``event_series`` entry plus the
    :data:`IGNITION_COLUMNS` flat keys to the returned dict. It ADDS keys and
    changes none, so the placement pilot's table schema is untouched: the pilot's
    row builders take an explicit key list.

    ``stepper`` is forwarded verbatim to :func:`codimension.engine.shear.aqs_shear`
    and defaults to ``"fire"``, which is the byte-identical existing path. It is
    the ONLY route by which a campaign driver can ask for the Newton branch
    follower, because this is the one shear call the placement, plane-selection,
    du-selection, hit-rate, parity and multifield pipelines all share. Nothing
    else about the step is selectable from here: the affine kick, ``dgamma``,
    ``ftol`` and the convergence criterion are the stepper's problem, not this
    function's.
    """
    inherent, info = fire_minimize(pos_edited, diam, L, 0.0, ftol=ftol)
    U, _, _, P = energy_forces_stress(inherent, diam, L, 0.0)
    aqs = aqs_shear(
        inherent,
        diam,
        L,
        dgamma=dgamma,
        gamma_max=gamma_max,
        ftol=ftol,
        ref_gamma=float(flow_window[0]),
        stepper=stepper,
    )
    obs = failure_observables(aqs, inherent, L, flow_window=flow_window)
    acc, pos_field, gamma_field, source = accumulated_flow_field(
        aqs, flow_window=flow_window, L=L
    )
    nhat, period, offset, snr = band_phase(acc, pos_field, L, gamma_field)

    series = None
    ignition: dict = {}
    if detect_ignition:
        series = step_event_series(aqs, inherent, L)
        ignition = ignition_report(
            series,
            edit_center,
            magnitude_k=float(magnitude_k),
            spanning_pr=float(spanning_pr),
        )

    out = {
        "inherent": inherent,
        "u_inherent_after": float(U / len(diam)),
        "pressure_after": float(P),
        "minimize_fmax": float(info["fmax"]),
        "observables": obs,
        "shear_modulus": float(shear_modulus(aqs["gamma"], aqs["sigma_xy"])),
        "peak_stress": float(np.nanmax(aqs["sigma_xy"])),
        "gamma_at_max_drop": float(aqs["gamma_at_max_drop"]),
        "n_unconverged": int(aqs["n_unconverged"]),
        "worst_fmax": float(aqs["worst_fmax"]),
        "band_field_source": source,
        "band_normal_own_x": float(nhat[0]),
        "band_normal_own_y": float(nhat[1]),
        "band_period_own": float(period),
        "band_offset_own": float(offset),
        "band_snr_own": float(snr),
        "acc": acc,
        "pos_field": pos_field,
        "gamma_field": float(gamma_field),
    }
    out["event_series"] = series
    out.update(ignition)
    return out


def _raw_edit_energy(pos_edited, diam, L: float, n: int) -> float:
    U, _, _, _ = energy_forces_stress(
        np.ascontiguousarray(pos_edited, dtype=np.float64),
        np.ascontiguousarray(diam, dtype=np.float64),
        float(L),
        0.0,
    )
    return float(U / n)


# --------------------------------------------------------------------------- #
# Stage 1: prepare each parent and shear it unedited
# --------------------------------------------------------------------------- #


def _prepare_and_reference(job) -> dict:
    """Module-level, picklable stage-1 worker (macOS spawn: no pool at import)."""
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
        r_cg,
        e_seed,
        selector,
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

    run = _shear_and_phenotype(
        pos,
        diam,
        L,
        gamma_max=gamma_max,
        dgamma=dgamma,
        ftol=ftol,
        flow_window=flow_window,
    )

    nhat_ref = np.array(
        [run["band_normal_own_x"], run["band_normal_own_y"]], dtype=np.float64
    )
    period_ref = float(run["band_period_own"])
    offset_ref = float(run["band_offset_own"])
    snr_ref = float(run["band_snr_own"])
    gamma_field = float(run["gamma_field"])

    # Oracle placement, in two steps.
    #
    # (i) The parent-frame position of the particle carrying the largest
    #     coarse-grained accumulated flow-window mobility. Coarse-graining
    #     happens in the deformed frame (correct neighbour topology at the strain
    #     where flow accumulated); the centre is then read off by particle
    #     identity in the undeformed parent, which is the frame the edit acts in.
    # (ii) Snapped along the band normal onto the band's own harmonic centre,
    #     `offset_ref`. The local mobility peak and the global band centroid are
    #     two different estimators of "where the band is" and they can disagree
    #     by a sizeable fraction of the period; snapping keeps the tangential
    #     coordinate of the hot spot but puts the edit exactly on the band line,
    #     so the oracle's intended offset IS the reference band offset and its
    #     placement error is the apparatus floor rather than an estimator
    #     mismatch.
    acc_cg = coarse_grain(
        run["acc"], run["pos_field"], L, gamma=gamma_field, radius=r_cg
    )
    oracle_raw = pos[int(np.argmax(acc_cg))].copy()
    snap = 0.0
    oracle_center = oracle_raw
    if np.isfinite(period_ref) and period_ref > 0.0 and np.isfinite(offset_ref):
        current = affine_offset(oracle_raw, nhat_ref, period_ref, gamma_field)
        snap = placement_error(current, offset_ref, period_ref)
        if np.isfinite(snap):
            shift_to_band = parent_frame_shift(
                nhat_ref, period_ref, gamma_field, fraction=snap / period_ref
            )
            oracle_center = np.mod(oracle_raw + shift_to_band, L)
        else:
            snap = 0.0

    # Site selection. The scalar selector is the trace of the harmonic
    # propensity tensor; softness_proxy is still computed on the same parent as
    # the baseline, so one table shows both pointers' choices.
    report = selector_report(pos, diam, L, selector=str(selector), r_cg=r_cg)
    targeted_center = report["sites"]["high_center"].copy()
    low_center = report["sites"]["low_center"].copy()
    selector_columns = report["columns"]

    shift = parent_frame_shift(nhat_ref, period_ref, gamma_field, fraction=0.5)
    displaced_center = np.mod(oracle_center + shift, L)
    random_center = stratified_sites(L, 1, 0.0, seed=int(e_seed) + 7)[0].copy()

    centers = {
        "oracle": oracle_center,
        "targeted_proxy": targeted_center,
        "displaced": displaced_center,
        "matched_random": random_center,
        "low_score": low_center,
    }

    identity_prov = apply_null_jitter(pos, L, delta=0.0, seed=int(e_seed))[1]
    row = {
        "arm": REFERENCE_ARM,
        "arm_rep": 0,
        "parent_index": int(index),
        "parent_id": str(rec["parent_id"]),
        "parent_seed": int(seed),
        "n": int(n),
        "T_prep": float(T_prep),
        "n_sweeps_equil": int(n_sweeps_equil),
        "n_sweeps_prod": int(n_sweeps_prod),
        "gamma_max": float(gamma_max),
        "dgamma": float(dgamma),
        "dose": float(dose),
        "u_inherent_before": float(rec["u_inherent"]),
        "pressure_before": float(rec["pressure"]),
        "u_edited_raw": float(rec["u_inherent"]),
        "du_edit_raw": 0.0,
        "equilibrated": bool(rec["equilibrated"]),
        "drift_z": float(rec["drift_z"]),
        "is_oracle": False,
        "uses_future_information": False,
        "basin_changed": False,
        "oracle_snap_along_normal": float(snap),
        "wall_seconds": float(time.perf_counter() - t0),
    }
    row.update(selector_columns)
    row.update(_edit_columns(identity_prov))
    row.update(run["observables"])
    for key in (
        "u_inherent_after",
        "pressure_after",
        "minimize_fmax",
        "shear_modulus",
        "peak_stress",
        "gamma_at_max_drop",
        "n_unconverged",
        "worst_fmax",
        "band_field_source",
        "band_normal_own_x",
        "band_normal_own_y",
        "band_period_own",
        "band_offset_own",
        "band_snr_own",
    ):
        row[key] = run[key]
    row["du_inherent"] = 0.0
    row["band_normal_ref_x"] = float(nhat_ref[0])
    row["band_normal_ref_y"] = float(nhat_ref[1])
    row["band_period_ref"] = period_ref
    row["band_offset_ref"] = offset_ref
    row["band_snr_ref"] = snr_ref
    row["intended_offset"] = offset_ref
    row["measured_offset"] = offset_ref
    row["measured_snr_ref_family"] = snr_ref
    row["placement_error"] = 0.0
    row["abs_placement_error"] = 0.0

    return {
        "row": row,
        "pos": pos,
        "diam": diam,
        "L": L,
        "parent_id": str(rec["parent_id"]),
        "parent_index": int(index),
        "parent_seed": int(seed),
        "u_inherent_before": float(rec["u_inherent"]),
        "pressure_before": float(rec["pressure"]),
        "equilibrated": bool(rec["equilibrated"]),
        "drift_z": float(rec["drift_z"]),
        "nhat_ref": nhat_ref,
        "period_ref": period_ref,
        "offset_ref": offset_ref,
        "snr_ref": snr_ref,
        "gamma_field": gamma_field,
        "centers": centers,
        "edit_seed": int(e_seed),
        "oracle_snap_along_normal": float(snap),
        "selector_columns": dict(selector_columns),
    }


# --------------------------------------------------------------------------- #
# Stage 2: one arm on one parent
# --------------------------------------------------------------------------- #


def _run_arm(job) -> dict:
    """Module-level, picklable stage-2 worker (macOS spawn: no pool at import)."""
    (
        payload,
        arm,
        rep,
        n,
        T_prep,
        n_sweeps_equil,
        n_sweeps_prod,
        gamma_max,
        dgamma,
        ftol,
        flow_window,
        dose,
        r_pert,
        target_norm,
        null_delta,
    ) = job
    t0 = time.perf_counter()
    pos = np.ascontiguousarray(payload["pos"], dtype=np.float64)
    diam = np.ascontiguousarray(payload["diam"], dtype=np.float64)
    L = float(payload["L"])
    e_seed = int(payload["edit_seed"])

    if arm == "null":
        edited, prov = apply_null_jitter(
            pos, L, delta=float(null_delta), seed=e_seed + 1 + int(rep)
        )
        intended_offset = float(payload["offset_ref"])
    elif arm in PLACED_ARMS:
        center = np.asarray(payload["centers"][arm], dtype=np.float64)
        edited, prov = apply_matched_shell_edit(
            pos,
            L,
            center,
            delta=float(dose),
            r_pert=float(r_pert),
            seed=e_seed,
            target_norm=float(target_norm),
        )
        intended_offset = affine_offset(
            center,
            payload["nhat_ref"],
            float(payload["period_ref"]),
            float(payload["gamma_field"]),
        )
    else:
        raise ValueError(f"unknown arm {arm!r}")

    u_raw = _raw_edit_energy(edited, diam, L, n)
    run = _shear_and_phenotype(
        edited,
        diam,
        L,
        gamma_max=gamma_max,
        dgamma=dgamma,
        ftol=ftol,
        flow_window=flow_window,
    )

    # Placement error is only meaningful inside one common stripe family, so the
    # edited run's band is re-measured in the REFERENCE parent's family rather
    # than in its own best-ranked family (which is also recorded, as *_own).
    _, period_ref, measured_offset, measured_snr = band_phase(
        run["acc"],
        run["pos_field"],
        L,
        run["gamma_field"],
        nhat=payload["nhat_ref"],
        period=float(payload["period_ref"]),
    )
    err = placement_error(intended_offset, measured_offset, period_ref)

    row = {
        "arm": str(arm),
        "arm_rep": int(rep),
        "parent_index": int(payload["parent_index"]),
        "parent_id": str(payload["parent_id"]),
        "parent_seed": int(payload["parent_seed"]),
        "n": int(n),
        "T_prep": float(T_prep),
        "n_sweeps_equil": int(n_sweeps_equil),
        "n_sweeps_prod": int(n_sweeps_prod),
        "gamma_max": float(gamma_max),
        "dgamma": float(dgamma),
        "dose": float(dose),
        "u_inherent_before": float(payload["u_inherent_before"]),
        "pressure_before": float(payload["pressure_before"]),
        "u_edited_raw": float(u_raw),
        "du_edit_raw": float(u_raw - float(payload["u_inherent_before"])),
        "equilibrated": bool(payload["equilibrated"]),
        "drift_z": float(payload["drift_z"]),
        "is_oracle": bool(arm in ORACLE_ARMS),
        "uses_future_information": bool(ARM_USES_FUTURE_INFORMATION[arm]),
        "oracle_snap_along_normal": float(payload["oracle_snap_along_normal"]),
        "wall_seconds": float(time.perf_counter() - t0),
    }
    row.update(payload["selector_columns"])
    row.update(_edit_columns(prov))
    row.update(run["observables"])
    for key in (
        "u_inherent_after",
        "pressure_after",
        "minimize_fmax",
        "shear_modulus",
        "peak_stress",
        "gamma_at_max_drop",
        "n_unconverged",
        "worst_fmax",
        "band_field_source",
        "band_normal_own_x",
        "band_normal_own_y",
        "band_period_own",
        "band_offset_own",
        "band_snr_own",
    ):
        row[key] = run[key]
    row["du_inherent"] = float(
        row["u_inherent_after"] - float(payload["u_inherent_before"])
    )
    row["basin_changed"] = bool(abs(row["du_inherent"]) > BASIN_TOL)
    row["band_normal_ref_x"] = float(payload["nhat_ref"][0])
    row["band_normal_ref_y"] = float(payload["nhat_ref"][1])
    row["band_period_ref"] = float(payload["period_ref"])
    row["band_offset_ref"] = float(payload["offset_ref"])
    row["band_snr_ref"] = float(payload["snr_ref"])
    row["intended_offset"] = float(intended_offset)
    row["measured_offset"] = float(measured_offset)
    row["measured_snr_ref_family"] = float(measured_snr)
    row["placement_error"] = float(err)
    row["abs_placement_error"] = float(abs(err)) if np.isfinite(err) else float("nan")
    return row


# --------------------------------------------------------------------------- #
# Verification
# --------------------------------------------------------------------------- #


def verify_magnitude_matched(
    df: pd.DataFrame, *, arms: Sequence[str] = PLACED_ARMS, rtol: float = 1e-9
) -> dict:
    """Numerically verify that the edit magnitude is equal across ``arms``.

    Checks, per parent, the *realised* total displacement norm and the nominal
    amplitude; returns the worst relative spread rather than assuming a match.
    """
    sub = df[df["arm"].isin(list(arms))]
    worst_norm = 0.0
    worst_amp = 0.0
    per_parent = {}
    for pid, grp in sub.groupby("parent_id"):
        norms = grp["total_disp_norm"].to_numpy(dtype=float)
        amps = grp["edit_amplitude"].to_numpy(dtype=float)
        if len(norms) == 0:
            continue
        mean_norm = float(np.mean(norms))
        spread_norm = (
            float(norms.max() - norms.min()) / mean_norm if mean_norm > 0 else 0.0
        )
        mean_amp = float(np.mean(amps))
        spread_amp = (
            float(amps.max() - amps.min()) / mean_amp if mean_amp > 0 else 0.0
        )
        per_parent[str(pid)] = {
            "n_arms": int(len(norms)),
            "total_disp_norm_mean": mean_norm,
            "total_disp_norm_rel_spread": spread_norm,
            "amplitude_rel_spread": spread_amp,
        }
        worst_norm = max(worst_norm, spread_norm)
        worst_amp = max(worst_amp, spread_amp)
    return {
        "arms": tuple(arms),
        "rtol": float(rtol),
        "worst_total_disp_norm_rel_spread": float(worst_norm),
        "worst_amplitude_rel_spread": float(worst_amp),
        "matched": bool(worst_norm <= rtol and worst_amp <= rtol),
        "per_parent": per_parent,
    }


def _verify_quantity_matched(
    df: pd.DataFrame,
    column: str,
    *,
    arms: Sequence[str],
    rtol: float,
    label: str,
) -> dict:
    """Shared body of the three matching verifiers.

    Reports the ACHIEVED per-parent relative spread of ``column`` across
    ``arms`` -- the same figure of merit ``magnitude_rel_spread`` already
    reports for the displacement norm -- and refuses to call the set matched if
    any arm's amplitude solve failed to converge, because an unmatched arm
    reported as matched is the exact failure mode the whole exercise exists to
    prevent.
    """
    if column not in df.columns:
        return {
            "matching": label,
            "quantity": column,
            "arms": tuple(arms),
            "rtol": float(rtol),
            "worst_rel_spread": float("nan"),
            "n_parents": 0,
            "n_solves_failed": 0,
            "matched": False,
            "reason": f"column {column!r} is absent",
            "per_parent": {},
        }
    sub = df[df["arm"].isin(list(arms))]
    worst = 0.0
    per_parent = {}
    for pid, grp in sub.groupby("parent_id"):
        v = grp[column].to_numpy(dtype=float)
        v = v[np.isfinite(v)]
        if v.size == 0:
            continue
        mean = float(np.mean(v))
        spread = float(v.max() - v.min()) / abs(mean) if abs(mean) > 0.0 else float("inf")
        per_parent[str(pid)] = {
            "n_arms": int(v.size),
            f"{column}_mean": mean,
            f"{column}_rel_spread": spread,
        }
        worst = max(worst, spread)
    failed = 0
    if "amplitude_solve_converged" in sub.columns:
        conv = sub["amplitude_solve_converged"].to_numpy()
        failed = int(np.count_nonzero(~conv.astype(bool)))
    return {
        "matching": label,
        "quantity": column,
        "arms": tuple(arms),
        "rtol": float(rtol),
        "worst_rel_spread": float(worst),
        "n_parents": int(len(per_parent)),
        "n_solves_failed": failed,
        "matched": bool(worst <= float(rtol) and failed == 0 and per_parent),
        "reason": "",
        "per_parent": per_parent,
    }


def verify_energy_matched(
    df: pd.DataFrame,
    *,
    arms: Sequence[str] = ("stiff", "soft", "displaced"),
    rtol: float = AMPLITUDE_SOLVE_RTOL,
) -> dict:
    """Numerically verify that ``du_inherent`` is equal across ``arms``.

    The mirror of :func:`verify_magnitude_matched` for the inherent-energy
    matching, reporting the achieved spread rather than assuming a match. The
    crossed arm is deliberately NOT in the default arm set: it is matched to
    :data:`CROSSED_ENERGY_FACTOR` times the target, so including it would report
    a 100% spread that is by design.
    """
    return _verify_quantity_matched(
        df, "du_inherent", arms=arms, rtol=rtol, label="inherent_energy"
    )


def verify_dipole_matched(
    df: pd.DataFrame,
    *,
    arms: Sequence[str] = ("stiff", "soft", "displaced"),
    rtol: float = AMPLITUDE_SOLVE_RTOL,
) -> dict:
    """Numerically verify that the far-field elastic dipole is equal across arms.

    The mirror of :func:`verify_magnitude_matched` for the dipole matching. This
    is the physically correct invariant of the three: two edits with the same
    dipole are indistinguishable to the rest of the solid at long range.
    """
    return _verify_quantity_matched(
        df, "dipole_frobenius", arms=arms, rtol=rtol, label="dipole"
    )


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #


def sigma_within(
    df: pd.DataFrame, *, columns: Sequence[str] = OBSERVABLES, arm: str = "null"
) -> dict:
    """Pooled within-parent standard deviation, computed from the NULL arm only.

    This is the denominator ``sigma_within`` that the frozen 0.50-pooled-SD
    primary endpoint is stated in. Variances are pooled across parents weighted
    by degrees of freedom, so a parent with a single usable null replicate
    contributes nothing rather than contributing a zero.
    """
    if "arm" not in df.columns:
        raise KeyError("df must have an 'arm' column")
    null = df[df["arm"] == arm]
    out: dict[str, float] = {}
    for key in columns:
        if key not in df.columns:
            out[str(key)] = float("nan")
            continue
        variances, dof = [], []
        for _, grp in null.groupby("parent_id"):
            v = grp[key].to_numpy(dtype=float)
            v = v[np.isfinite(v)]
            if len(v) > 1:
                variances.append(float(v.var(ddof=1)))
                dof.append(len(v) - 1)
        if variances:
            out[str(key)] = float(
                math.sqrt(float(np.average(variances, weights=dof)))
            )
        else:
            out[str(key)] = float("nan")
    return out


def _reference_map(df: pd.DataFrame, key: str) -> dict:
    ref = df[df["arm"] == REFERENCE_ARM]
    return {
        str(pid): float(grp[key].to_numpy(dtype=float)[0])
        for pid, grp in ref.groupby("parent_id")
        if len(grp)
    }


def between_parent_sd(df: pd.DataFrame, *, columns: Sequence[str] = OBSERVABLES) -> dict:
    """Between-parent SD of each observable over the unedited reference runs.

    This is the *pooled between-glass* spread the frozen "0.50 pooled SD"
    threshold is most naturally read as, and it is the fallback normalisation
    when ``sigma_within`` collapses to round-off.
    """
    ref = df[df["arm"] == REFERENCE_ARM]
    out = {}
    for k in columns:
        if k not in df.columns:
            out[str(k)] = float("nan")
            continue
        v = ref[k].to_numpy(dtype=float)
        v = v[np.isfinite(v)]
        out[str(k)] = float(v.std(ddof=1)) if v.size > 1 else float("nan")
    return out


def sigma_within_usable(
    sw: dict, between: dict, ref_scale: dict, *, floor_rel: float = SIGMA_WITHIN_FLOOR_REL
) -> dict:
    """Which observables have a usable within-parent denominator.

    An observable is unusable when its within-parent SD is below
    ``floor_rel`` times its natural scale (the between-parent SD where that is
    defined, otherwise the magnitude of the reference value). At that point the
    null replicates have not diverged at all and the SD is float64 round-off on
    a deterministic trajectory; dividing by it would manufacture effect sizes of
    order 1e7 out of nothing.
    """
    out = {}
    for k, sd in sw.items():
        scale = between.get(k, float("nan"))
        if not np.isfinite(scale) or scale <= 0.0:
            scale = abs(float(ref_scale.get(k, float("nan"))))
        thr = float(floor_rel) * scale if np.isfinite(scale) and scale > 0.0 else 0.0
        out[str(k)] = bool(np.isfinite(sd) and sd > 0.0 and sd > thr)
    return out


def selector_provenance(df: pd.DataFrame) -> dict:
    """Which pointer produced this table. Fails closed if the table cannot say.

    A placement table whose rows do not name their selector is uninterpretable
    -- the whole point of the pilot is which pointer was used -- so a missing
    column is an error rather than a default.
    """
    if "selector" not in df.columns:
        raise KeyError(
            "df has no 'selector' column: the site-selection score is a "
            "recorded parameter of every row, and a table that does not name "
            "it cannot be attributed to a pointer"
        )
    present = tuple(sorted({str(v) for v in df["selector"]}))
    unknown = [name for name in present if name not in SELECTORS]
    if unknown:
        raise ValueError(f"table names unknown selectors {tuple(unknown)}")

    def _column(key, cast):
        if key not in df.columns:
            return None
        values = df[key].to_numpy()
        return cast(values[0]) if len(values) else None

    rho = float("nan")
    if "selector_vs_baseline_spearman" in df.columns:
        v = df["selector_vs_baseline_spearman"].to_numpy(dtype=float)
        v = v[np.isfinite(v)]
        rho = float(v.mean()) if v.size else float("nan")
    changed = float("nan")
    if "selector_changes_site" in df.columns:
        c = df["selector_changes_site"].to_numpy()
        changed = float(np.mean(c.astype(float))) if c.size else float("nan")
    return {
        "selectors_present": present,
        "selector": present[0] if len(present) == 1 else "MIXED",
        "is_directional": (
            bool(SELECTOR_IS_DIRECTIONAL[present[0]]) if len(present) == 1 else None
        ),
        "source": SELECTOR_SOURCE[present[0]] if len(present) == 1 else "MIXED",
        "description": (
            SELECTOR_DESCRIPTION[present[0]] if len(present) == 1 else "MIXED"
        ),
        "baseline_selector": _column("baseline_selector", str) or BASELINE_SELECTOR,
        "mean_spearman_vs_baseline": rho,
        "fraction_of_rows_where_selector_moved_the_site": changed,
        "measured_spearman_vs_early_plasticity": dict(MEASURED_SELECTOR_SPEARMAN),
    }


def summarize_placement_pilot(df: pd.DataFrame, *, seed: int = 0) -> dict:
    """Compute every number the pilot exists to produce."""
    selector_info = selector_provenance(df)
    sw = sigma_within(df)
    covariates = (
        "u_inherent_after",
        "pressure_after",
        "shear_modulus",
        "peak_stress",
        "du_inherent",
        "n_affected",
        "total_disp_norm",
        "rms_displacement",
    )
    sw_cov = sigma_within(df, columns=covariates)

    arms_present = [a for a in (REFERENCE_ARM, *ARMS) if (df["arm"] == a).any()]

    refs = {k: _reference_map(df, k) for k in OBSERVABLES}
    between = between_parent_sd(df)
    ref_scale = {
        k: float(np.nanmean(list(refs[k].values()))) if refs[k] else float("nan")
        for k in OBSERVABLES
    }
    usable = sigma_within_usable(sw, between, ref_scale)

    # Signed shifts relative to the same parent's unedited reference run, in
    # three flavours: raw units, sigma_within units (only where usable), and
    # between-parent SD units (always defined for >= 2 parents).
    raw_shifts: dict[str, dict[str, list[float]]] = {a: {} for a in arms_present}
    shifts: dict[str, dict[str, list[float]]] = {a: {} for a in arms_present}
    brittle_shift: dict[str, list[float]] = {a: [] for a in arms_present}
    brittle_between: dict[str, list[float]] = {a: [] for a in arms_present}
    by_parent: dict[tuple[str, str], list[float]] = {}
    for _, row in df.iterrows():
        arm = str(row["arm"])
        pid = str(row["parent_id"])
        terms, terms_between = [], []
        for k in OBSERVABLES:
            ref = refs[k].get(pid, float("nan"))
            val = float(row[k]) if k in row else float("nan")
            if not (np.isfinite(ref) and np.isfinite(val)):
                continue
            delta = SIGNS[k] * (val - ref)
            raw_shifts[arm].setdefault(k, []).append(float(delta))
            sd = sw.get(k, float("nan"))
            if usable.get(k, False):
                z = delta / sd
                shifts[arm].setdefault(k, []).append(float(z))
                terms.append(float(z))
            sd_b = between.get(k, float("nan"))
            if np.isfinite(sd_b) and sd_b > 0.0:
                terms_between.append(float(delta / sd_b))
        brittle_shift[arm].append(float(np.mean(terms)) if terms else float("nan"))
        value_between = float(np.mean(terms_between)) if terms_between else float("nan")
        brittle_between[arm].append(value_between)
        by_parent.setdefault((arm, pid), []).append(value_between)

    def _mean(values):
        v = np.asarray(values, dtype=float)
        v = v[np.isfinite(v)]
        return float(v.mean()) if v.size else float("nan")

    def _sd(values):
        v = np.asarray(values, dtype=float)
        v = v[np.isfinite(v)]
        return float(v.std(ddof=1)) if v.size > 1 else float("nan")

    per_arm_shift = {
        a: {k: _mean(vals) for k, vals in shifts[a].items()} for a in arms_present
    }
    per_arm_raw = {
        a: {k: _mean(vals) for k, vals in raw_shifts[a].items()} for a in arms_present
    }
    per_arm_brittle = {a: _mean(brittle_shift[a]) for a in arms_present}
    per_arm_brittle_sd = {a: _sd(brittle_shift[a]) for a in arms_present}
    per_arm_between = {a: _mean(brittle_between[a]) for a in arms_present}
    per_arm_between_sd = {a: _sd(brittle_between[a]) for a in arms_present}

    def _fraction(table, key):
        base = table.get(key, float("nan"))
        out = {}
        for a in arms_present:
            if a == REFERENCE_ARM:
                continue
            if np.isfinite(base) and abs(base) > 0.0:
                out[a] = float(table[a] / base)
            else:
                out[a] = float("nan")
        return out

    fraction_of_oracle = _fraction(per_arm_brittle, "oracle")
    fraction_of_oracle_between = _fraction(per_arm_between, "oracle")

    basin = {}
    for a in arms_present:
        if "basin_changed" not in df.columns:
            continue
        v = df.loc[df["arm"] == a, "basin_changed"].to_numpy()
        basin[a] = float(np.mean(v.astype(float))) if v.size else float("nan")

    # Paired contrasts: the within-parent difference of two arms, in
    # between-glass SD units, with the parent count the observed effect would
    # need. This is the number that actually sizes the confirmatory design, and
    # it is available whether or not sigma_within survives.
    parents = sorted({str(p) for p in df["parent_id"]})
    paired = {}
    for a, b in PAIRED_CONTRASTS:
        if a not in arms_present or b not in arms_present:
            continue
        diffs = []
        for pid in parents:
            va = by_parent.get((a, pid))
            vb = by_parent.get((b, pid))
            if not va or not vb:
                continue
            d_a, d_b = float(np.mean(va)), float(np.mean(vb))
            if np.isfinite(d_a) and np.isfinite(d_b):
                diffs.append(d_a - d_b)
        arr = np.asarray(diffs, dtype=float)
        mean = float(arr.mean()) if arr.size else float("nan")
        sd = float(arr.std(ddof=1)) if arr.size > 1 else float("nan")
        need = float("nan")
        if np.isfinite(mean) and abs(mean) > 0.0 and np.isfinite(sd) and sd > 0.0:
            need = float(math.ceil((POWER_Z_SUM * sd / abs(mean)) ** 2))
        paired[f"{a}_minus_{b}"] = {
            "n_parents": int(arr.size),
            "mean": mean,
            "sd": sd,
            "cohen_d": float(mean / sd) if np.isfinite(sd) and sd > 0.0 else float("nan"),
            "n_parents_for_80pct_power": need,
        }

    covariate_table = {}
    for c in covariates:
        if c not in df.columns:
            continue
        stats = {}
        for a in arms_present:
            v = df.loc[df["arm"] == a, c].to_numpy(dtype=float)
            v = v[np.isfinite(v)]
            stats[a] = {
                "mean": float(v.mean()) if v.size else float("nan"),
                "sd": float(v.std(ddof=1)) if v.size > 1 else float("nan"),
                "n": int(v.size),
            }
        placed = [
            stats[a]["mean"] for a in PLACED_ARMS if a in stats and np.isfinite(stats[a]["mean"])
        ]
        span = float(max(placed) - min(placed)) if len(placed) > 1 else float("nan")
        sd_null = sw_cov.get(c, float("nan"))
        covariate_table[c] = {
            "per_arm": stats,
            "placed_arm_mean_span": span,
            "sigma_within_null": float(sd_null),
            "span_in_sigma_within": (
                float(span / sd_null)
                if np.isfinite(span) and np.isfinite(sd_null) and sd_null > 0.0
                else float("nan")
            ),
        }

    placement = {}
    for a in arms_present:
        v = df.loc[df["arm"] == a, "abs_placement_error"].to_numpy(dtype=float)
        v = v[np.isfinite(v)]
        s = df.loc[df["arm"] == a, "placement_error"].to_numpy(dtype=float)
        s = s[np.isfinite(s)]
        placement[a] = {
            "n": int(v.size),
            "mean_abs": float(v.mean()) if v.size else float("nan"),
            "median_abs": float(np.median(v)) if v.size else float("nan"),
            "max_abs": float(v.max()) if v.size else float("nan"),
            "rms": float(np.sqrt((s * s).mean())) if s.size else float("nan"),
        }
    chance = chance_placement_error(
        df.loc[df["arm"] != REFERENCE_ARM, "band_period_ref"].to_numpy(dtype=float),
        seed=seed,
    )

    return {
        "pipeline_is_deterministic": PIPELINE_IS_DETERMINISTIC,
        "null_jitter": NULL_JITTER,
        "selector": selector_info,
        "dose": float(df["dose"].iloc[0]) if len(df) else float("nan"),
        "n_parents": int(df["parent_id"].nunique()),
        "n_runs": int(len(df)),
        "arms_present": tuple(arms_present),
        "oracle_arms": ORACLE_ARMS,
        "arm_uses_future_information": {
            a: bool(ARM_USES_FUTURE_INFORMATION[a]) for a in arms_present
        },
        "sigma_within": sw,
        "sigma_within_usable": usable,
        "sigma_within_any_usable": bool(any(usable.values())),
        "between_parent_sd": between,
        "sigma_within_covariates": sw_cov,
        "basin_changed_fraction": basin,
        "per_arm_shift_raw": per_arm_raw,
        "per_arm_shift_sigma": per_arm_shift,
        "brittle_shift_sigma": per_arm_brittle,
        "brittle_shift_sigma_sd": per_arm_brittle_sd,
        "brittle_shift_between": per_arm_between,
        "brittle_shift_between_sd": per_arm_between_sd,
        "fraction_of_oracle_between": fraction_of_oracle_between,
        "paired_contrasts": paired,
        "fraction_of_oracle": fraction_of_oracle,
        "covariates": covariate_table,
        "placement_error": placement,
        "chance_placement_error": chance,
        "magnitude": verify_magnitude_matched(df),
        "n_unconverged_total": int(
            np.nansum(df["n_unconverged"].to_numpy(dtype=float))
        )
        if "n_unconverged" in df.columns
        else 0,
    }


def _fmt(value, width: int = 12, prec: int = 4) -> str:
    """Right-aligned fixed-point, falling back to exponent form when it would
    otherwise overflow the column and collide with its neighbour."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value).rjust(width)
    if not np.isfinite(v):
        return "nan".rjust(width)
    text = f"{v:.{prec}f}"
    if len(text) > width - 1 or (v != 0.0 and abs(v) < 10.0 ** (-prec)):
        text = f"{v:.{max(prec - 2, 2)}e}"
    return text.rjust(width)


def write_placement_summary(df: pd.DataFrame, path, *, seed: int = 0) -> str:
    """Write the plain-text pilot report and return its text."""
    s = summarize_placement_pilot(df, seed=seed)
    arms = [a for a in s["arms_present"] if a != REFERENCE_ARM]
    lines: list[str] = []
    add = lines.append

    add("# Placement pilot: oracle ceiling, within-parent noise floor, placement error")
    add("")
    add("Produced by codimension.perturb.placement.run_placement_pilot. PILOT / EXPLORATORY.")
    add("Artifact: results/placement_pilot.parquet (produced_by=placement_pilot).")
    add(
        f"{s['n_parents']} parents, {s['n_runs']} AQS runs, dose = {s['dose']:.4g} "
        f"(supra-primary, pilot only)."
    )
    add("")
    sel = s["selector"]
    add("## 0a. SELECTOR: which pointer chose where the targeted edit went")
    add("")
    add(f"selector          : {sel['selector']}")
    add(f"source            : {sel['source']}")
    add(f"directional       : {sel['is_directional']}")
    add(f"definition        : {sel['description']}")
    add(f"baseline selector : {sel['baseline_selector']}")
    add(
        "mean rank corr with baseline over parents : "
        f"{_fmt(sel['mean_spearman_vs_baseline'], 10, 4).strip()}"
    )
    add(
        "fraction of rows where the selector moved the site off the baseline's : "
        f"{_fmt(sel['fraction_of_rows_where_selector_moved_the_site'], 8, 3).strip()}"
    )
    add("")
    add("Measured Spearman against early plastic activity, same glass and target:")
    for name, value in sel["measured_spearman_vs_early_plasticity"].items():
        add(f"  {name:<20}{_fmt(value, 10, 4)}")
    add("")
    add("The `targeted_proxy` arm is placed at the MAXIMUM and `low_score` at the")
    add("MINIMUM of the coarse-grained selector above. softness_proxy is retained and")
    add("computed on every parent as the BASELINE pointer, never deleted, so this one")
    add("table shows what the old pointer would have chosen. For a DIRECTIONAL")
    add("selector the minimum is the site most compliant to the opposite sign of the")
    add("loading, not the least soft site; read `low_score` accordingly.")
    add("")
    add("## 0. Determinism and how the null arm is built")
    add("")
    add("The parent -> phenotype pipeline is FULLY DETERMINISTIC: prepare_parent is")
    add("seeded, FIRE is a deterministic descent, and aqs_shear takes no seed at all.")
    add("Repeated re-runs of one parent are bitwise identical, so a null arm built from")
    add("re-runs would report sigma_within = 0 exactly and would be useless.")
    add(f"The null arm therefore applies a global COM-conserving Gaussian jitter of RMS")
    add(f"{s['null_jitter']:.1e} diameters, with a different seed per replicate. That is")
    add("~8 orders of magnitude below any structural length and leaves u_inherent")
    add("unchanged to float64 round-off, so it is physically meaningless by construction;")
    add("because AQS plasticity is chaotic it can nonetheless decorrelate the avalanche")
    add("sequence. Whether it actually did so at these settings is an empirical question,")
    add("answered in section 1.")
    add("")
    add("## 1. sigma_within: within-parent SD of each observable, NULL ARM ONLY")
    add("")
    add(
        f"{'observable':<16}{'sigma_within':>14}{'between_sd':>14}"
        f"{'ratio':>12}{'usable':>8}{'sign':>6}"
    )
    for k in OBSERVABLES:
        sd = s["sigma_within"][k]
        bt = s["between_parent_sd"][k]
        ratio = (
            float(sd / bt)
            if np.isfinite(sd) and np.isfinite(bt) and bt > 0.0
            else float("nan")
        )
        add(
            f"{k:<16}{_fmt(sd, 14, 6)}{_fmt(bt, 14, 6)}{_fmt(ratio, 12, 4)}"
            f"{str(s['sigma_within_usable'][k]):>8}{SIGNS[k]:>6}"
        )
    add("")
    add("sigma_within is the denominator the frozen '0.50 pooled SD' primary endpoint is")
    add("stated in; nothing else in the project has measured it. between_sd is the")
    add("between-parent SD of the same observable over the unedited reference runs, i.e.")
    add("the between-glass spread, shown so the two can be compared directly. 'usable'")
    add(f"is False when sigma_within < {SIGMA_WITHIN_FLOOR_REL:.0e} x its natural scale:")
    add("at that point the null replicates never diverged and the number is float64")
    add("round-off on a deterministic trajectory, not a noise floor.")
    add("")
    if not s["sigma_within_any_usable"]:
        add("!! NO OBSERVABLE HAS A USABLE sigma_within AT THESE SETTINGS.")
        add("!! The null replicates did not diverge: a 1e-8 perturbation is not amplified")
        add("!! to a measurable phenotype difference over this strain window, so the AQS")
        add("!! pipeline is effectively deterministic WITHIN a parent, not merely")
        add("!! reproducible. Consequences, in order of importance:")
        add("!!   1. There is no protocol noise in the paired design. The within-parent")
        add("!!      denominator is set entirely by PLACEMENT variance, which is what the")
        add("!!      matched_random arm measures across parents (section 2, 'sd' column).")
        add("!!   2. The frozen 0.50-pooled-SD threshold must therefore be read against a")
        add("!!      between-glass pooled SD (between_sd above), not a replicate SD.")
        add("!!   3. To obtain a genuine chaotic-divergence floor, re-run the null arm at")
        add("!!      a larger documented jitter, or over a longer strain window; the floor")
        add("!!      grows with the jitter amplitude until it saturates, so it must be")
        add("!!      reported together with the amplitude that produced it.")
        add("!! Section 2 below is therefore reported in between-glass SD units.")
        add("")
    add("## 2. Arm effects, signed so that positive = more brittle")
    add("")
    add("Relative to the same parent's unedited reference run, averaged over the seven")
    add("observables. Two normalisations: sigma_within (section 1, blank where unusable)")
    add("and the between-parent SD of the reference runs.")
    add("")
    add(
        f"{'arm':<16}{'shift/sigma_w':>15}{'sd':>12}{'shift/between':>15}"
        f"{'sd':>12}{'basin_chg':>11}{'future':>8}"
    )
    for a in arms:
        add(
            f"{a:<16}{_fmt(s['brittle_shift_sigma'][a], 15, 4)}"
            f"{_fmt(s['brittle_shift_sigma_sd'][a], 12, 4)}"
            f"{_fmt(s['brittle_shift_between'][a], 15, 4)}"
            f"{_fmt(s['brittle_shift_between_sd'][a], 12, 4)}"
            f"{_fmt(s['basin_changed_fraction'].get(a, float('nan')), 11, 2)}"
            f"{str(s['arm_uses_future_information'][a]):>8}"
        )
    add("")
    add("basin_chg is the fraction of runs in which the edit actually changed the")
    add(f"inherent structure (|du_inherent| > {BASIN_TOL:.0e} per particle).")
    add("")
    placed_basin = [
        s["basin_changed_fraction"][a]
        for a in PLACED_ARMS
        if a in s["basin_changed_fraction"]
        and np.isfinite(s["basin_changed_fraction"][a])
    ]
    if placed_basin and float(np.mean(placed_basin)) < 0.5:
        add("!! THE EDIT WAS ELASTICALLY REVERSIBLE IN MOST PLACED RUNS.")
        add(f"!! Mean basin_chg over the placed arms is {float(np.mean(placed_basin)):.2f}.")
        add("!! FIRE returned the edited configuration to the SAME inherent structure, so")
        add("!! the entire downstream AQS trajectory is unchanged and no arm CAN differ")
        add("!! from any other. This pilot has therefore measured the DOSE, not placement.")
        add(f"!! Re-run at a larger dose (the current dose is {s['dose']:.3g}; the measured")
        add("!! reversibility threshold for this edit is between 0.30 and 0.50) before")
        add("!! drawing any conclusion about where an edit should be placed.")
        add("")
    add("## 2b. Paired contrasts and the parent count they need")
    add("")
    add("Within-parent differences of the arm effects, in between-glass SD units, with")
    add("the number of parents a two-sided paired t-test would need for 80% power at")
    add("alpha = 0.05 (normal approximation, so a floor rather than an exact number).")
    add("The first row is the project's registered primary contrast.")
    add("")
    add(
        f"{'contrast':<34}{'mean':>11}{'sd':>11}{'cohen_d':>10}"
        f"{'n_for_80%':>11}{'parents':>9}"
    )
    for name, entry in s["paired_contrasts"].items():
        add(
            f"{name:<34}{_fmt(entry['mean'], 11, 4)}{_fmt(entry['sd'], 11, 4)}"
            f"{_fmt(entry['cohen_d'], 10, 3)}"
            f"{_fmt(entry['n_parents_for_80pct_power'], 11, 0)}"
            f"{entry['n_parents']:>9}"
        )
    add("")
    add("This is the calculation the design doc asked for: sigma_within cannot size the")
    add("paired design if it collapses to round-off, but the across-parent SD of the")
    add("paired DIFFERENCE always can, and it is what a mixed model with (1 | parent)")
    add("effectively uses. Read n_for_80% against the design floor of 30 paired parents.")
    add("")
    add("ORACLE ARM: the 'oracle' arm places the edit at the band location measured in")
    add("a prior unedited shear of the SAME parent. It uses information from the future")
    add("and can never appear in a frozen predictor. It is a CEILING, not a candidate")
    add("rule. The 'displaced' arm reads the band NORMAL and centre from the same")
    add("reference run and is likewise flagged uses_future_information=True; that is")
    add("legitimate for a control whose purpose is to be the same edit in the wrong place.")
    add("")
    add("Fraction of the oracle effect captured:")
    add(f"  {'arm':<16}{'in sigma_w':>13}{'in between_sd':>15}")
    for a in arms:
        if a == "oracle":
            continue
        add(
            f"  {a:<16}{_fmt(s['fraction_of_oracle'][a], 13, 4)}"
            f"{_fmt(s['fraction_of_oracle_between'][a], 15, 4)}"
        )
    add("")
    add("## 3. Per-observable arm effects")
    add("")
    add("Raw units (always defined):")
    add(f"{'observable':<16}" + "".join(f"{a[:13]:>14}" for a in arms))
    for k in OBSERVABLES:
        add(
            f"{k:<16}"
            + "".join(
                _fmt(s["per_arm_shift_raw"][a].get(k, float("nan")), 14, 4)
                for a in arms
            )
        )
    add("")
    add("In sigma_within units (blank where sigma_within is unusable):")
    add(f"{'observable':<16}" + "".join(f"{a[:13]:>14}" for a in arms))
    for k in OBSERVABLES:
        add(
            f"{k:<16}"
            + "".join(
                _fmt(s["per_arm_shift_sigma"][a].get(k, float("nan")), 14, 3)
                for a in arms
            )
        )
    add("")
    add("## 4. Covariate matching across arms")
    add("")
    add("span = max-min of the arm means over the five magnitude-matched arms; the last")
    add("column expresses that span in units of the covariate's own null-arm")
    add("sigma_within. A span well under 1 means the arms are matched in that covariate.")
    add("(du_edit_raw, the energy of the edited configuration BEFORE re-minimisation, is")
    add("recorded per row but deliberately excluded here: the r^-12 core makes it")
    add("dominated by near-contact singularities and it spans many decades. du_inherent,")
    add("the post-minimisation change, is the meaningful energy-match covariate.)")
    add("")
    add(f"{'covariate':<22}{'span':>14}{'sigma_within':>15}{'span/sigma':>13}")
    for c, entry in s["covariates"].items():
        add(
            f"{c:<22}{_fmt(entry['placed_arm_mean_span'], 14, 5)}"
            f"{_fmt(entry['sigma_within_null'], 15, 5)}"
            f"{_fmt(entry['span_in_sigma_within'], 13, 3)}"
        )
    add("")
    add("Per-arm covariate means:")
    add(f"{'covariate':<22}" + "".join(f"{a[:12]:>13}" for a in arms))
    for c, entry in s["covariates"].items():
        add(
            f"{c:<22}"
            + "".join(
                _fmt(entry["per_arm"].get(a, {}).get("mean", float("nan")), 13, 4)
                for a in arms
            )
        )
    add("")
    add("## 5. Edit magnitude equality (verified numerically, not assumed)")
    add("")
    mag = s["magnitude"]
    add(f"arms checked                 : {', '.join(mag['arms'])}")
    add(f"worst relative spread, |dr|  : {mag['worst_total_disp_norm_rel_spread']:.3e}")
    add(f"worst relative spread, ampl. : {mag['worst_amplitude_rel_spread']:.3e}")
    add(f"tolerance                    : {mag['rtol']:.1e}")
    add(f"MATCHED                      : {mag['matched']}")
    add("")
    add(
        "The edit is codimension.perturb.edits.o_shell with its displacement field renormalised to an"
    )
    add(
        "exact target total norm sqrt(sum |dr_i|^2), so the injected elastic energy is"
    )
    add(
        "matched exactly rather than approximately. The realised per-particle RMS and"
    )
    add("n_affected still fluctuate with local density and are recorded per row.")
    add("")
    add("## 6. Placement error")
    add("")
    add(
        "band_phase recovers arg(sum w exp(i k.r)), the band position along the normal,"
    )
    add(
        "from the same stripe family that phenotype.band_axis ranks best. Every run's"
    )
    add(
        "band is re-measured in the REFERENCE parent's family so intended and measured"
    )
    add("offsets are comparable; the error is wrapped into [-period/2, period/2].")
    add("")
    add(f"{'arm':<16}{'mean_abs':>12}{'median_abs':>12}{'rms':>12}{'max_abs':>12}{'n':>5}")
    for a in arms:
        p = s["placement_error"][a]
        add(
            f"{a:<16}{_fmt(p['mean_abs'], 12, 4)}{_fmt(p['median_abs'], 12, 4)}"
            f"{_fmt(p['rms'], 12, 4)}{_fmt(p['max_abs'], 12, 4)}{p['n']:>5}"
        )
    add("")
    ch = s["chance_placement_error"]
    add("Chance level for a uniformly random band position, computed by Monte Carlo over")
    add("the periods actually observed rather than asserted:")
    add(
        f"  mean |error| = {_fmt(ch['mean_abs'], 8, 4).strip()}"
        f"   rms = {_fmt(ch['rms'], 8, 4).strip()}"
        f"   mean period = {_fmt(ch['mean_period'], 8, 4).strip()}"
        f"   period/4 = {_fmt(ch['analytic_mean_abs'], 8, 4).strip()}"
    )
    add(f"  ({ch['n_periods']} runs, {ch['mean_period']:.4g} mean band period)")
    add("")
    add("The 'null' arm's placement error is the apparatus noise floor on the band")
    add("POSITION under a physically meaningless perturbation; the 'oracle' arm's is the")
    add("floor on how well any placement rule can pin the band, since the oracle's")
    add("intended offset IS the reference band offset by construction. 'displaced' is")
    add("aimed half a band period away, so its intended offset is the anti-band and a")
    add("small error there means the edit genuinely relocated the band.")
    add("")
    add("oracle_snap_along_normal (per parent, recorded in the table) is how far the")
    add("local mobility peak sat from the band's harmonic centre. A large value means")
    add("the two estimators of 'where the band is' disagree, which is itself a caution")
    add("about calling any single point 'the band location'.")
    add("")
    add("## 7. Caveats, stated here rather than discovered later")
    add("")
    add("(a) sigma_within measured this way is a CHAOTIC-DIVERGENCE floor, and its size")
    add(f"    depends on the jitter amplitude ({s['null_jitter']:.1e}) that produced it.")
    add("    Because the pipeline is deterministic there is no other within-parent noise")
    add("    available, so this is the only denominator a within-parent contrast can")
    add("    have -- but it is a property of the AQS protocol's sensitivity to round-off,")
    add("    not of a thermal ensemble, and must be described as such. It should never be")
    add("    quoted without the amplitude beside it.")
    add("(b) The frozen endpoint contrasts targeted against energy-matched random. The")
    add("    variance of THAT paired difference across parents is not sigma_within; it")
    add("    also contains placement variance and between-glass variance. Section 2's")
    add("    'sd' columns are the relevant spreads for powering the paired design.")
    add("(c) 'oracle' and 'displaced' both consume mechanical information from a prior")
    add("    shear of the same parent. They bound and control; they never predict.")
    add(f"(d) targeted_proxy is placed by the fixed selector '{sel['selector']}', not by")
    add("    a trained field. It is an apparatus positive control and a lower bound on")
    add("    what a learned field could do, not an estimate of it. The harmonic")
    add("    propensity tensor is a beta-plateau caging object, NOT isoconfigurational")
    add("    propensity (codimension.instruments.thermal names this deliberately), and it is the")
    add("    microscopic origin of the shear modulus, so any claim built on it must")
    add("    report its increment over G explicitly.")
    add("(e) A single dose was run. Nothing here separates 'placement does not matter'")
    add("    from 'this dose does not matter'; see basin_chg in section 2.")
    add(f"(f) Total unconverged FIRE steps across all runs: {s['n_unconverged_total']}.")
    add("")

    text = "\n".join(lines) + "\n"
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return text


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #


def run_placement_pilot(
    root,
    *,
    n: int = 1024,
    n_parents: int = 6,
    T_prep: float = 0.07,
    n_sweeps: int = 100_000,
    dose: float | None = None,
    workers: int = 8,
    seed0: int = 700_000,
    n_null_reps: int = 3,
    gamma_max: float = 0.20,
    dgamma: float = 1e-4,
    ftol: float = 1e-10,
    flow_window=FLOW_WINDOW,
    r_pert: float = R_PERT_DEFAULT,
    r_cg: float = R_CG,
    null_delta: float = NULL_JITTER,
    selector: str = DEFAULT_SELECTOR,
    write: bool = True,
) -> pd.DataFrame:
    """Run the placement pilot and write both artifacts.

    Two parallel stages, because the oracle arm needs the reference run's band
    location before it can be placed:

    1. prepare each parent and shear it unedited -> reference phenotype, band
       normal / period / offset, oracle centre, selector centres, displaced
       centre;
    2. run every arm on every parent.

    ``selector`` chooses the site-selection score (:data:`SELECTORS`) and is
    recorded on every row and in the artifact metadata. The baseline
    :func:`softness_proxy` is computed on every parent whatever the selector,
    so a single table always shows both pointers.

    Both pools are created inside this function and both workers are
    module-level and picklable, so macOS spawn never re-enters pool code at
    import time.
    """
    root = pathlib.Path(root)
    selector = _check_selector(selector)
    d = DEFAULT_DOSE if dose is None else float(dose)
    if not math.isfinite(d) or d <= 0.0:
        raise ValueError("dose must be positive and finite")
    if int(n_null_reps) < 3:
        raise ValueError(
            "n_null_reps must be at least 3: the null arm is the whole point of the "
            "pilot and two replicates cannot estimate a within-parent SD usefully"
        )
    n_sweeps_equil = int(n_sweeps)
    n_sweeps_prod = max(int(n_sweeps) // 5, 200)
    target_norm = edit_target_norm(d, r_pert)

    stage1 = [
        (
            i,
            int(n),
            float(T_prep),
            parent_seed(i, seed0=seed0),
            n_sweeps_equil,
            n_sweeps_prod,
            float(gamma_max),
            float(dgamma),
            float(ftol),
            tuple(flow_window),
            d,
            float(r_pert),
            float(r_cg),
            edit_seed(i, seed0=seed0),
            str(selector),
        )
        for i in range(int(n_parents))
    ]

    payloads: list[dict] = []
    rows: list[dict] = []
    if int(workers) <= 1:
        results: Iterable[dict] = map(_prepare_and_reference, stage1)
    else:
        with cf.ProcessPoolExecutor(max_workers=int(workers)) as ex:
            results = list(ex.map(_prepare_and_reference, stage1))
    for payload in results:
        rows.append(payload.pop("row"))
        payloads.append(payload)

    stage2 = []
    for payload in payloads:
        for arm in ARMS:
            reps = int(n_null_reps) if arm == "null" else 1
            for rep in range(reps):
                stage2.append(
                    (
                        payload,
                        arm,
                        rep,
                        int(n),
                        float(T_prep),
                        n_sweeps_equil,
                        n_sweeps_prod,
                        float(gamma_max),
                        float(dgamma),
                        float(ftol),
                        tuple(flow_window),
                        d,
                        float(r_pert),
                        float(target_norm),
                        float(null_delta),
                    )
                )

    if int(workers) <= 1:
        arm_rows: Iterable[dict] = map(_run_arm, stage2)
    else:
        with cf.ProcessPoolExecutor(max_workers=int(workers)) as ex:
            arm_rows = list(ex.map(_run_arm, stage2))
    rows.extend(arm_rows)

    df = pd.DataFrame(rows)
    order = [REFERENCE_ARM, *ARMS]
    df["_arm_order"] = df["arm"].map({a: i for i, a in enumerate(order)})
    df = (
        df.sort_values(["parent_index", "_arm_order", "arm_rep"])
        .drop(columns=["_arm_order"])
        .reset_index(drop=True)
    )

    mag = verify_magnitude_matched(df)
    df["magnitude_matched"] = bool(mag["matched"])
    df["magnitude_rel_spread"] = float(mag["worst_total_disp_norm_rel_spread"])
    df["magnitude_target_norm"] = float(target_norm)
    if not mag["matched"]:
        raise RuntimeError(
            "edit magnitude is not equal across the placed arms: worst relative "
            f"spread {mag['worst_total_disp_norm_rel_spread']:.3e} in total "
            f"displacement norm, {mag['worst_amplitude_rel_spread']:.3e} in "
            "amplitude. The pilot's contrasts are only interpretable at matched "
            "magnitude, so this is fatal rather than a warning."
        )

    if write:
        cfg = load_config(SPEC_DIR / "model_2d_poly.yaml")
        write_table(
            df,
            root / "results" / "placement_pilot.parquet",
            produced_by="placement_pilot",
            config=cfg,
            extra={
                "pilot": "true",
                "oracle_arm_present": "true",
                "n": n,
                "n_parents": n_parents,
                "T_prep": T_prep,
                "dose": d,
                "n_null_reps": n_null_reps,
                "selector": str(selector),
                "selector_source": SELECTOR_SOURCE[selector],
                "selector_is_directional": str(SELECTOR_IS_DIRECTIONAL[selector]),
                "baseline_selector": str(BASELINE_SELECTOR),
                "arms": ",".join((REFERENCE_ARM, *ARMS)),
                "future_information_arms": ",".join(
                    a for a in ARMS if ARM_USES_FUTURE_INFORMATION[a]
                ),
                "pipeline_is_deterministic": str(PIPELINE_IS_DETERMINISTIC),
                "null_jitter": null_delta,
                "magnitude_matched": str(mag["matched"]),
            },
        )
        write_placement_summary(
            df, root / "results" / "reports" / "placement_pilot.md"
        )
    return df


# --------------------------------------------------------------------------- #
# Matched-perturbation campaign
# --------------------------------------------------------------------------- #


def _matched_curve_rows(base: dict, series, center, arm_center_label: str) -> list[dict]:
    """Threshold-curve rows for one run, or nothing if the series is unusable."""
    if series is None or not series.get("available", False):
        return []
    rows = []
    for report in ignition_distance_curve(series, center):
        row = dict(base)
        row["center_label"] = str(arm_center_label)
        row.update(report)
        rows.append(row)
    return rows


def _matched_reference(job) -> dict:
    """Stage-1 worker: prepare a parent, shear it unedited, set the targets."""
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
        r_cg,
        e_seed,
        selector,
        nominal_norm,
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

    run = _shear_and_phenotype(
        pos,
        diam,
        L,
        gamma_max=gamma_max,
        dgamma=dgamma,
        ftol=ftol,
        flow_window=flow_window,
        edit_center=None,
    )
    nhat_ref = np.array(
        [run["band_normal_own_x"], run["band_normal_own_y"]], dtype=np.float64
    )
    period_ref = float(run["band_period_own"])
    offset_ref = float(run["band_offset_own"])
    gamma_field = float(run["gamma_field"])

    report = selector_report(pos, diam, L, selector=str(selector), r_cg=r_cg)
    stiff_center = report["sites"]["low_center"].copy()
    soft_center = report["sites"]["high_center"].copy()
    # The displaced control is the SAME edit half a band period away from the
    # stiff site along the reference band normal: the identical perturbation in
    # the wrong place, with no oracle information about where the band went.
    shift = parent_frame_shift(nhat_ref, period_ref, gamma_field, fraction=0.5)
    displaced_center = np.mod(stiff_center + shift, L)
    centers = {
        "stiff": stiff_center,
        "soft": soft_center,
        "displaced": displaced_center,
        "crossed_soft_2x": soft_center,
    }

    # Per-parent matching targets: whatever the NORM-matched stiff arm deposits.
    reference_state = edit_reference_state(pos, diam, L)
    stiff_probe = edit_response(
        pos,
        diam,
        L,
        stiff_center,
        target_norm=float(nominal_norm),
        seed=int(e_seed),
        delta=float(dose),
        r_pert=float(r_pert),
        ftol=float(ftol),
        reference=reference_state,
    )

    row = {
        "arm": REFERENCE_ARM,
        "matching": "none",
        "parent_index": int(index),
        "parent_id": str(rec["parent_id"]),
        "parent_seed": int(seed),
        "n": int(n),
        "T_prep": float(T_prep),
        "gamma_max": float(gamma_max),
        "dgamma": float(dgamma),
        "dose": float(dose),
        "u_inherent_before": float(rec["u_inherent"]),
        "equilibrated": bool(rec["equilibrated"]),
        "drift_z": float(rec["drift_z"]),
        "du_inherent": 0.0,
        "basin_changed": False,
        "total_disp_norm": 0.0,
        "dipole_xx": 0.0,
        "dipole_yy": 0.0,
        "dipole_xy": 0.0,
        "dipole_frobenius": 0.0,
        "dipole_iso": 0.0,
        "dipole_dev": 0.0,
        "amplitude_solve_converged": True,
        "amplitude_solve_reason": "no_edit",
        "amplitude_solve_target": 0.0,
        "amplitude_solve_achieved": 0.0,
        "amplitude_solve_rel_error": 0.0,
        "amplitude_solve_scale": 0.0,
        "amplitude_solve_n_evaluations": 0,
        "edit_amplitude": 0.0,
        "edit_target_norm_used": 0.0,
        "edit_seed": int(e_seed),
        "r_pert": float(r_pert),
        "nominal_total_disp_norm": float(nominal_norm),
        "edit_center_x": float("nan"),
        "edit_center_y": float("nan"),
        "target_du_inherent": float(stiff_probe["du_inherent"]),
        "target_dipole_frobenius": float(stiff_probe["dipole_frobenius"]),
        "band_normal_ref_x": float(nhat_ref[0]),
        "band_normal_ref_y": float(nhat_ref[1]),
        "band_period_ref": period_ref,
        "band_offset_ref": offset_ref,
        "intended_offset": offset_ref,
        "measured_offset": offset_ref,
        "placement_error": 0.0,
        "abs_placement_error": 0.0,
        "wall_seconds": float(time.perf_counter() - t0),
    }
    row.update(report["columns"])
    row.update(run["observables"])
    for key in (
        "u_inherent_after",
        "pressure_after",
        "shear_modulus",
        "peak_stress",
        "gamma_at_max_drop",
        "n_unconverged",
        "worst_fmax",
        "band_field_source",
        "band_offset_own",
        "band_period_own",
        "band_snr_own",
    ):
        row[key] = run[key]
    for key in IGNITION_COLUMNS:
        row[key] = run.get(key)
    series = run["event_series"]
    # The unedited run's own ignition and runaway sites, measured against the two
    # sites the edited arms will use: the within-parent null for the distances.
    for label, center in (("stiff", stiff_center), ("soft", soft_center)):
        for prefix in ("ignition", "runaway"):
            k = row.get(f"{prefix}_step", -1)
            point = np.array(
                [row.get(f"{prefix}_x", np.nan), row.get(f"{prefix}_y", np.nan)],
                dtype=np.float64,
            )
            row[f"{prefix}_distance_to_{label}"] = (
                periodic_distance(point, center, L) if int(k) >= 0 else float("nan")
            )

    base = {
        "parent_id": str(rec["parent_id"]),
        "parent_index": int(index),
        "arm": REFERENCE_ARM,
        "matching": "none",
    }
    curve = _matched_curve_rows(base, series, stiff_center, "stiff")
    curve += _matched_curve_rows(base, series, soft_center, "soft")

    return {
        "row": row,
        "curve": curve,
        "series": {
            k: series[k]
            for k in (
                "strain",
                "magnitude_norm",
                "participation",
                "elastic_scale",
                "available",
                "elastic_window",
            )
        }
        if series is not None
        else None,
        "pos": pos,
        "diam": diam,
        "L": L,
        "parent_id": str(rec["parent_id"]),
        "parent_index": int(index),
        "parent_seed": int(seed),
        "u_inherent_before": float(rec["u_inherent"]),
        "equilibrated": bool(rec["equilibrated"]),
        "drift_z": float(rec["drift_z"]),
        "nhat_ref": nhat_ref,
        "period_ref": period_ref,
        "offset_ref": offset_ref,
        "gamma_field": gamma_field,
        "centers": centers,
        "edit_seed": int(e_seed),
        "reference_state": reference_state,
        "target_du_inherent": float(stiff_probe["du_inherent"]),
        "target_dipole_frobenius": float(stiff_probe["dipole_frobenius"]),
        "selector_columns": dict(report["columns"]),
    }


def matched_target(payload: dict, matching: str, arm: str, nominal_norm: float) -> float:
    """The value THIS arm must hit under THIS matching."""
    factor = CROSSED_ENERGY_FACTOR if arm == "crossed_soft_2x" else 1.0
    if matching == "displacement_norm":
        return float(nominal_norm) * factor
    if matching == "inherent_energy":
        return float(payload["target_du_inherent"]) * factor
    if matching == "dipole":
        return float(payload["target_dipole_frobenius"]) * factor
    raise ValueError(f"unknown matching {matching!r}")


def _matched_arm(job) -> dict:
    """Stage-2 worker: solve this arm's amplitude, edit, shear, phenotype."""
    (
        payload,
        matching,
        arm,
        n,
        T_prep,
        gamma_max,
        dgamma,
        ftol,
        flow_window,
        dose,
        r_pert,
        nominal_norm,
        magnitude_k,
        spanning_pr,
    ) = job
    t0 = time.perf_counter()
    pos = np.ascontiguousarray(payload["pos"], dtype=np.float64)
    diam = np.ascontiguousarray(payload["diam"], dtype=np.float64)
    L = float(payload["L"])
    center = np.asarray(payload["centers"][arm], dtype=np.float64)
    target = matched_target(payload, str(matching), str(arm), float(nominal_norm))

    solve = solve_edit_amplitude(
        pos,
        diam,
        L,
        center,
        matching=str(matching),
        target=target,
        nominal_norm=float(nominal_norm),
        seed=int(payload["edit_seed"]),
        delta=float(dose),
        r_pert=float(r_pert),
        ftol=float(ftol),
        reference=payload["reference_state"],
    )
    response = solve["response"]
    edited, _ = apply_matched_shell_edit(
        pos,
        L,
        center,
        delta=float(dose),
        r_pert=float(r_pert),
        seed=int(payload["edit_seed"]),
        target_norm=float(solve["target_norm"]),
    )
    run = _shear_and_phenotype(
        edited,
        diam,
        L,
        gamma_max=gamma_max,
        dgamma=dgamma,
        ftol=ftol,
        flow_window=flow_window,
        edit_center=center,
        magnitude_k=float(magnitude_k),
        spanning_pr=float(spanning_pr),
    )
    intended_offset = affine_offset(
        center,
        payload["nhat_ref"],
        float(payload["period_ref"]),
        float(payload["gamma_field"]),
    )
    _, period_ref, measured_offset, _ = band_phase(
        run["acc"],
        run["pos_field"],
        L,
        run["gamma_field"],
        nhat=payload["nhat_ref"],
        period=float(payload["period_ref"]),
    )
    err = placement_error(intended_offset, measured_offset, period_ref)

    row = {
        "arm": str(arm),
        "matching": str(matching),
        "parent_index": int(payload["parent_index"]),
        "parent_id": str(payload["parent_id"]),
        "parent_seed": int(payload["parent_seed"]),
        "n": int(n),
        "T_prep": float(T_prep),
        "gamma_max": float(gamma_max),
        "dgamma": float(dgamma),
        "dose": float(dose),
        "u_inherent_before": float(payload["u_inherent_before"]),
        "equilibrated": bool(payload["equilibrated"]),
        "drift_z": float(payload["drift_z"]),
        "du_inherent": float(response["du_inherent"]),
        "basin_changed": bool(response["basin_changed"]),
        "total_disp_norm": float(response["total_disp_norm"]),
        "rms_displacement": float(response["rms_displacement"]),
        "n_affected": int(response["n_affected"]),
        "dipole_xx": float(response["dipole_xx"]),
        "dipole_yy": float(response["dipole_yy"]),
        "dipole_xy": float(response["dipole_xy"]),
        "dipole_frobenius": float(response["dipole_frobenius"]),
        "dipole_iso": float(response["dipole_iso"]),
        "dipole_dev": float(response["dipole_dev"]),
        "amplitude_solve_converged": bool(solve["converged"]),
        "amplitude_solve_reason": str(solve["reason"]),
        "amplitude_solve_target": float(solve["target"]),
        "amplitude_solve_achieved": float(solve["achieved"]),
        "amplitude_solve_rel_error": float(solve["rel_error"]),
        "amplitude_solve_scale": float(solve["scale"]),
        "amplitude_solve_n_evaluations": int(solve["n_evaluations"]),
        "edit_amplitude": float(dose),
        "edit_target_norm_used": float(solve["target_norm"]),
        "edit_seed": int(payload["edit_seed"]),
        "r_pert": float(r_pert),
        "nominal_total_disp_norm": float(nominal_norm),
        "edit_center_x": float(center[0]),
        "edit_center_y": float(center[1]),
        "target_du_inherent": float(payload["target_du_inherent"]),
        "target_dipole_frobenius": float(payload["target_dipole_frobenius"]),
        "band_normal_ref_x": float(payload["nhat_ref"][0]),
        "band_normal_ref_y": float(payload["nhat_ref"][1]),
        "band_period_ref": float(payload["period_ref"]),
        "band_offset_ref": float(payload["offset_ref"]),
        "intended_offset": float(intended_offset),
        "measured_offset": float(measured_offset),
        "placement_error": float(err),
        "abs_placement_error": float(abs(err)) if np.isfinite(err) else float("nan"),
        "wall_seconds": float(time.perf_counter() - t0),
    }
    row.update(payload["selector_columns"])
    row.update(run["observables"])
    for key in (
        "u_inherent_after",
        "pressure_after",
        "shear_modulus",
        "peak_stress",
        "gamma_at_max_drop",
        "n_unconverged",
        "worst_fmax",
        "band_field_source",
        "band_offset_own",
        "band_period_own",
        "band_snr_own",
    ):
        row[key] = run[key]
    for key in IGNITION_COLUMNS:
        row[key] = run.get(key)
    for label in ("stiff", "soft"):
        for prefix in ("ignition", "runaway"):
            k = row.get(f"{prefix}_step", -1)
            point = np.array(
                [row.get(f"{prefix}_x", np.nan), row.get(f"{prefix}_y", np.nan)],
                dtype=np.float64,
            )
            row[f"{prefix}_distance_to_{label}"] = (
                periodic_distance(point, payload["centers"][label], L)
                if int(k) >= 0
                else float("nan")
            )

    base = {
        "parent_id": str(payload["parent_id"]),
        "parent_index": int(payload["parent_index"]),
        "arm": str(arm),
        "matching": str(matching),
    }
    curve = _matched_curve_rows(base, run["event_series"], center, str(arm))
    return {"row": row, "curve": curve}


def summarize_matched_perturbation(df: pd.DataFrame) -> dict:
    """The three matchings side by side, plus the ignition ordering."""
    out: dict = {
        "n_parents": int(df["parent_id"].nunique()),
        "n_runs": int(len(df)),
        "matchings": {},
    }
    for matching in MATCHINGS:
        sub = df[df["matching"] == matching]
        if sub.empty:
            continue
        arms = [a for a in MATCHED_ARMS_BY_MATCHING[matching] if (sub["arm"] == a).any()]
        core = [a for a in arms if a != "crossed_soft_2x"]
        entry = {
            "arms": tuple(arms),
            "verify_magnitude": verify_magnitude_matched(sub, arms=core),
            "verify_energy": verify_energy_matched(sub, arms=core),
            "verify_dipole": verify_dipole_matched(sub, arms=core),
            "n_solves_failed": int(
                np.count_nonzero(
                    ~sub["amplitude_solve_converged"].to_numpy().astype(bool)
                )
            ),
            "solve_failure_reasons": {
                str(k): int(v)
                for k, v in sub.loc[
                    ~sub["amplitude_solve_converged"].to_numpy().astype(bool),
                    "amplitude_solve_reason",
                ]
                .value_counts()
                .items()
            },
            "per_arm": {},
        }
        for a in arms:
            g = sub[sub["arm"] == a]
            def _m(col):
                v = g[col].to_numpy(dtype=float) if col in g.columns else np.array([])
                v = v[np.isfinite(v)]
                return float(np.median(v)) if v.size else float("nan")
            entry["per_arm"][a] = {
                "n": int(len(g)),
                "median_du_inherent": _m("du_inherent"),
                "median_dipole_frobenius": _m("dipole_frobenius"),
                "median_total_disp_norm": _m("total_disp_norm"),
                "median_abs_placement_error": _m("abs_placement_error"),
                "median_ignition_strain": _m("ignition_strain"),
                "median_ignition_distance": _m("ignition_distance"),
                "median_runaway_strain": _m("runaway_strain"),
                "median_runaway_distance": _m("runaway_distance"),
            }
        out["matchings"][matching] = entry

    if "n" in df.columns and len(df):
        box = float(math.sqrt(float(df["n"].iloc[0])))
        out["chance_ignition_distance"] = chance_ignition_distance(box)
    return out


def run_matched_perturbation(
    root,
    *,
    n: int = 1024,
    n_parents: int = 30,
    T_prep: float = 0.07,
    n_sweeps: int = 100_000,
    dose: float | None = None,
    workers: int = 4,
    seed0: int = 700_000,
    gamma_max: float = 0.20,
    dgamma: float = 1e-4,
    ftol: float = 1e-10,
    flow_window=FLOW_WINDOW,
    r_pert: float = R_PERT_DEFAULT,
    r_cg: float = R_CG,
    selector: str = DEFAULT_SELECTOR,
    matchings: Sequence[str] = MATCHINGS,
    calibrate: bool = True,
    strict_thresholds: bool = True,
    write: bool = True,
    spec_dir=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the matched-perturbation campaign. Returns ``(runs, threshold_curve)``.

    Three stages, in this order for a reason:

    1. prepare each parent and shear it UNEDITED. This produces the reference
       phenotype, the band family, the two selector sites, and the per-parent
       matching targets (whatever the norm-matched stiff arm deposits).
    2. calibrate the ignition thresholds from those unedited runs and FREEZE
       them (:func:`calibrate_ignition_thresholds`, which refuses to refit an
       existing calibration). No edited run has been shear-tested at this point,
       so the thresholds cannot have been tuned against an arm. Only a run with
       ``write=True`` may freeze: a ``write=False`` smoke run is a wiring check
       on a tiny system and must not burn the once-only calibration.
    3. run every arm of every matching on every parent at the frozen thresholds.

    ``matchings`` selects which of :data:`MATCHINGS` to run; all three by
    default, side by side in one table, which is the whole point.
    """
    root = pathlib.Path(root)
    selector = _check_selector(selector)
    names = tuple(str(m) for m in matchings)
    for m in names:
        if m not in MATCHINGS:
            raise ValueError(f"unknown matching {m!r}; expected from {MATCHINGS}")
    d = DEFAULT_DOSE if dose is None else float(dose)
    if not math.isfinite(d) or d <= 0.0:
        raise ValueError("dose must be positive and finite")
    n_sweeps_equil = int(n_sweeps)
    n_sweeps_prod = max(int(n_sweeps) // 5, 200)
    nominal_norm = edit_target_norm(d, r_pert)

    stage1 = [
        (
            i,
            int(n),
            float(T_prep),
            parent_seed(i, seed0=seed0),
            n_sweeps_equil,
            n_sweeps_prod,
            float(gamma_max),
            float(dgamma),
            float(ftol),
            tuple(flow_window),
            d,
            float(r_pert),
            float(r_cg),
            edit_seed(i, seed0=seed0),
            str(selector),
            float(nominal_norm),
        )
        for i in range(int(n_parents))
    ]
    if int(workers) <= 1:
        results: Iterable[dict] = list(map(_matched_reference, stage1))
    else:
        with cf.ProcessPoolExecutor(max_workers=int(workers)) as ex:
            results = list(ex.map(_matched_reference, stage1))

    payloads: list[dict] = []
    rows: list[dict] = []
    curve_rows: list[dict] = []
    reference_series: list[dict] = []
    for payload in results:
        rows.append(payload.pop("row"))
        curve_rows.extend(payload.pop("curve"))
        series = payload.pop("series")
        if series is not None:
            reference_series.append(series)
        payloads.append(payload)

    # A run that writes no artifact must not freeze a threshold either. A smoke
    # run is a wiring check on a tiny system, and letting it burn the once-only
    # calibration would poison the real campaign with numbers from 20 AQS steps.
    if calibrate and write:
        try:
            calibrate_ignition_thresholds(
                reference_series, flow_window=flow_window, spec_dir=spec_dir
            )
        except RuntimeError:
            # Already frozen. That is the correct outcome of a re-run, not an
            # error: the thresholds are read back below either way.
            pass
    thresholds = load_ignition_thresholds(strict=strict_thresholds, spec_dir=spec_dir)
    magnitude_k = float(thresholds["magnitude_k"])
    spanning_pr = float(thresholds["spanning_pr"])

    stage2 = []
    for payload in payloads:
        for matching in names:
            for arm in MATCHED_ARMS_BY_MATCHING[matching]:
                stage2.append(
                    (
                        payload,
                        matching,
                        arm,
                        int(n),
                        float(T_prep),
                        float(gamma_max),
                        float(dgamma),
                        float(ftol),
                        tuple(flow_window),
                        d,
                        float(r_pert),
                        float(nominal_norm),
                        magnitude_k,
                        spanning_pr,
                    )
                )
    if int(workers) <= 1:
        arm_results: Iterable[dict] = list(map(_matched_arm, stage2))
    else:
        with cf.ProcessPoolExecutor(max_workers=int(workers)) as ex:
            arm_results = list(ex.map(_matched_arm, stage2))
    for res in arm_results:
        rows.append(res["row"])
        curve_rows.extend(res["curve"])

    df = pd.DataFrame(rows)
    order = {a: i for i, a in enumerate((REFERENCE_ARM, *MATCHED_ARMS))}
    df["_arm_order"] = df["arm"].map(order)
    df = (
        df.sort_values(["parent_index", "matching", "_arm_order"])
        .drop(columns=["_arm_order"])
        .reset_index(drop=True)
    )
    df["ignition_threshold_magnitude_k"] = magnitude_k
    df["ignition_threshold_spanning_pr"] = spanning_pr
    df["ignition_thresholds_provisional"] = bool(thresholds.get("provisional", True))
    curve = pd.DataFrame(curve_rows)

    if write:
        cfg = load_config(SPEC_DIR / "model_2d_poly.yaml")
        extra = {
            "campaign": "matched_perturbation",
            "n": n,
            "n_parents": n_parents,
            "T_prep": T_prep,
            "dose": d,
            "selector": str(selector),
            "matchings": ",".join(names),
            "arms": ",".join(MATCHED_ARMS),
            "crossed_energy_factor": CROSSED_ENERGY_FACTOR,
            "ignition_magnitude_k": magnitude_k,
            "ignition_spanning_pr": spanning_pr,
            "ignition_thresholds_provisional": str(thresholds.get("provisional", True)),
        }
        write_table(
            df,
            root / "results" / "matched_perturbation.parquet",
            produced_by="matched_perturbation",
            config=cfg,
            extra=extra,
        )
        if len(curve):
            write_table(
                curve,
                root / "results" / "matched_perturbation_curve.parquet",
                produced_by="matched_perturbation_curve",
                config=cfg,
                extra=extra,
            )
    return df, curve
