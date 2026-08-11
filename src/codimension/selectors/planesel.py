"""Prospective test of PLANE-integrated softness as a placement selector.

WHAT THIS IS
------------
The project's site-level claim is dead: pointwise harmonic propensity at the
tile gives Spearman rho = +0.033 against control authority, CI [-0.021,
+0.087], a clean null, replicated on an independent substrate and with
independent descriptors. Nothing here resurrects
that claim.

The observation this module tests is this: a shear band is a **plane**
(codimension 1) and every falsified predictor was evaluated **at a site**
(codimension 2). Line-integrating the SAME propensity
field along the candidate plane turns the null into a resolved effect, verified
on ``results/controllability_map.parquet`` joined to
``results/controllability_incumbent_scores.parquet`` (292 score sites per
parent, 1080 interventions, bootstrapped over the 30 parents):

=========================================  ======  ==================  ========
selector                                   rho     95 % CI             resolved
=========================================  ======  ==================  ========
pointwise propensity at the tile           +0.033  [-0.021, +0.087]     no
plane-integrated propensity (hw = 1.5)     +0.242  [+0.154, +0.322]     yes
plane-integrated | incumbent distance      +0.107  [+0.038, +0.177]     yes
=========================================  ======  ==================  ========

Robust across slab half-widths 0.75 to 4.0 (rho +0.22 to +0.28), and it survives
on the far-from-incumbent half alone (+0.158, CI [+0.057, +0.259], n = 540). The
two estimators correlate only +0.351, so this is a genuinely different reading of
one field rather than a rescaling.

**Every number above is RETROSPECTIVE**, computed on a map collected to answer a
different question. This module runs the prospective version.

THE SIGN, WHICH MATTERS
-----------------------
``propensity_trace`` is a mean-square caging displacement, so **higher means
SOFTER** (:data:`SOFTNESS_FIELD`, :data:`SOFTNESS_HIGHER_IS_SOFTER`). The measured
rho is POSITIVE, so SOFTER planes are MORE controllable, which recovers the
amorphous-failure field's conventional softness intuition at the correct
codimension. The treatment arm is therefore the plane of MAXIMUM integrated
propensity (:data:`TREATMENT_ARM`) and the anti-arm is the MINIMUM
(:data:`ANTI_ARM`). This is the OPPOSITE of the dead inverted keystone sign and
must not be "corrected" back to it.

THE MECHANISM THIS EXPLOITS, also verified
------------------------------------------
Decomposing the edit position relative to the incumbent plane into its
perpendicular (ACROSS) and in-plane (ALONG) components:

=====================  ======  ==================  =======
coordinate             rho vs placement error      verdict
=====================  ======  ==================  =======
ACROSS the plane       +0.247  [+0.152, +0.345]    resolved
ALONG the plane        -0.009  [-0.077, +0.058]    NULL
=====================  ======  ==================  =======

and ALONG stays null partialling ACROSS out. A site has two coordinates and the
material feels only one. Integration along the plane marginalises exactly the
dead coordinate. That is why :func:`plane_edit_center` fixes the in-plane
coordinate by a rule that is IDENTICAL for both arms rather than searching over
it: the search would be over a coordinate measured to carry no signal, and
letting the arms differ in it would introduce an uncontrolled difference for
nothing.

WHAT IS FROZEN BEFORE ANY RUN
-----------------------------
* the slab half-width :data:`DEFAULT_HALFWIDTH` = 1.5, the retrospective
  headline row. :data:`HALFWIDTH_GRID` is scanned as a DIAGNOSTIC only and never
  selects an arm;
* the offset grid :data:`N_OFFSETS` = 32 per family;
* the two scanned families: the reference band-normal family and the OTHER
  LOW-INDEX STRIPE FAMILY admitted by the periodic cell
  (:func:`conjugate_family`). 37 % of edited runs in the existing map form their
  band on it, so it is a real member of the family list, not an afterthought.
  It sits ``90 - arctan(gamma)`` degrees away, which is an ALGEBRAIC IDENTITY of
  the Lees-Edwards dual basis and NOT a maximum-shear direction: nothing physical
  is being claimed by scanning it;
* the dose :data:`CAMPAIGN_DOSE` and the injected displacement norm
  :data:`CAMPAIGN_TOTAL_DISP_NORM` = 3.101794..., the value every row of the
  existing controllability map carries;
* the endpoint :data:`ENDPOINT` and its direction
  (:data:`STATED_PREDICTION`).

None of these is to be tuned after seeing results.

PLANE SWITCHERS ARE MISSING DATA, NOT NOISY DATA
------------------------------------------------
When a band forms on a different family than the one it was scored in, the
scored family's signal COLLAPSES: ``measured_snr_ref_family`` median 2.644
against 10.218 for non-switchers, p = 2.9e-164
(plane-switch verification), and 59 % of switchers fall below the
code's own ``BAND_MIN_SNR = 3.0``. So every run records ``band_normal_own``,
``band_normal_ref`` AND ``band_normal_target``; each band is scored in the family
of the plane it was AIMED at (which for this campaign is not always the reference
family, because the conjugate family is scanned); and the endpoint is reported
both on all pairs and on pairs where neither arm switched.

WHAT IT REUSES (nothing here re-implements physics or an operator)
-----------------------------------------------------------------
* :func:`codimension.perturb.controllability._reference_worker` -- the entire stage-1 pipeline:
  parent preparation, the unedited reference shear, the reference band family,
  the tile grid, the dense score grid, ``kappa``, ``gamma_c`` and the
  site-to-band distances. Delegating rather than copying keeps this campaign's
  geometry bitwise comparable to ``results/controllability_map.parquet``.
* :func:`codimension.perturb.placement.apply_matched_shell_edit` +
  :func:`codimension.perturb.placement.edit_target_norm` -- the one edit operator at the one
  campaign magnitude, verified per run.
* :func:`codimension.perturb.placement._shear_and_phenotype` -- the shear. It pins
  ``ref_gamma = flow_window[0]``, and ``placement.accumulated_flow_field`` fails
  CLOSED if that reference configuration is missing, so the NaN-localisation bug
  that has bitten this project twice cannot pass silently. :func:`_planesel_arm`
  additionally asserts the localisation observables came back finite.
* :func:`codimension.perturb.placement.parent_frame_shift` -- both the on-plane centre and the
  displaced control are built from it, so the half-period translation is the same
  code the placement campaign uses.
* :func:`codimension.instruments.phenotype._band_families` -- the canonical stripe families of the
  Lees-Edwards cell. The conjugate family is SELECTED from that list, never
  constructed by rotating a vector by hand.
* :func:`codimension.perturb.placement.band_phase`, :func:`codimension.perturb.placement.affine_offset`,
  :func:`codimension.perturb.placement.placement_error` and
  :mod:`codimension.perturb.controllability`'s capture machinery -- the scoring.

A NULL HERE IS A RESULT
-----------------------
If the high-softness plane does not beat the low-softness plane, the
retrospective correlation was an artifact of a map built for another purpose.
That is a legitimate and important finding: this project has already had claims
die, and each negative was worth more than the claim it killed. The report prints
the declared endpoint FIRST and prints a null as plainly as a positive.

Spawn-safety
------------
Both workers are module-level and picklable; both pools are created inside
:func:`run_plane_selector` with an explicit ``spawn`` context.
"""

from __future__ import annotations

import math
import multiprocessing
import pathlib
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from codimension.harness.config import SPEC_DIR, load_config
from codimension.harness.registry import write_table
from codimension.instruments.phenotype import _band_families
from codimension.instruments.thermal import PropensityConfig, thermal_labels
from codimension.perturb.controllability import (
    _reference_worker,
    capture_indicator,
    capture_tolerance,
    chi_from_error,
)
from codimension.perturb.edits import R_PERT_DEFAULT
from codimension.perturb.placement import (
    BASIN_TOL,
    FLOW_WINDOW,
    _shear_and_phenotype,
    affine_offset,
    apply_matched_shell_edit,
    band_phase,
    edit_target_norm,
    parent_frame_shift,
    periodic_distance,
    placement_error,
    verify_magnitude_matched,
)

__all__ = [
    "ANTI_ARM",
    "CAMPAIGN_DOSE",
    "CAMPAIGN_R_PERT",
    "CAMPAIGN_TOTAL_DISP_NORM",
    "CAMPAIGN_TOTAL_DISP_NORM_DECLARED",
    "CONFOUND_COLUMNS",
    "CONTROL_ARM",
    "DEFAULT_HALFWIDTH",
    "ENDPOINT",
    "FAMILIES",
    "GEOMETRIC_COVARIATE",
    "HALFWIDTH_GRID",
    "MIN_GLASSES",
    "MIN_IN_SLAB",
    "N_OFFSETS",
    "OFFSET_GRID_PHASE",
    "PLANESEL_ARMS",
    "PLANE_SWITCH_TOL_DEG",
    "STATED_PREDICTION",
    "PRODUCED_BY",
    "SOFTNESS_FIELD",
    "SOFTNESS_HIGHER_IS_SOFTER",
    "TREATMENT_ARM",
    "arm_centers",
    "band_families",
    "conjugate_family",
    "displaced_center",
    "family_angle_deg",
    "grid_plane_score",
    "normal_angle_deg",
    "plane_edit_center",
    "plane_offsets",
    "plane_score",
    "plane_slab",
    "plane_switched",
    "rank_planes",
    "run_plane_selector",
    "select_planes",
    "summarize_plane_selector",
    "verify_campaign_magnitude",
    "write_plane_selector_report",
]

PRODUCED_BY = "plane_selection_prospective"

# --------------------------------------------------------------------------- #
# The selector, and its SIGN
# --------------------------------------------------------------------------- #

#: The field that is line-integrated. ``propensity_trace`` from
#: :func:`codimension.instruments.thermal.thermal_labels` is the same field the retrospective
#: analysis called ``local_propensity_mean`` (which is that field averaged over a
#: shell of radius ``r_pert``); here it is integrated over the slab directly,
#: with no intermediate shell smoothing.
SOFTNESS_FIELD = "propensity_trace"

#: ``propensity_trace`` is a mean-square caging displacement: HIGHER means
#: SOFTER. Stated as a constant, not only in prose, because the measured rho is
#: POSITIVE and the dead keystone claim had the opposite sign. If this ever
#: becomes False the treatment and anti arms swap and the campaign is testing a
#: different hypothesis.
SOFTNESS_HIGHER_IS_SOFTER = True

#: Slab half-width, in diameters, of the line integral. Fixed at the value of
#: the retrospective headline row (rho = +0.242, CI [+0.154, +0.322]).
DEFAULT_HALFWIDTH = 1.5

#: Half-widths the selection is ALSO reported at, as a stability diagnostic. The
#: retrospective effect is resolved at every one of them. Scanning these can
#: never change which plane an arm is edited on -- the arms come from
#: :data:`DEFAULT_HALFWIDTH` alone -- so this is a receipt, not a knob.
HALFWIDTH_GRID = (0.75, 1.0, 1.5, 2.0, 3.0, 4.0)

#: Offsets scanned per family. With ``period = L = 32`` this is a spacing of 1.0,
#: i.e. finer than the 3.0-thick slab it resolves, so no plane of the family can
#: hide between two grid points.
N_OFFSETS = 32

#: The offset grid is ``(k + OFFSET_GRID_PHASE) * period / n_offsets``.
#:
#: WHY THE GRID IS SHIFTED OFF ZERO, which is not cosmetic. The in-plane anchor
#: of both plane arms is the box centre (:func:`arm_centers`), and the box
#: centre's offset is EXACTLY ``0`` or ``period / 2`` in every canonical family:
#: with ``n = (p, q - p gamma) / m`` and ``period = L / m``,
#: ``affine_offset((L/2, L/2), n, period, gamma) = (p + q) / 2 * period``. An
#: unshifted grid with an even ``n_offsets`` therefore always contains a plane
#: passing exactly THROUGH the anchor -- and when the argmax and the argmin both
#: land on such a plane, both arms are centred on the same point and the two arms
#: become the IDENTICAL edit, which is a degenerate pair rather than a contrast.
#: (Measured on a toy run before this constant existed: both arms at
#: ``(L/2, L/2)``.) A half-spacing phase puts the anchor as far as possible from
#: every candidate plane of every family, uniformly, and changes nothing else:
#: the grid still tiles the period exactly once.
OFFSET_GRID_PHASE = 0.5

#: The two scanned families. ``reference`` is the family the UNEDITED band chose;
#: ``conjugate`` is ANOTHER LOW-INDEX STRIPE FAMILY admitted by the periodic cell
#: -- the second member of the Lees-Edwards dual basis
#: ``k = (2 pi / L) (p, q - p gamma)``.
#:
#: THE NAME ``conjugate`` IS A LEGACY LABEL AND IS NOT A PHYSICAL CLAIM. The
#: 78.69 deg separating the two lowest-index families at ``gamma = 0.20`` is
#: ``90 - arctan(gamma)``, which is an ALGEBRAIC IDENTITY of the cell's dual
#: basis, not a maximum-shear direction and not physics. Earlier drafts of this
#: module called it "the conjugate maximum-shear plane"; that description was
#: wrong and has been removed everywhere except this string, which is kept
#: because it is a value in
#: ``results/plane_selector_plane_scores.parquet`` and renaming it would break
#: comparability with the artifact already on disk.
FAMILIES = ("reference", "conjugate")

#: Which families a SELECTION may draw from, per selector variant.
#:
#: ``cross_family``
#:     The as-launched, declared selector: a single argmax/argmin over the
#:     union of both families.
#: ``incumbent_family_only``
#:     The explicitly-labelled SECONDARY selector: the argmax/argmin restricted
#:     to the family the unedited band actually chose.
#:
#: WHY THE SECONDARY EXISTS, measured not guessed. The plane-integrated selector
#: is ORIENTATION-SELECTIVE: scored in the incumbent band family it gives
#: rho = +0.2385, CI [+0.1495, +0.3238] (RESOLVED); scored with the normal in the
#: other low-index family it gives rho = -0.0335, CI [-0.0906, +0.0260] (a clean
#: NULL). Same slab half-width, same sites, same 1080 rows.
#:
#: And a union argmax does not choose between the two families on signal, it
#: chooses on VARIANCE. A block maximum over 32 offsets falls in whichever family
#: happens to have the larger within-family spread IN THAT GLASS, whether or not
#: that family carries any signal. Measured on the map's 30 parents:
#:
#: * the family containing the argmax is that glass's larger-spread family in
#:   **25 of 30** glasses (24 of 30 if the spread is measured as a standard
#:   deviation rather than a range);
#: * the cross-family decision margin is SUB-SPREAD: median 0.0027 against a
#:   median within-family standard deviation of 0.0043 (median range 0.0136), and
#:   16 of 30 glasses are decided by under a quarter of the within-family range,
#:   6 of 30 by under a tenth;
#: * the union argmax lands OUTSIDE the incumbent family in 19 of 30 glasses
#:   (the coordinator's independent recomputation gives 18 of 30; the two agree
#:   to the phase of the offset grid).
#:
#: So the family choice is close to a coin flip on noise amplitude, and it lands
#: about two thirds of the time in the direction where the selector is measured
#: NULL. The cross-family selector is diluted BY CONSTRUCTION.
#:
#: NOT ESTABLISHED, and deliberately not claimed: whether one family has
#: systematically larger spread ACROSS THE POPULATION. An earlier draft of this
#: docstring asserted it at p = 0.026; that was a one-sided paired Wilcoxon on the
#: RANGE. The two-sided test on the standard deviation gives p = 0.064 here and
#: the coordinator's independent recomputation gives p = 0.109, so a claim that
#: flips with the sidedness convention at n = 30 is not a claim. The mechanism
#: above does not need it: it is a WITHIN-GLASS statement about which family won,
#: not a population statement about which family is noisier.
#:
#: The cross-family variant remains the declared primary; nothing about it is
#: tuned. See ``results/reports/plane_selection_prospective.md``.
SELECTOR_VARIANTS = {
    "cross_family": FAMILIES,
    "incumbent_family_only": ("reference",),
}

#: The as-launched, declared variant.
DEFAULT_SELECTOR_VARIANT = "cross_family"

#: A slab mean over fewer than this many particles is not an integral, it is a
#: sample. Such a plane scores NaN and is dropped from the ranking. At the
#: production geometry (L = 32, hw = 1.5, density ~ 1) a slab holds ~96
#: particles, so this only ever fires on toy systems.
MIN_IN_SLAB = 8


# --------------------------------------------------------------------------- #
# Arms
# --------------------------------------------------------------------------- #

#: The three arms. The declared endpoint contrasts the first two.
PLANESEL_ARMS = ("high_softness_plane", "low_softness_plane", "displaced")
TREATMENT_ARM = "high_softness_plane"
ANTI_ARM = "low_softness_plane"
CONTROL_ARM = "displaced"

#: Which selected plane each arm's edit centre comes from. ``displaced`` is the
#: IDENTICAL edit half a period off the treatment plane along that plane's own
#: normal, so ``(high_softness_plane, displaced)`` is the same "same edit, wrong
#: place" contrast the placement campaign runs.
ARM_SOURCE_PLANE = {
    "high_softness_plane": "high",
    "low_softness_plane": "low",
    "displaced": "high",
}

#: Frozen magnitude convention, identical to the existing controllability map so
#: the two campaigns are comparable. ``edit_target_norm(0.70, 2.5)`` is
#: 3.101794..., the value every row of ``results/controllability_map.parquet``
#: carries in ``total_disp_norm`` (relative spread 4.3e-16).
CAMPAIGN_DOSE = 0.70
CAMPAIGN_R_PERT = float(R_PERT_DEFAULT)
CAMPAIGN_TOTAL_DISP_NORM = float(edit_target_norm(CAMPAIGN_DOSE, CAMPAIGN_R_PERT))
CAMPAIGN_TOTAL_DISP_NORM_DECLARED = 3.101794

#: Angle (deg, folded into [0, 90]) beyond which a band sits on a DIFFERENT
#: allowed family than the plane it was aimed at.
#: The plane-switch verification measures the distribution as bimodal
#: with nothing in between (62.9 % at exactly 0 deg, 358 of 401 switchers at
#: exactly 78.7 deg), so any cut in (0, 78) gives the same partition and 10 deg
#: is the value used. Same as ``codimension.selectors.dusel.PLANE_SWITCH_TOL_DEG``.
PLANE_SWITCH_TOL_DEG = 10.0


# --------------------------------------------------------------------------- #
# The endpoint
# --------------------------------------------------------------------------- #

#: The endpoint column. Scored in the family of the plane the edit was AIMED at,
#: which is the only family in which "did the band land on the chosen plane" is
#: a question about the chosen plane.
ENDPOINT = "abs_placement_error"

#: Minimum independent GLASSES for the endpoint to be read at all. Sample size is
#: always the number of glasses, never the number of runs.
#: The multi-field audit records that the original contrast does
#: not replicate at n = 15 (p = 0.52 against p = 0.029 at n = 30).
MIN_GLASSES = 30

STATED_PREDICTION = (
    "The plane of MAXIMUM integrated propensity (the SOFTEST plane, since "
    "propensity_trace is a mean-square caging displacement) captures the band "
    "BETTER than the plane of MINIMUM integrated propensity: one-sided paired "
    "Wilcoxon over GLASSES on abs_placement_error scored in the target plane's "
    "own family, wilcoxon(err_high - err_low, alternative='less'), so the "
    "prediction is a NEGATIVE median paired difference (high-softness error "
    "SMALLER). Retrospective effect size to beat: per-parent Spearman "
    "rho(plane-integrated propensity, control authority) = +0.242 raw and "
    "+0.107 given distance to the incumbent band. Direction stated before any "
    "run. The slab half-width (1.5), the offset grid (32 per family), the two "
    "scanned families, the dose and the endpoint are frozen and are not to be "
    "tuned after seeing results."
)

#: A paired difference in any of these between the arms would mean the result is
#: about the edit rather than about the glass. ``du_inherent`` is included NOT as
#: a local energy measure -- within-parent rho[du_inherent, pressure_after -
#: pressure_before] = +0.9869, so it is essentially a restatement of the GLOBAL
#: pressure rise and carries almost no spatial information -- but because the two
#: must be reported together and read as ONE variable.
CONFOUND_COLUMNS = (
    "n_affected",
    "magnitude_scale",
    "total_disp_norm",
    "pressure_rise",
    "du_inherent",
)

#: Already known to dominate placement (rho = +0.327), so if the arms differ in
#: it the unconditional contrast is confounded and the matched contrast becomes
#: the primary reading. See :func:`summarize_plane_selector`.
GEOMETRIC_COVARIATE = "dist_to_incumbent_band"


# --------------------------------------------------------------------------- #
# Families: the canonical stripe families, and the conjugate of one of them
# --------------------------------------------------------------------------- #


def band_families(L: float, gamma: float = 0.0) -> list[tuple[np.ndarray, float]]:
    """The canonical low-index stripe families ``(unit normal, period)``.

    A thin pass-through to :func:`codimension.instruments.phenotype._band_families`, which derives
    them from the Lees-Edwards dual basis, ``k = (2 pi / L) (p, q - p gamma)``
    for coprime ``(p, q)``. Kept as a named function so that every consumer here
    provably scans the SAME family list ``codimension.instruments.phenotype.band_axis`` ranks and
    ``codimension.perturb.placement.band_phase`` evaluates, and so that no normal in this module
    is ever produced by rotating a vector by hand.
    """
    return [
        (np.asarray(n, dtype=np.float64), float(p))
        for n, p in _band_families(float(L), float(gamma))
    ]


def normal_angle_deg(nhat) -> float:
    """Direction of a band normal in degrees, folded into ``[0, 180)``.

    The sign of a band normal is arbitrary -- ``n`` and ``-n`` describe the same
    stripe family -- so only the direction mod 180 is meaningful.
    """
    n = np.asarray(nhat, dtype=np.float64).reshape(-1)
    if n.shape != (2,) or not np.all(np.isfinite(n)) or not np.any(n != 0.0):
        return float("nan")
    return float(np.degrees(math.atan2(n[1], n[0])) % 180.0)


def family_angle_deg(a, b) -> float:
    """Angle between two band normals in degrees, folded into ``[0, 90]``.

    Identical definition to :func:`codimension.selectors.dusel.plane_switch_angle_deg` (the sign
    of a normal is arbitrary, so the angle folds at 90 deg); implemented here on
    scalars so this module carries no import-time dependency on a sibling
    campaign module. NaN in gives NaN out.
    """
    u = np.asarray(a, dtype=np.float64).reshape(-1)
    v = np.asarray(b, dtype=np.float64).reshape(-1)
    if u.shape != (2,) or v.shape != (2,):
        return float("nan")
    nu = float(np.hypot(u[0], u[1]))
    nv = float(np.hypot(v[0], v[1]))
    if not (math.isfinite(nu) and math.isfinite(nv)) or nu <= 0.0 or nv <= 0.0:
        return float("nan")
    cos = abs(float(u @ v) / (nu * nv))
    return float(np.degrees(math.acos(min(1.0, max(0.0, cos)))))


def plane_switched(angle_deg, *, tol_deg: float = PLANE_SWITCH_TOL_DEG) -> bool:
    """True where a band sits on a different family than the one it was aimed at.

    A NaN angle counts as switched: an unmeasurable normal is not evidence that
    the run stayed in the intended family, and the fail-safe direction is to treat
    the intended-family score as MISSING.
    """
    a = float(angle_deg) if angle_deg is not None else float("nan")
    return not (math.isfinite(a) and a <= float(tol_deg))


def conjugate_family(nhat_ref, L: float, gamma: float = 0.0) -> tuple[np.ndarray, float]:
    """The OTHER low-index stripe family admitted by the periodic cell, chosen
    from the canonical list.

    NOT a maximum-shear plane, and the name is legacy: see :data:`FAMILIES`.
    The plane-switch verification reports 358 of 401 switching runs at
    exactly ``90 - arctan(gamma)`` degrees from the reference normal -- 78.69 deg
    at ``gamma = 0.20``. That angle is an ALGEBRAIC IDENTITY of the Lees-Edwards
    dual basis ``k = (2 pi / L) (p, q - p gamma)``: it is the separation between
    the two lowest-index families, i.e. a definition of the family list rather
    than a discovery about slip directions. What IS empirical is only that runs
    switch between the two lowest-index families at all.

    Rather than hard-coding ``(p, q) = (1, 0)``, this picks the member of
    :func:`band_families` whose fold-to-``[0, 90]`` angle to ``nhat_ref`` is
    closest to that separation, breaking ties toward the LONGER period (the
    lower-order, resolvable family).

    Raises if the reference normal is not usable, because silently returning the
    reference family again would make the campaign scan one family while claiming
    to scan two.
    """
    n_ref = np.asarray(nhat_ref, dtype=np.float64).reshape(-1)
    if n_ref.shape != (2,) or not np.all(np.isfinite(n_ref)) or not np.any(n_ref != 0.0):
        raise ValueError("nhat_ref must be a finite non-zero length-2 vector")
    target = 90.0 - float(np.degrees(math.atan(abs(float(gamma)))))
    best = None
    best_key = None
    for nhat, period in band_families(float(L), float(gamma)):
        ang = family_angle_deg(nhat, n_ref)
        if not math.isfinite(ang) or ang <= PLANE_SWITCH_TOL_DEG:
            continue
        key = (abs(ang - target), -float(period))
        if best_key is None or key < best_key:
            best_key, best = key, (np.asarray(nhat, dtype=np.float64), float(period))
    if best is None:
        raise RuntimeError(
            "no conjugate family found: every canonical stripe family lies "
            f"within {PLANE_SWITCH_TOL_DEG} deg of the reference normal"
        )
    return best


# --------------------------------------------------------------------------- #
# The line integral: a plane is codimension 1, so its score is a slab mean
# --------------------------------------------------------------------------- #


def plane_offsets(pos, L: float, normal, period: float, gamma: float = 0.0):
    """Offset along ``normal`` of every particle, in ``[0, period)``.

    This is :func:`codimension.perturb.placement.affine_offset` vectorised over particles, and
    it must stay that: a parent-frame coordinate has to be advected by
    ``x -> x + gamma y`` before it can be compared with a band offset measured
    after shear, because the stripe families are reciprocal directions of the
    SHEARED cell.

    PERIODICITY, and why this is the right minimum image. ``kernels.minimum_image``
    is the minimum image of a POINT pair: it wraps ``dy`` by ``L`` and then shifts
    ``dx`` by ``iy * gamma * L``, the Lees-Edwards cell vector. A plane is not a
    point -- its periodic images are a stack of parallel planes spaced ``period``
    apart along ``normal`` -- so its minimum image is the wrap of the offset
    difference by ``period``, which is what :func:`plane_slab` does. Wrapping the
    full separation vector by ``L`` instead would clip at ``L / 2`` in a direction
    the plane does not have and would mix in the in-plane coordinate.

    The result is invariant under BOTH cell vectors of the undeformed parent, so
    it does not matter which periodic image of a particle is supplied: with
    ``k = (2 pi / period) normal`` from :func:`band_families`, ``k . (L, 0)`` and
    ``k . (gamma L, L)`` are both integer multiples of ``2 pi`` and the same
    holds for the parent lattice through the affine map. ``tests/test_planesel.py``
    asserts that invariance rather than trusting this paragraph.
    """
    p = np.asarray(pos, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or p.shape[0] == 0:
        raise ValueError("pos must have shape (N, 2) with N > 0")
    n = np.asarray(normal, dtype=np.float64).reshape(-1)
    if n.shape != (2,) or not np.all(np.isfinite(n)):
        raise ValueError("normal must be a finite length-2 vector")
    norm = float(np.hypot(n[0], n[1]))
    if norm <= 0.0:
        raise ValueError("normal must be non-zero")
    n = n / norm
    per = float(period)
    if not math.isfinite(per) or per <= 0.0:
        raise ValueError("period must be positive and finite")
    deformed_x = p[:, 0] + float(gamma) * p[:, 1]
    s = deformed_x * n[0] + p[:, 1] * n[1]
    return np.mod(s, per)


def plane_slab(
    pos,
    L: float,
    normal,
    offset: float,
    halfwidth: float,
    *,
    period: float | None = None,
    gamma: float = 0.0,
):
    """``(mask, signed_distance)`` of the particles inside the slab.

    ``signed_distance`` is the periodic offset difference wrapped into
    ``[-period/2, period/2)``, i.e. exactly
    ``codimension.perturb.placement.placement_error(offset, particle_offset, period)`` evaluated
    per particle; ``tests/test_planesel.py`` asserts that identity so the two can
    never drift. ``mask`` is ``|signed_distance| <= halfwidth``, so the slab is
    closed and symmetric about the plane.
    """
    per = float(L) if period is None else float(period)
    hw = float(halfwidth)
    if not math.isfinite(hw) or hw <= 0.0:
        raise ValueError("halfwidth must be positive and finite")
    s = plane_offsets(pos, L, normal, per, gamma=gamma)
    d = np.mod(s - float(offset) + 0.5 * per, per) - 0.5 * per
    return np.abs(d) <= hw, d


def plane_score(
    pos,
    diam,
    L: float,
    propensity,
    normal,
    offset: float,
    halfwidth: float,
    *,
    period: float | None = None,
    gamma: float = 0.0,
    min_in_slab: int = MIN_IN_SLAB,
) -> float:
    """Mean ``propensity`` over the particles within ``halfwidth`` of the plane.

    THE LINE INTEGRAL. The plane is ``{r : r . normal = offset (mod period)}`` in
    the frame the band is measured in; ``pos`` is in the undeformed parent frame
    and is advected into that frame by :func:`plane_offsets`. Higher score means
    SOFTER plane (:data:`SOFTNESS_HIGHER_IS_SOFTER`).

    The mean is UNWEIGHTED. ``diam`` is accepted for interface parity with the
    other field functions of this project and is validated, not used as a weight:
    a diameter-weighted mean would make the score depend on the size distribution
    inside the slab, which is a composition fact and not a softness fact.

    Returns NaN, never a number, when the slab holds fewer than ``min_in_slab``
    particles or when every value in it is non-finite: a slab mean over three
    particles is a sample, not an integral, and :func:`rank_planes` must be able
    to drop it rather than rank it.
    """
    p = np.asarray(pos, dtype=np.float64)
    f = np.asarray(propensity, dtype=np.float64).reshape(-1)
    if f.shape != (p.shape[0],):
        raise ValueError("propensity must have shape (N,) matching pos")
    d = np.asarray(diam, dtype=np.float64).reshape(-1)
    if d.shape != (p.shape[0],):
        raise ValueError("diam must have shape (N,) matching pos")
    mask, _ = plane_slab(
        p, L, normal, offset, halfwidth, period=period, gamma=gamma
    )
    good = mask & np.isfinite(f)
    if int(np.count_nonzero(good)) < int(min_in_slab):
        return float("nan")
    return float(np.mean(f[good]))


def grid_plane_score(
    centres,
    L: float,
    values,
    normal,
    offset: float,
    halfwidth: float,
    *,
    period: float | None = None,
    gamma: float = 0.0,
    min_in_slab: int = 3,
) -> float:
    """The SECONDARY estimator: the same slab mean over score-GRID sites.

    The retrospective codimension result was measured this
    way -- as a mean of ``local_propensity_mean`` (itself a shell mean of radius
    ``r_pert``) over the score-grid sites inside the slab. It is reported here
    alongside the per-particle integral so that the two estimators of the same
    quantity can be compared per glass, but it is NOT what selects the arms: it
    smooths the field twice (once over the shell, once over the slab) and its
    effective width is therefore wider than the slab it is named for.
    ``min_in_slab`` is lower because the grid is coarse (256 sites, spacing
    ``L / 16``).
    """
    c = np.asarray(centres, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    if c.ndim != 2 or c.shape[1] != 2 or v.shape != (c.shape[0],):
        raise ValueError("centres must be (M, 2) and values (M,)")
    mask, _ = plane_slab(c, L, normal, offset, halfwidth, period=period, gamma=gamma)
    good = mask & np.isfinite(v)
    if int(np.count_nonzero(good)) < int(min_in_slab):
        return float("nan")
    return float(np.mean(v[good]))


# --------------------------------------------------------------------------- #
# The selection rule
# --------------------------------------------------------------------------- #


def rank_planes(
    pos,
    diam,
    L: float,
    propensity,
    *,
    nhat_ref,
    period_ref: float,
    gamma: float = 0.0,
    halfwidth: float = DEFAULT_HALFWIDTH,
    n_offsets: int = N_OFFSETS,
    min_in_slab: int = MIN_IN_SLAB,
    grid_centres=None,
    grid_values=None,
) -> pd.DataFrame:
    """Every candidate plane of this glass, ranked by integrated softness.

    Scans BOTH families -- the reference band-normal family and its
    :func:`conjugate_family` -- at ``n_offsets`` equally spaced offsets each, and
    returns one row per candidate sorted by ``plane_score`` DESCENDING, so row 0
    is the SOFTEST plane and the last row is the STIFFEST
    (:data:`SOFTNESS_HIGHER_IS_SOFTER`).

    The conjugate family is scanned because 37 % of edited runs in the existing
    map form their band on it: a selector that could not name it would be unable
    to aim at the plane a third of glasses actually use.

    Rows whose slab is too thin to integrate score NaN and are placed last with
    ``rank = -1``, never silently sorted into the middle.
    """
    p = np.asarray(pos, dtype=np.float64)
    n_off = int(n_offsets)
    if n_off < 2:
        raise ValueError("n_offsets must be at least 2")
    hw = float(halfwidth)
    ref = np.asarray(nhat_ref, dtype=np.float64).reshape(-1)
    ref = ref / float(np.hypot(ref[0], ref[1]))
    conj_n, conj_p = conjugate_family(ref, float(L), float(gamma))
    families = {
        "reference": (ref, float(period_ref)),
        "conjugate": (conj_n, float(conj_p)),
    }
    if tuple(families) != FAMILIES:
        raise RuntimeError("scanned families drifted from the declared FAMILIES")

    rows: list[dict] = []
    for name in FAMILIES:
        nhat, period = families[name]
        offsets = (np.arange(n_off, dtype=np.float64) + OFFSET_GRID_PHASE) * (
            period / n_off
        )
        for k, off in enumerate(offsets):
            mask, _ = plane_slab(
                p, L, nhat, float(off), hw, period=period, gamma=gamma
            )
            score = plane_score(
                p,
                diam,
                L,
                propensity,
                nhat,
                float(off),
                hw,
                period=period,
                gamma=gamma,
                min_in_slab=min_in_slab,
            )
            grid = float("nan")
            if grid_centres is not None and grid_values is not None:
                grid = grid_plane_score(
                    grid_centres,
                    L,
                    grid_values,
                    nhat,
                    float(off),
                    hw,
                    period=period,
                    gamma=gamma,
                )
            rows.append(
                {
                    "family": name,
                    "is_reference_family": bool(name == "reference"),
                    "normal_x": float(nhat[0]),
                    "normal_y": float(nhat[1]),
                    "normal_angle_deg": normal_angle_deg(nhat),
                    "angle_to_ref_deg": family_angle_deg(nhat, ref),
                    "period": float(period),
                    "offset_index": int(k),
                    "offset": float(off),
                    "halfwidth": hw,
                    "n_offsets": n_off,
                    "n_in_slab": int(np.count_nonzero(mask)),
                    "plane_score": score,
                    "plane_score_grid": grid,
                }
            )
    out = pd.DataFrame(rows)
    finite = np.isfinite(out["plane_score"].to_numpy(dtype=float))
    out = pd.concat(
        [
            out[finite].sort_values(
                ["plane_score", "family", "offset_index"],
                ascending=[False, True, True],
                kind="mergesort",
            ),
            out[~finite],
        ],
        ignore_index=True,
    )
    rank = np.full(len(out), -1, dtype=int)
    rank[: int(finite.sum())] = np.arange(1, int(finite.sum()) + 1, dtype=int)
    out["rank"] = rank
    out["n_candidate_planes"] = int(finite.sum())
    return out.reset_index(drop=True)


def select_planes(ranked: pd.DataFrame, *, eligible_families=None) -> dict:
    """``{"high": row, "low": row, ...}``: the softest and the stiffest plane.

    ``high`` is the maximum of the integrated softness and is the TREATMENT.
    ``low`` is the minimum and is the paired anti-arm. Ties are broken by the
    deterministic sort of :func:`rank_planes`, so the choice is reproducible.

    ``eligible_families`` restricts which families a selection may be drawn from
    (see :data:`SELECTOR_VARIANTS`); ``None`` means all of them, which is the
    as-launched declared behaviour. Planes outside the eligible set are still
    SCORED and still appear in the returned diagnostics -- restricting the
    selection must not hide the alternative it declined.

    Also returns the cross-family decision diagnostics, so the campaign's own
    records answer "was the family choice a coin flip on noise?" without
    re-deriving anything:

    ``high_cross_family_margin``
        the chosen plane's score minus the best score in the OTHER families.
    ``within_family_spread``
        max minus min over the offsets of the chosen plane's own family.
    ``high_margin_over_spread``
        their ratio. Small means the family choice carried little information.
    """
    good = ranked[ranked["rank"].to_numpy(dtype=int) > 0]
    if len(good) < 2:
        raise RuntimeError(
            f"need at least two scorable candidate planes, got {len(good)}"
        )
    pool = good
    if eligible_families is not None:
        fams = [str(f) for f in eligible_families]
        pool = good[good["family"].astype(str).isin(fams)]
        if len(pool) < 2:
            raise RuntimeError(
                "need at least two scorable candidate planes in the eligible "
                f"families {fams}, got {len(pool)}"
            )
    high = pool.iloc[0].to_dict()
    low = pool.iloc[-1].to_dict()

    own = good[good["family"].astype(str) == str(high["family"])]
    other = good[good["family"].astype(str) != str(high["family"])]

    def _spread(block):
        if not len(block):
            return float("nan")
        return float(block["plane_score"].max() - block["plane_score"].min())

    def _sd(block):
        if len(block) < 2:
            return float("nan")
        return float(block["plane_score"].std(ddof=1))

    spread = _spread(own)
    other_spread = _spread(other)
    margin = (
        float(high["plane_score"]) - float(other["plane_score"].max())
        if len(other)
        else float("nan")
    )
    return {
        "high": high,
        "low": low,
        "eligible_families": (
            list(FAMILIES) if eligible_families is None else [str(f) for f in eligible_families]
        ),
        "high_cross_family_margin": margin,
        "within_family_spread": spread,
        "other_family_spread": other_spread,
        "within_family_sd": _sd(own),
        "other_family_sd": _sd(other),
        # The within-glass mechanism statistic: did the argmax go to this glass's
        # NOISIER family? No population claim about which family is noisier is
        # made anywhere -- see SELECTOR_VARIANTS.
        "chosen_family_has_larger_spread": (
            bool(spread > other_spread)
            if math.isfinite(spread) and math.isfinite(other_spread)
            else False
        ),
        "high_margin_over_spread": (
            float(margin / spread)
            if math.isfinite(margin) and math.isfinite(spread) and spread > 0.0
            else float("nan")
        ),
    }


# --------------------------------------------------------------------------- #
# Arm geometry: a plane is a line, so an edit needs one in-plane coordinate
# --------------------------------------------------------------------------- #


def plane_edit_center(anchor, nhat, period: float, gamma: float, offset: float, L: float):
    """The point ON the plane that the matched edit is centred at.

    Takes ``anchor`` (the box centre, in production) and slides it along ``nhat``
    onto the plane at ``offset``, using
    :func:`codimension.perturb.placement.parent_frame_shift` -- the same function that builds the
    placement pilot's oracle snap and its displaced arm -- so the translation is
    the existing operator and not a new one.

    WHY THE IN-PLANE COORDINATE IS FIXED RATHER THAN SEARCHED. The ALONG-plane
    coordinate is measured NULL against placement error (rho = -0.009, CI
    [-0.077, +0.058], and still null partialling ACROSS out), so searching over it
    would spend the arms' one degree of freedom on a coordinate the material does
    not feel, and letting the two arms differ in it would introduce an
    uncontrolled difference for no expected gain. Anchoring both arms at the same
    point makes the in-plane coordinate matched by construction: the arms differ
    ONLY in which plane they sit on.

    By construction ``affine_offset(result, nhat, period, gamma) == offset`` to
    round-off; ``tests/test_planesel.py`` asserts it.
    """
    a = np.asarray(anchor, dtype=np.float64).reshape(-1)
    if a.shape != (2,):
        raise ValueError("anchor must be a length-2 coordinate")
    per = float(period)
    current = affine_offset(a, nhat, per, float(gamma))
    delta = placement_error(current, float(offset), per)
    if not math.isfinite(delta):
        return np.mod(a, float(L))
    shift = parent_frame_shift(nhat, per, float(gamma), fraction=delta / per)
    return np.mod(a + shift, float(L))


def displaced_center(center, nhat, period: float, gamma: float, L: float):
    """``center`` shifted half a period along ``nhat``: the same edit, wrong place.

    Literally ``codimension.perturb.placement._matched_reference``'s two lines, and identical in
    definition to :func:`codimension.selectors.dusel.displaced_center`, calling the shared
    :func:`codimension.perturb.placement.parent_frame_shift` rather than recomputing a
    half-period translation. Note the shift is along the TARGET plane's normal,
    not the reference band normal, so the control is displaced off the plane the
    treatment aimed at -- which is the plane the contrast is about.
    """
    shift = parent_frame_shift(
        np.asarray(nhat, dtype=np.float64), float(period), float(gamma), fraction=0.5
    )
    return np.mod(np.asarray(center, dtype=np.float64) + shift, float(L))


def arm_centers(payload: dict, selection: dict) -> tuple[dict, dict]:
    """``(centers, planes)`` per arm for one glass.

    Both plane arms are anchored at the box centre, so their in-plane coordinate
    is identical and only the plane differs. The displaced control is half a
    period off the treatment plane along that plane's own normal.
    """
    L = float(payload["L"])
    gamma = float(payload["gamma_field"])
    anchor = np.array([0.5 * L, 0.5 * L], dtype=np.float64)
    centers: dict[str, np.ndarray] = {}
    planes: dict[str, dict] = {}
    for arm in (TREATMENT_ARM, ANTI_ARM):
        rec = selection[ARM_SOURCE_PLANE[arm]]
        nhat = np.array([rec["normal_x"], rec["normal_y"]], dtype=np.float64)
        centers[arm] = plane_edit_center(
            anchor, nhat, float(rec["period"]), gamma, float(rec["offset"]), L
        )
        planes[arm] = dict(rec)
    # The control is displaced from whichever arm shares its source plane, so the
    # pair (that arm, displaced) is the identical edit in two places.
    source_arm = next(
        arm
        for arm in (TREATMENT_ARM, ANTI_ARM)
        if ARM_SOURCE_PLANE[arm] == ARM_SOURCE_PLANE[CONTROL_ARM]
    )
    src = selection[ARM_SOURCE_PLANE[CONTROL_ARM]]
    src_n = np.array([src["normal_x"], src["normal_y"]], dtype=np.float64)
    centers[CONTROL_ARM] = displaced_center(
        centers[source_arm], src_n, float(src["period"]), gamma, L
    )
    planes[CONTROL_ARM] = dict(src)
    return centers, planes


# --------------------------------------------------------------------------- #
# Stage 1: prepare, unedited reference shear, propensity field, plane ranking
# --------------------------------------------------------------------------- #


def _planesel_reference(job) -> dict:
    """Module-level, picklable stage-1 worker (macOS spawn safe).

    Delegates parent preparation, the unedited reference shear, the reference
    band family, the tile grid and the dense score grid to
    :func:`codimension.perturb.controllability._reference_worker` -- exactly ONE shear -- then
    adds the PER-PARTICLE propensity field and the plane ranking, neither of which
    costs a shear. ``_reference_worker`` computes the same tensor internally and
    keeps only shell means of it, so the field is recomputed here (one Hessian
    pseudo-inverse, seconds against a shear of minutes) rather than reaching into
    that function's internals.
    """
    (
        base_job,
        halfwidth,
        n_offsets,
        halfwidth_grid,
        selector_variant,
    ) = job
    variant = str(selector_variant)
    if variant not in SELECTOR_VARIANTS:
        raise ValueError(
            f"unknown selector variant {variant!r}; expected one of "
            f"{tuple(SELECTOR_VARIANTS)}"
        )
    eligible = SELECTOR_VARIANTS[variant]
    payload = _reference_worker(base_job)

    pos = np.ascontiguousarray(payload["pos"], dtype=np.float64)
    diam = np.ascontiguousarray(payload["diam"], dtype=np.float64)
    L = float(payload["L"])
    labels, _ = thermal_labels(pos, diam, L, PropensityConfig())
    propensity = np.ascontiguousarray(labels[SOFTNESS_FIELD], dtype=np.float64)

    ranked = rank_planes(
        pos,
        diam,
        L,
        propensity,
        nhat_ref=payload["nhat_ref"],
        period_ref=float(payload["period_ref"]),
        gamma=float(payload["gamma_field"]),
        halfwidth=float(halfwidth),
        n_offsets=int(n_offsets),
        grid_centres=payload["score_centres"],
        grid_values=payload["prop_score"],
    )
    selection = select_planes(ranked, eligible_families=eligible)
    centers, planes = arm_centers(payload, selection)

    # Stability of the SELECTION across slab half-widths. A receipt, not a knob:
    # the arms come from `halfwidth` alone and these extra rankings cannot change
    # them. Recorded so "the answer depended on the one free parameter" is a
    # checkable statement rather than an assertion.
    stability: list[dict] = []
    for hw in tuple(halfwidth_grid):
        r = rank_planes(
            pos,
            diam,
            L,
            propensity,
            nhat_ref=payload["nhat_ref"],
            period_ref=float(payload["period_ref"]),
            gamma=float(payload["gamma_field"]),
            halfwidth=float(hw),
            n_offsets=int(n_offsets),
        )
        s = select_planes(r, eligible_families=eligible)
        stability.append(
            {
                "parent_index": int(payload["parent_index"]),
                "parent_id": str(payload["parent_id"]),
                "halfwidth": float(hw),
                "high_family": str(s["high"]["family"]),
                "high_offset": float(s["high"]["offset"]),
                "high_score": float(s["high"]["plane_score"]),
                "low_family": str(s["low"]["family"]),
                "low_offset": float(s["low"]["offset"]),
                "low_score": float(s["low"]["plane_score"]),
                "same_high_as_frozen": bool(
                    str(s["high"]["family"]) == str(selection["high"]["family"])
                    and abs(
                        placement_error(
                            float(selection["high"]["offset"]),
                            float(s["high"]["offset"]),
                            float(s["high"]["period"]),
                        )
                    )
                    <= float(selection["high"]["period"]) / float(n_offsets)
                ),
            }
        )

    ranked = ranked.assign(
        parent_index=int(payload["parent_index"]),
        parent_id=str(payload["parent_id"]),
        L=L,
        gamma_field=float(payload["gamma_field"]),
        softness_field=SOFTNESS_FIELD,
        selected_high=(ranked["rank"].to_numpy(dtype=int) == 1),
        selected_low=(
            ranked["rank"].to_numpy(dtype=int)
            == int(ranked["n_candidate_planes"].iloc[0])
        ),
    )
    payload["plane_scores"] = ranked
    payload["plane_selection"] = selection
    payload["plane_stability"] = pd.DataFrame(stability)
    payload["centers"] = centers
    payload["arm_plane"] = planes
    payload["halfwidth"] = float(halfwidth)
    payload["n_offsets"] = int(n_offsets)
    payload["selector_variant"] = variant
    payload["eligible_families"] = ",".join(eligible)
    payload["high_cross_family_margin"] = float(selection["high_cross_family_margin"])
    payload["within_family_spread"] = float(selection["within_family_spread"])
    payload["other_family_spread"] = float(selection["other_family_spread"])
    payload["within_family_sd"] = float(selection["within_family_sd"])
    payload["other_family_sd"] = float(selection["other_family_sd"])
    payload["chosen_family_has_larger_spread"] = bool(
        selection["chosen_family_has_larger_spread"]
    )
    payload["high_margin_over_spread"] = float(selection["high_margin_over_spread"])
    payload["propensity_field_min"] = float(np.nanmin(propensity))
    payload["propensity_field_max"] = float(np.nanmax(propensity))
    return payload


# --------------------------------------------------------------------------- #
# Stage 2: one arm on one glass
# --------------------------------------------------------------------------- #


def _planesel_arm(job) -> dict:
    """Module-level, picklable stage-2 worker: one shear of one arm of one glass.

    Scores the band THREE ways and labels each: in the family of the plane the
    edit was aimed at (the endpoint), in the band's OWN best-ranked family, and in
    the reference family (for comparability with
    ``results/controllability_map.parquet``). Which of the three a number came
    from is never ambiguous in the output.

    The last element is the AQS ``stepper``, positional and required for the same
    reason it is on the stage-1 job: a missing element must break the unpack, not
    quietly revert the shear to FIRE. It is echoed into the row so every arm
    carries a receipt of which minimizer produced it.
    """
    (
        payload,
        arm,
        gamma_max,
        dgamma,
        ftol,
        flow_window,
        dose,
        r_pert,
        target_norm,
        stepper,
    ) = job
    t0 = time.perf_counter()
    if arm not in PLANESEL_ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {PLANESEL_ARMS}")

    pos = np.ascontiguousarray(payload["pos"], dtype=np.float64)
    diam = np.ascontiguousarray(payload["diam"], dtype=np.float64)
    L = float(payload["L"])
    nhat_ref = np.asarray(payload["nhat_ref"], dtype=np.float64)
    period_ref = float(payload["period_ref"])
    gamma_field = float(payload["gamma_field"])
    center = np.asarray(payload["centers"][arm], dtype=np.float64)
    plane = dict(payload["arm_plane"][arm])
    nhat_tgt = np.array([plane["normal_x"], plane["normal_y"]], dtype=np.float64)
    period_tgt = float(plane["period"])

    edited, prov = apply_matched_shell_edit(
        pos,
        L,
        center,
        delta=float(dose),
        r_pert=float(r_pert),
        seed=int(payload["edit_seed"]),
        target_norm=float(target_norm),
    )
    # ref_gamma is pinned to flow_window[0] inside _shear_and_phenotype, and
    # accumulated_flow_field raises if that reference configuration is absent, so
    # the NaN-localisation bug cannot pass silently.
    run = _shear_and_phenotype(
        edited,
        diam,
        L,
        gamma_max=float(gamma_max),
        dgamma=float(dgamma),
        ftol=float(ftol),
        flow_window=tuple(flow_window),
        edit_center=center,
        stepper=str(stepper),
    )

    nhat_own = np.array(
        [run["band_normal_own_x"], run["band_normal_own_y"]], dtype=np.float64
    )
    period_own = float(run["band_period_own"])

    # --- (1) THE ENDPOINT: scored in the TARGET plane's own family. ---------- #
    _, _, measured_tgt, snr_tgt = band_phase(
        run["acc"], run["pos_field"], L, run["gamma_field"],
        nhat=nhat_tgt, period=period_tgt,
    )
    intended_tgt = affine_offset(center, nhat_tgt, period_tgt, gamma_field)
    err_tgt = placement_error(intended_tgt, measured_tgt, period_tgt)
    abs_err = float(abs(err_tgt)) if math.isfinite(err_tgt) else float("nan")

    # --- (2) Scored in the band's OWN best-ranked family. ------------------- #
    intended_own = affine_offset(center, nhat_own, period_own, gamma_field)
    err_own = placement_error(intended_own, float(run["band_offset_own"]), period_own)
    abs_err_own = float(abs(err_own)) if math.isfinite(err_own) else float("nan")

    # --- (3) Scored in the REFERENCE family, for map comparability. --------- #
    _, _, measured_ref, snr_ref_family = band_phase(
        run["acc"], run["pos_field"], L, run["gamma_field"],
        nhat=nhat_ref, period=period_ref,
    )
    intended_ref = affine_offset(center, nhat_ref, period_ref, gamma_field)
    err_ref = placement_error(intended_ref, measured_ref, period_ref)
    abs_err_ref = float(abs(err_ref)) if math.isfinite(err_ref) else float("nan")

    # The one geometric variable already known to dominate placement: how far the
    # edit sits from the band the UNEDITED glass chose, in the reference family.
    incumbent_err = placement_error(intended_ref, float(payload["offset_ref"]), period_ref)
    dist_incumbent = (
        float(abs(incumbent_err)) if math.isfinite(incumbent_err) else float("nan")
    )

    # Capture. The declared tolerance is the SLAB HALF-WIDTH the plane was
    # scored with -- "the band landed on the plane" means inside the slab that
    # defined it -- and the chance level is the fraction of the period that slab
    # occupies. The tile-width tolerance of the existing map is also recorded so
    # the existing map's 0.2935-against-0.1778 capture rate remains comparable.
    # 0.1778 is the MEAN of the map's per-row capture_chance (which takes values
    # 0.1667, 0.2 and 0.3 as the tile-width projection varies with the band
    # normal); 0.1667 is its MEDIAN and is the wrong number to quote against a
    # mean capture rate.
    hw = float(payload["halfwidth"])
    captured = capture_indicator(abs_err, hw)
    capture_chance = (
        float(min(1.0, 2.0 * hw / period_tgt))
        if math.isfinite(period_tgt) and period_tgt > 0.0
        else float("nan")
    )
    tile_tol = capture_tolerance(float(payload["tile_width"]), nhat_tgt)
    captured_tile_tol = capture_indicator(abs_err, tile_tol)

    angle_tgt = family_angle_deg(nhat_own, nhat_tgt)
    angle_ref = family_angle_deg(nhat_own, nhat_ref)
    switched_tgt = plane_switched(angle_tgt)
    switched_ref = plane_switched(angle_ref)

    obs = dict(run["observables"])
    if not np.isfinite(obs.get("loc_frac", np.nan)):
        raise RuntimeError(
            "localisation observables came back NaN: the flow-window reference "
            f"configuration is missing for arm {arm!r} of {payload['parent_id']}. "
            "ref_gamma must equal flow_window[0]; see "
            "placement._shear_and_phenotype and "
            "phenotype.require_flow_window_reference."
        )

    u_before = float(payload["u_inherent_before"])
    du = float(run["u_inherent_after"]) - u_before
    pressure_rise = float(run["pressure_after"]) - float(payload["pressure_before"])

    # The displaced control's edit sits half a period OFF the plane it was
    # displaced from, so that plane's integrated softness, rank and slab
    # occupancy are NOT measurements of the displaced site. They are kept under
    # explicit ``_source_plane`` names and the selector columns themselves are
    # NaN for that arm, because a covariate attached to the wrong location is a
    # WRONG number rather than a missing one -- the exact error class that killed
    # the keystone claim. Same convention as ``codimension.selectors.dusel._dusel_arm``.
    on_source_plane = bool(arm != CONTROL_ARM)

    def _at_edit_site(value):
        return value if on_source_plane else float("nan")

    row: dict[str, Any] = {
        "arm": str(arm),
        "is_treatment": bool(arm == TREATMENT_ARM),
        "source_plane": str(ARM_SOURCE_PLANE[arm]),
        "uses_future_information": bool(arm == CONTROL_ARM),
        "edit_is_on_target_plane": on_source_plane,
        "parent_index": int(payload["parent_index"]),
        "parent_id": str(payload["parent_id"]),
        "parent_seed": int(payload["parent_seed"]),
        "n": int(payload["n"]),
        "T_prep": float(payload["T_prep"]),
        "L": L,
        "gamma_max": float(gamma_max),
        "dgamma": float(dgamma),
        # Which minimizer actually ran this shear. A receipt, not a knob: the
        # protocol is identical either way, and a campaign that believed it had
        # the Newton speedup can be checked against this column instead of
        # against a launch command nobody kept.
        "stepper": str(stepper),
        "ref_gamma": float(flow_window[0]),
        "flow_window_lo": float(flow_window[0]),
        "flow_window_hi": float(flow_window[1]),
        "dose": float(dose),
        "r_pert": float(r_pert),
        "target_norm": float(target_norm),
        # --- Selector provenance: the plane, and its integrated softness. --- #
        "softness_field": SOFTNESS_FIELD,
        "softness_higher_is_softer": bool(SOFTNESS_HIGHER_IS_SOFTER),
        "halfwidth": hw,
        "n_offsets": int(payload["n_offsets"]),
        # Which selector produced this row. The as-launched cross-family variant
        # is the declared primary; incumbent_family_only is the explicitly
        # labelled secondary. Stamped per row so the two can never be pooled by
        # accident.
        "selector_variant": str(payload.get("selector_variant", DEFAULT_SELECTOR_VARIANT)),
        "eligible_families": str(payload.get("eligible_families", ",".join(FAMILIES))),
        # Was the family choice informative, or a coin flip on noise amplitude?
        "high_cross_family_margin": float(
            payload.get("high_cross_family_margin", float("nan"))
        ),
        "within_family_spread": float(
            payload.get("within_family_spread", float("nan"))
        ),
        "other_family_spread": float(payload.get("other_family_spread", float("nan"))),
        "within_family_sd": float(payload.get("within_family_sd", float("nan"))),
        "other_family_sd": float(payload.get("other_family_sd", float("nan"))),
        "chosen_family_has_larger_spread": bool(
            payload.get("chosen_family_has_larger_spread", False)
        ),
        "high_margin_over_spread": float(
            payload.get("high_margin_over_spread", float("nan"))
        ),
        # Selector values AT THE EDIT SITE. NaN on the displaced control, which
        # does not sit on the plane these describe.
        "plane_score": _at_edit_site(float(plane["plane_score"])),
        "plane_score_grid": _at_edit_site(float(plane["plane_score_grid"])),
        "plane_rank": _at_edit_site(float(plane["rank"])),
        "plane_n_in_slab": _at_edit_site(float(plane["n_in_slab"])),
        "target_offset_selected": _at_edit_site(float(plane["offset"])),
        # ... and the same numbers labelled as belonging to the SOURCE plane, so
        # nothing is lost, only correctly attributed.
        "plane_score_source_plane": float(plane["plane_score"]),
        "plane_score_grid_source_plane": float(plane["plane_score_grid"]),
        "plane_rank_source_plane": int(plane["rank"]),
        "plane_n_in_slab_source_plane": int(plane["n_in_slab"]),
        "source_plane_offset": float(plane["offset"]),
        "n_candidate_planes": int(plane["n_candidate_planes"]),
        # The FAMILY is a property of the scanned direction, not of a location,
        # so it is a real description of the displaced arm too.
        "target_family": str(plane["family"]),
        "target_is_reference_family": bool(plane["is_reference_family"]),
        "band_normal_target_x": float(nhat_tgt[0]),
        "band_normal_target_y": float(nhat_tgt[1]),
        "band_period_target": period_tgt,
        "target_angle_to_ref_deg": float(plane["angle_to_ref_deg"]),
        # --- Geometry / covariates. ----------------------------------------- #
        "dist_to_incumbent_band": dist_incumbent,
        "dist_to_box_centre": float(
            np.hypot(center[0] - 0.5 * L, center[1] - 0.5 * L)
        ),
        # Distance to the TREATMENT arm's edit centre. Two arms centred on the
        # same point are the identical edit, i.e. a degenerate pair rather than a
        # contrast; :data:`OFFSET_GRID_PHASE` makes that impossible by
        # construction and this column is the receipt that says so per run. It
        # also flags near-coincidence, where the two edit shells overlap.
        "arm_center_separation": float(
            periodic_distance(center, payload["centers"][TREATMENT_ARM], L)
        ),
        "gamma_c": float(payload["gamma_c"]),
        # --- Edit provenance. ----------------------------------------------- #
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
        # --- Reference band (unedited run). --------------------------------- #
        "band_normal_ref_x": float(nhat_ref[0]),
        "band_normal_ref_y": float(nhat_ref[1]),
        "band_period_ref": period_ref,
        "band_offset_ref": float(payload["offset_ref"]),
        "band_snr_ref": float(payload["snr_ref"]),
        "gamma_field": gamma_field,
        "band_field_source_ref": str(payload["band_field_source_ref"]),
        # --- Edited band, its OWN family. ----------------------------------- #
        "band_normal_own_x": float(nhat_own[0]),
        "band_normal_own_y": float(nhat_own[1]),
        "band_period_own": period_own,
        "band_offset_own": float(run["band_offset_own"]),
        "band_snr_own": float(run["band_snr_own"]),
        "band_field_source": str(run["band_field_source"]),
        # --- (1) THE ENDPOINT, in the target plane's family. ---------------- #
        "intended_offset": float(intended_tgt),
        "measured_offset": float(measured_tgt),
        "measured_snr_target_family": float(snr_tgt),
        "placement_error": float(err_tgt) if math.isfinite(err_tgt) else float("nan"),
        "abs_placement_error": abs_err,
        "chance_abs": (
            float(period_tgt / 4.0) if math.isfinite(period_tgt) else float("nan")
        ),
        "chi": chi_from_error(abs_err, period_tgt),
        "captured": captured,
        "capture_tol": hw,
        "capture_chance": capture_chance,
        "captured_tile_tol": captured_tile_tol,
        "capture_tol_tile": tile_tol,
        # --- (2) In the band's own family. ---------------------------------- #
        "intended_offset_own_family": float(intended_own),
        "abs_placement_error_own_family": abs_err_own,
        "chi_own_family": chi_from_error(abs_err_own, period_own),
        # --- (3) In the reference family, for map comparability. ------------ #
        "intended_offset_ref_family": float(intended_ref),
        "measured_offset_ref_family": float(measured_ref),
        "measured_snr_ref_family": float(snr_ref_family),
        "abs_placement_error_ref_family": abs_err_ref,
        # --- Plane switching: MISSING data, not noisy data. ----------------- #
        "plane_switch_angle_deg": float(angle_tgt),
        "plane_switched": bool(switched_tgt),
        "plane_switch_angle_vs_ref_deg": float(angle_ref),
        "plane_switched_vs_ref": bool(switched_ref),
        "abs_placement_error_scorable": float("nan") if switched_tgt else abs_err,
        "abs_placement_error_ref_scorable": (
            float("nan") if switched_ref else abs_err_ref
        ),
        # --- Energetics. du_inherent is the GLOBAL pressure rise (within-parent
        # --- rho +0.9869), so the two are reported together and read as ONE
        # --- variable. Neither is a local energy deposit.
        "u_inherent_before": u_before,
        "u_inherent_after": float(run["u_inherent_after"]),
        "du_inherent": du,
        "pressure_before": float(payload["pressure_before"]),
        "pressure_after": float(run["pressure_after"]),
        "pressure_rise": pressure_rise,
        "basin_changed": bool(abs(du) > BASIN_TOL),
        "minimize_fmax": float(run["minimize_fmax"]),
        "shear_modulus": float(run["shear_modulus"]),
        "peak_stress": float(run["peak_stress"]),
        "gamma_at_max_drop_edited": float(run["gamma_at_max_drop"]),
        "n_unconverged": int(run["n_unconverged"]),
        "worst_fmax": float(run["worst_fmax"]),
        "equilibrated": bool(payload["equilibrated"]),
        "drift_z": float(payload["drift_z"]),
        "tile_width": float(payload["tile_width"]),
        "wall_seconds": float(time.perf_counter() - t0),
    }
    row.update(obs)
    return row


# --------------------------------------------------------------------------- #
# Verification
# --------------------------------------------------------------------------- #


def verify_campaign_magnitude(
    df: pd.DataFrame, *, arms: Sequence[str] = PLANESEL_ARMS, rtol: float = 1e-9
) -> dict:
    """The campaign's magnitude check, ON TOP of the shared verifier.

    :func:`codimension.perturb.placement.verify_magnitude_matched` answers "is the magnitude
    equal ACROSS ARMS within each glass". This adds the second half: is that
    common magnitude the frozen campaign convention,
    :data:`CAMPAIGN_TOTAL_DISP_NORM` = 3.101794..., which every row of the
    existing controllability map carries. A campaign matched to the wrong norm is
    internally consistent and still not comparable to anything.
    """
    out = dict(verify_magnitude_matched(df, arms=arms, rtol=rtol))
    sub = df[df["arm"].isin(list(arms))]
    norms = sub["total_disp_norm"].to_numpy(dtype=float)
    norms = norms[np.isfinite(norms)]
    dev = (
        float(np.max(np.abs(norms - CAMPAIGN_TOTAL_DISP_NORM)))
        if norms.size
        else float("nan")
    )
    out["campaign_target_norm"] = CAMPAIGN_TOTAL_DISP_NORM
    out["campaign_target_norm_declared"] = CAMPAIGN_TOTAL_DISP_NORM_DECLARED
    out["worst_abs_deviation_from_campaign_norm"] = dev
    out["on_campaign_convention"] = bool(
        norms.size and dev <= 1e-9 * CAMPAIGN_TOTAL_DISP_NORM
    )
    out["matches_declared_digits"] = bool(
        abs(CAMPAIGN_TOTAL_DISP_NORM - CAMPAIGN_TOTAL_DISP_NORM_DECLARED) < 5e-7
    )
    out["matched"] = bool(out["matched"] and out["on_campaign_convention"])
    return out


# --------------------------------------------------------------------------- #
# The declared endpoint, and the honesty checks
# --------------------------------------------------------------------------- #


def _paired_wilcoxon(a, b, *, alternative: str = "less") -> dict:
    """Paired Wilcoxon on ``a - b`` over glasses.

    ``alternative="less"`` is the project's convention for "``a`` captured
    better than ``b``" on an absolute placement error (smaller error means the
    band landed closer to the target); ``"two-sided"`` is used for the confound
    checks, where no direction is predicted.
    """
    diff = (pd.Series(a) - pd.Series(b)).dropna()
    base = {
        "n_glasses": int(len(diff)),
        "alternative": str(alternative),
        "median_diff": float(diff.median()) if len(diff) else float("nan"),
        "mean_diff": float(diff.mean()) if len(diff) else float("nan"),
        "mean_a": float(pd.Series(a).dropna().mean()) if len(pd.Series(a).dropna()) else float("nan"),
        "mean_b": float(pd.Series(b).dropna().mean()) if len(pd.Series(b).dropna()) else float("nan"),
        "n_favouring_a": int((diff < 0).sum()),
        "n_favouring_b": int((diff > 0).sum()),
    }
    if len(diff) < 3 or float(np.abs(diff).max()) == 0.0:
        base["p"] = float("nan")
        base["statistic"] = float("nan")
        base["underpowered"] = True
        return base
    stat, p = wilcoxon(diff.to_numpy(dtype=float), alternative=str(alternative))
    base["statistic"] = float(stat)
    base["p"] = float(p)
    base["underpowered"] = bool(len(diff) < MIN_GLASSES)
    return base


def _pivot(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """One row per glass, one column per arm, reindexed so an all-NaN arm is
    still a column rather than a KeyError."""
    v = pd.to_numeric(df[column], errors="coerce")
    return (
        df.assign(_v=v)
        .pivot_table(index="parent_id", columns="arm", values="_v", dropna=False)
        .reindex(columns=list(PLANESEL_ARMS))
    )


def summarize_plane_selector(df: pd.DataFrame) -> dict:
    """Every number this campaign exists to produce, endpoint FIRST.

    The endpoint is reported on ALL pairs and on NON-SWITCHER pairs (both arms'
    bands in the family they were aimed at). ``confounds`` and ``conditioning``
    are not optional extras: if the arms differ in ``dist_to_incumbent_band``
    -- the one variable already known to dominate placement -- then
    ``primary_reading`` switches to the incumbent-distance-matched subset and
    THAT is the result, with the unconditional contrast demoted.
    """
    df = df.copy(deep=False)
    df.attrs = {}

    out: dict[str, Any] = {
        "produced_by": PRODUCED_BY,
        "endpoint": ENDPOINT,
        "endpoint_scored_in": "the target plane's own stripe family",
        "prediction": STATED_PREDICTION,
        "arms": list(PLANESEL_ARMS),
        "softness_field": SOFTNESS_FIELD,
        "softness_higher_is_softer": bool(SOFTNESS_HIGHER_IS_SOFTER),
        "halfwidth": float(DEFAULT_HALFWIDTH),
        "n_offsets": int(N_OFFSETS),
        "families_scanned": list(FAMILIES),
        "selector_variant": (
            str(df["selector_variant"].iloc[0])
            if len(df) and "selector_variant" in df.columns
            else DEFAULT_SELECTOR_VARIANT
        ),
        "is_declared_primary_variant": (
            bool(df["selector_variant"].iloc[0] == DEFAULT_SELECTOR_VARIANT)
            if len(df) and "selector_variant" in df.columns
            else True
        ),
        "min_glasses": int(MIN_GLASSES),
        "n_glasses": int(df["parent_id"].nunique()) if len(df) else 0,
        "n_runs": int(len(df)),
    }
    out["underpowered"] = bool(out["n_glasses"] < MIN_GLASSES)
    if not len(df):
        return out

    err = _pivot(df, ENDPOINT)
    err_own = _pivot(df, "abs_placement_error_own_family")
    err_ref = _pivot(df, "abs_placement_error_ref_family")
    chi = _pivot(df, "chi")
    scorable = _pivot(df, "abs_placement_error_scorable")
    switched = _pivot(
        df.assign(plane_switched=df["plane_switched"].astype(float)), "plane_switched"
    )
    clean = ~(
        switched[TREATMENT_ARM].fillna(1.0).astype(bool)
        | switched[ANTI_ARM].fillna(1.0).astype(bool)
    )

    out["primary"] = {
        "contrast": f"{TREATMENT_ARM} - {ANTI_ARM}",
        "direction_expected": "negative (high-softness plane error SMALLER)",
        "all_pairs": _paired_wilcoxon(err[TREATMENT_ARM], err[ANTI_ARM]),
        "non_switcher_pairs": _paired_wilcoxon(
            err.loc[clean, TREATMENT_ARM], err.loc[clean, ANTI_ARM]
        ),
        "target_scorable_pairs": _paired_wilcoxon(
            scorable[TREATMENT_ARM], scorable[ANTI_ARM]
        ),
        "n_pairs_with_a_switch": int((~clean).sum()),
    }

    # Declared before any run: the two arms can sit on families whose periods
    # differ by 1 / sqrt(1 + gamma^2) (2 % at gamma = 0.20), so the
    # period-normalised chi is reported alongside the raw error, and the
    # own-family and reference-family scorings are reported as declared
    # secondaries. `chi` is LARGER when capture is better, hence "greater".
    out["secondary"] = {
        "chi_family_normalised": _paired_wilcoxon(
            chi[TREATMENT_ARM], chi[ANTI_ARM], alternative="greater"
        ),
        "own_family_scoring": _paired_wilcoxon(
            err_own[TREATMENT_ARM], err_own[ANTI_ARM]
        ),
        "reference_family_scoring": _paired_wilcoxon(
            err_ref[TREATMENT_ARM], err_ref[ANTI_ARM]
        ),
        f"{TREATMENT_ARM}_vs_{CONTROL_ARM}": _paired_wilcoxon(
            err[TREATMENT_ARM], err[CONTROL_ARM]
        ),
        f"{ANTI_ARM}_vs_{CONTROL_ARM}": _paired_wilcoxon(
            err[ANTI_ARM], err[CONTROL_ARM]
        ),
    }

    out["per_arm"] = {}
    for arm, grp in df.groupby("arm"):
        out["per_arm"][str(arm)] = {
            "n_glasses": int(grp["parent_id"].nunique()),
            "median_abs_placement_error": float(grp[ENDPOINT].median()),
            "mean_abs_placement_error": float(grp[ENDPOINT].mean()),
            "chance_abs_placement_error": float(grp["chance_abs"].median()),
            "capture_rate": float(grp["captured"].mean()),
            "capture_chance": float(grp["capture_chance"].mean()),
            "capture_rate_tile_tol": float(grp["captured_tile_tol"].mean()),
            "plane_switch_rate": float(grp["plane_switched"].astype(float).mean()),
            "plane_switch_rate_vs_ref": float(
                grp["plane_switched_vs_ref"].astype(float).mean()
            ),
            "median_measured_snr_target_family": float(
                grp["measured_snr_target_family"].median()
            ),
            "median_measured_snr_ref_family": float(
                grp["measured_snr_ref_family"].median()
            ),
            "median_plane_score": float(grp["plane_score"].median()),
            "median_plane_score_source_plane": float(
                grp["plane_score_source_plane"].median()
            )
            if "plane_score_source_plane" in grp.columns
            else float("nan"),
            "mean_n_affected": float(grp["n_affected"].mean()),
            "median_dist_to_incumbent_band": float(
                grp["dist_to_incumbent_band"].median()
            ),
            "conjugate_family_rate": float(
                1.0 - grp["target_is_reference_family"].astype(float).mean()
            ),
        }

    # ------------------------------------------------------------------ #
    # HONESTY 1: is the result about the edit rather than about the glass?
    # ------------------------------------------------------------------ #
    confounds: dict[str, Any] = {}
    flagged: list[str] = []
    for col in CONFOUND_COLUMNS:
        if col not in df.columns:
            continue
        piv = _pivot(df, col)
        entry = _paired_wilcoxon(
            piv[TREATMENT_ARM], piv[ANTI_ARM], alternative="two-sided"
        )
        entry["mean_high"] = entry.pop("mean_a")
        entry["mean_low"] = entry.pop("mean_b")
        entry["flagged"] = bool(np.isfinite(entry["p"]) and entry["p"] < 0.05)
        confounds[col] = entry
        if entry["flagged"]:
            flagged.append(col)
    piv = _pivot(df, "plane_score")
    confounds["plane_score_separation"] = _paired_wilcoxon(
        piv[TREATMENT_ARM], piv[ANTI_ARM], alternative="greater"
    )
    confounds["flagged_columns"] = flagged
    confounds["note_du_is_global"] = (
        "du_inherent is within-parent rho +0.9869 with the global pressure rise, "
        "so the two are ONE global variable and neither is a local energy "
        "deposit. A difference in them means the arms pressurised the whole cell "
        "differently, not that one deposited more energy locally."
    )
    confounds["verdict"] = (
        "clean"
        if not flagged
        else (
            "CONFOUNDED: the high- and low-softness arms differ systematically in "
            + ", ".join(flagged)
            + ". Report the result as possibly about the edit rather than about "
            "the plane."
        )
    )
    out["confounds"] = confounds

    # ------------------------------------------------------------------ #
    # HONESTY 2: the one predictor that already survived falsification.
    # ------------------------------------------------------------------ #
    cond: dict[str, Any] = {}
    dpiv = _pivot(df, GEOMETRIC_COVARIATE)
    d_delta = (dpiv[TREATMENT_ARM] - dpiv[ANTI_ARM]).rename("dist_delta")
    e_delta = (err[TREATMENT_ARM] - err[ANTI_ARM]).rename("err_delta")
    dist_test = _paired_wilcoxon(
        dpiv[TREATMENT_ARM], dpiv[ANTI_ARM], alternative="two-sided"
    )
    dist_test["mean_high"] = dist_test.pop("mean_a")
    dist_test["mean_low"] = dist_test.pop("mean_b")
    dist_test["arms_differ"] = bool(
        np.isfinite(dist_test["p"]) and dist_test["p"] < 0.05
    )
    cond["paired_dist_to_incumbent"] = dist_test
    both = pd.concat([e_delta, d_delta], axis=1).dropna()
    if len(both) >= 4 and both["err_delta"].nunique() > 1 and both["dist_delta"].nunique() > 1:
        rho, p = spearmanr(both["err_delta"], both["dist_delta"])
        cond["spearman_err_delta_vs_dist_delta"] = {
            "rho": float(rho),
            "p": float(p),
            "n_glasses": int(len(both)),
            "note": (
                "positive rho means the glasses where the high-softness plane "
                "beat the low-softness plane are the glasses where it also "
                "happened to sit closer to the incumbent band, i.e. the "
                "geometric predictor is doing the work"
            ),
        }
    # The declared matched contrast: glasses where the treatment plane is NO
    # CLOSER to the incumbent band than the anti plane, so geometry cannot buy
    # the win. This becomes the PRIMARY reading if the arms differ in incumbent
    # distance.
    not_favoured = (d_delta >= 0.0).fillna(False)
    cond["incumbent_distance_matched"] = _paired_wilcoxon(
        err.loc[not_favoured, TREATMENT_ARM], err.loc[not_favoured, ANTI_ARM]
    )
    cond["incumbent_distance_matched_definition"] = (
        "glasses where dist_to_incumbent_band(high) >= dist_to_incumbent_band(low)"
    )
    out["conditioning"] = cond
    out["primary_reading"] = (
        "incumbent_distance_matched" if dist_test["arms_differ"] else "unconditional"
    )
    out["primary_reading_reason"] = (
        "the two arms differ significantly in distance to the incumbent band "
        f"(p = {dist_test['p']:.3g}), the one variable already known to dominate "
        "placement (rho +0.327), so the unconditional contrast is confounded"
        if dist_test["arms_differ"]
        else "the two arms do not differ significantly in distance to the "
        "incumbent band, so the unconditional contrast is unconfounded by the "
        "one variable already known to dominate placement"
    )

    # ------------------------------------------------------------------ #
    # Protocol receipts.
    # ------------------------------------------------------------------ #
    out["magnitude"] = verify_campaign_magnitude(df)
    out["ref_gamma"] = float(df["ref_gamma"].median())
    out["ref_gamma_equals_flow_window_lo"] = bool(
        np.allclose(
            df["ref_gamma"].to_numpy(dtype=float),
            df["flow_window_lo"].to_numpy(dtype=float),
        )
    )
    out["localisation_finite_fraction"] = (
        float(np.mean(np.isfinite(df["loc_frac"].to_numpy(dtype=float))))
        if "loc_frac" in df.columns
        else float("nan")
    )
    out["plane_switch_rate_overall"] = float(df["plane_switched"].astype(float).mean())
    out["plane_switch_rate_vs_ref_overall"] = float(
        df["plane_switched_vs_ref"].astype(float).mean()
    )
    out["conjugate_family_selected_rate"] = float(
        1.0 - df["target_is_reference_family"].astype(float).mean()
    )
    # ------------------------------------------------------------------ #
    # THE FAMILY-CHOICE AUDIT. Was the family the selector aimed in chosen on
    # signal, or on noise amplitude? A union argmax over two families is a
    # variance competition: the block maximum over the offsets falls in whichever
    # family happens to have the larger within-family spread IN THAT GLASS,
    # whether or not that family carries any signal -- and the non-incumbent
    # family is measured NULL (rho -0.0335, CI [-0.0906, +0.0260]) while the
    # incumbent family is resolved (rho +0.2385, CI [+0.1495, +0.3238]).
    #
    # The diagnostic below is the WITHIN-GLASS one: how big was the decision
    # margin next to the spread it competed against. No population-level claim
    # about which family is noisier is made or needed; see SELECTOR_VARIANTS.
    # ------------------------------------------------------------------ #
    treat = df[df["arm"] == TREATMENT_ARM]
    fam = treat["target_family"].astype(str)
    audit: dict[str, Any] = {
        "n_glasses": int(treat["parent_id"].nunique()),
        "family_counts": {str(k): int(v) for k, v in fam.value_counts().items()},
        "n_in_incumbent_family": int((fam == "reference").sum()),
        "n_in_other_family": int((fam != "reference").sum()),
        "orientation_selectivity": {
            "incumbent_family_rho": 0.2385,
            "incumbent_family_ci": [0.1495, 0.3238],
            "other_family_rho": -0.0335,
            "other_family_ci": [-0.0906, 0.0260],
            "source": (
                "measured on results/controllability_map.parquet, 1080 rows, "
                "bootstrapped over the 30 parents, hw=1.5; the other low-index "
                "family is a clean NULL"
            ),
        },
    }
    if "chosen_family_has_larger_spread" in treat.columns:
        w = treat["chosen_family_has_larger_spread"].astype(bool)
        audit["n_argmax_in_larger_spread_family"] = int(w.sum())
        audit["argmax_in_larger_spread_family_note"] = (
            "WITHIN-GLASS: how often the argmax went to that glass's noisier "
            "family. A population-level claim that one family is systematically "
            "noisier is NOT made: it flips with the sidedness convention at "
            "n = 30 (p = 0.032 one-sided vs 0.064 two-sided here, 0.109 on the "
            "coordinator's recomputation) and the mechanism does not need it."
        )
    for col in ("high_cross_family_margin", "within_family_spread",
                "within_family_sd", "high_margin_over_spread"):
        if col in treat.columns:
            v = pd.to_numeric(treat[col], errors="coerce").dropna()
            audit[col] = {
                "median": float(v.median()) if len(v) else float("nan"),
                "mean": float(v.mean()) if len(v) else float("nan"),
                "min": float(v.min()) if len(v) else float("nan"),
                "max": float(v.max()) if len(v) else float("nan"),
                "q10": float(v.quantile(0.10)) if len(v) else float("nan"),
                "q90": float(v.quantile(0.90)) if len(v) else float("nan"),
            }
    ratio = pd.to_numeric(
        treat.get("high_margin_over_spread", pd.Series(dtype=float)), errors="coerce"
    ).dropna()
    audit["n_margin_below_10pct_of_spread"] = int((ratio < 0.10).sum())
    audit["n_margin_below_25pct_of_spread"] = int((ratio < 0.25).sum())
    audit["verdict"] = (
        "the family choice carries little information: the cross-family margin is "
        "a small fraction of the within-family spread, so the union argmax is "
        "close to a coin flip on noise amplitude, and it lands in the family "
        "measured NULL for most glasses. A cross-family selector is therefore "
        "DILUTED BY CONSTRUCTION; see the incumbent_family_only variant."
        if len(ratio) and float(ratio.median()) < 0.5
        else "the family choice is decided by a margin comparable to the "
        "within-family spread, so it is not merely noise"
    )
    out["family_choice_audit"] = audit

    # The two arms must be two DIFFERENT interventions. OFFSET_GRID_PHASE makes
    # coincident centres impossible by construction; this is the measurement that
    # says so, plus a count of pairs whose edit shells still overlap.
    if "arm_center_separation" in df.columns:
        sep = df.loc[df["arm"] == ANTI_ARM, "arm_center_separation"]
        sep = pd.to_numeric(sep, errors="coerce").dropna()
        r_pert = float(pd.to_numeric(df["r_pert"], errors="coerce").median())
        out["arm_separation"] = {
            "min": float(sep.min()) if len(sep) else float("nan"),
            "median": float(sep.median()) if len(sep) else float("nan"),
            "n_coincident_pairs": int((sep <= 1e-9).sum()),
            "n_overlapping_shell_pairs": int((sep < 2.0 * r_pert).sum()),
            "note": (
                "the two plane arms are distinct interventions; a coincident pair "
                "would be the identical edit twice and contribute a zero paired "
                "difference, which biases the endpoint toward the null"
            ),
        }
    out["arms_on_different_families_rate"] = float(
        _pivot(
            df.assign(
                target_is_reference_family=df["target_is_reference_family"].astype(float)
            ),
            "target_is_reference_family",
        )
        .assign(
            differ=lambda t: (t[TREATMENT_ARM] != t[ANTI_ARM]).astype(float)
        )["differ"]
        .mean()
    )
    return out


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

#: Everything above the FIRST marker in the report is the DESIGN section, written
#: before the campaign ran, and is never rewritten by a result. Each selector
#: variant owns its own marker and its own section, so the labelled secondary
#: cannot overwrite the primary's result and both live in one document.
#:
#: :data:`RESULT_MARKER` is the primary's and is deliberately UNCHANGED from the
#: string the in-flight campaign was launched with, so a file written by that
#: campaign is still parsed correctly by this writer.
RESULT_MARKER = "<!-- PLANESEL RESULT BELOW: everything above was fixed first -->"
SECONDARY_RESULT_MARKER = (
    "<!-- PLANESEL RESULT [incumbent_family_only] BELOW: labelled secondary -->"
)

#: Section order in the document: the declared primary always first.
RESULT_MARKERS = (RESULT_MARKER, SECONDARY_RESULT_MARKER)


def result_marker(variant: str) -> str:
    """The document marker owned by ``variant``."""
    v = str(variant)
    if v not in SELECTOR_VARIANTS:
        raise ValueError(f"unknown selector variant {v!r}")
    return RESULT_MARKER if v == DEFAULT_SELECTOR_VARIANT else SECONDARY_RESULT_MARKER


def _split_report(text: str) -> tuple[str, dict[str, str]]:
    """``(design head, {marker: section body})`` for a report document."""
    head = text
    sections: dict[str, str] = {}
    positions = sorted(
        (text.index(m), m) for m in RESULT_MARKERS if m in text
    )
    if positions:
        head = text[: positions[0][0]]
        for i, (start, marker) in enumerate(positions):
            stop = positions[i + 1][0] if i + 1 < len(positions) else len(text)
            sections[marker] = text[start + len(marker) : stop].strip("\n")
    return head.rstrip() + "\n", sections


def _fmt(v, prec: int = 4) -> str:
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return "nan" if not math.isfinite(f) else f"{f:.{prec}f}"


def write_plane_selector_report(summary: dict, path) -> str:
    """Write this variant's RESULT section into the design document.

    The design section (fixed constants, endpoint and direction) was written
    BEFORE the campaign ran and must survive verbatim, so this never touches a
    byte above the first marker. Each selector variant owns its own marker
    (:func:`result_marker`), so the labelled secondary's result is INSERTED
    alongside the primary's rather than replacing it, and re-running a variant
    overwrites only its own section.
    """
    variant = str(summary.get("selector_variant", DEFAULT_SELECTOR_VARIANT))
    marker = result_marker(variant)
    lines: list[str] = []
    add = lines.append
    add(marker)
    add("")
    add("# RESULT of the prospective plane-selection test")
    add("")
    add(
        f"**Selector variant: `{summary.get('selector_variant')}`** "
        f"(declared primary variant: "
        f"{summary.get('is_declared_primary_variant')})."
    )
    add("")
    add(f"`produced_by = {summary.get('produced_by')}`")
    add("")
    add(
        f"Glasses: {summary.get('n_glasses')} (declared minimum "
        f"{summary.get('min_glasses')}). Runs: {summary.get('n_runs')}. "
        f"Endpoint `{summary.get('endpoint')}` scored in "
        f"{summary.get('endpoint_scored_in')}."
    )
    if summary.get("underpowered"):
        add("")
        add(
            "**UNDERPOWERED.** Fewer than the declared minimum of "
            f"{summary.get('min_glasses')} independent glasses. The original "
            "contrast does not replicate at n = 15 (p = 0.52 against p = 0.029 "
            "at n = 30), so nothing below is a test of the rule."
        )
    add("")
    add("## The declared endpoint")
    add("")
    primary = summary.get("primary", {})
    add(
        f"Contrast `{primary.get('contrast')}`, expected "
        f"{primary.get('direction_expected')}."
    )
    add("")
    add(
        "| pair set | n glasses | mean high | mean low | median diff | "
        "n favouring high | p (one-sided) |"
    )
    add("|---|---|---|---|---|---|---|")
    for key in ("all_pairs", "non_switcher_pairs", "target_scorable_pairs"):
        e = primary.get(key)
        if not e:
            continue
        add(
            f"| {key} | {e['n_glasses']} | {_fmt(e.get('mean_a'))} | "
            f"{_fmt(e.get('mean_b'))} | {_fmt(e['median_diff'])} | "
            f"{e['n_favouring_a']} | {_fmt(e['p'])} |"
        )
    add("")
    add(
        f"`non_switcher_pairs` keeps only glasses where NEITHER arm's band left "
        f"the family it was aimed at ({primary.get('n_pairs_with_a_switch')} "
        "pairs dropped). A switched run's score in that family is MISSING, not a "
        "noisy observation of it: the switchers' signal collapses (median SNR "
        "2.644 against 10.218)."
    )
    add("")
    add(f"**Primary reading: {summary.get('primary_reading')}.** "
        f"{summary.get('primary_reading_reason')}.")
    add("")
    add("## Was the selector even aimed in an informative direction?")
    add("")
    aud = summary.get("family_choice_audit") or {}
    if aud:
        osel = aud.get("orientation_selectivity") or {}
        add(
            "The plane-integrated selector is ORIENTATION-SELECTIVE. Scored in the "
            f"incumbent band family: rho = {_fmt(osel.get('incumbent_family_rho'))} "
            f"CI {osel.get('incumbent_family_ci')} (RESOLVED). Scored in the other "
            f"low-index family: rho = {_fmt(osel.get('other_family_rho'))} CI "
            f"{osel.get('other_family_ci')} (**NULL**)."
        )
        add("")
        add(
            f"This run's selector variant is **`{summary.get('selector_variant')}`**. "
            f"Its treatment plane landed in the incumbent family in "
            f"{aud.get('n_in_incumbent_family')} of {aud.get('n_glasses')} glasses "
            f"and in the other (null) family in {aud.get('n_in_other_family')}."
        )
        add("")
        mo = aud.get("high_margin_over_spread") or {}
        mg = aud.get("high_cross_family_margin") or {}
        sp = aud.get("within_family_spread") or {}
        add("| quantity | median | q10 | q90 | min | max |")
        add("|---|---|---|---|---|---|")
        for label, e in (
            ("cross-family margin of the chosen plane", mg),
            ("within-family spread over offsets", sp),
            ("margin / spread", mo),
        ):
            if e:
                add(
                    f"| {label} | {_fmt(e.get('median'), 6)} | {_fmt(e.get('q10'), 6)} | "
                    f"{_fmt(e.get('q90'), 6)} | {_fmt(e.get('min'), 6)} | "
                    f"{_fmt(e.get('max'), 6)} |"
                )
        add("")
        add(
            f"Glasses whose family choice was decided by less than 10 % of the "
            f"within-family spread: {aud.get('n_margin_below_10pct_of_spread')}; "
            f"less than 25 %: {aud.get('n_margin_below_25pct_of_spread')}."
        )
        add("")
        add(f"**Verdict:** {aud.get('verdict')}")
        add("")
    add("## Declared secondaries")
    add("")
    add("| test | n glasses | median diff | p |")
    add("|---|---|---|---|")
    for key, e in (summary.get("secondary") or {}).items():
        add(f"| {key} | {e['n_glasses']} | {_fmt(e['median_diff'])} | {_fmt(e['p'])} |")
    add("")
    add("## Per arm")
    add("")
    add(
        "| arm | median abs err | chance | capture | capture chance | "
        "switch rate | median plane score | median dist to incumbent |"
    )
    add("|---|---|---|---|---|---|---|---|")
    for arm, e in (summary.get("per_arm") or {}).items():
        add(
            f"| {arm} | {_fmt(e['median_abs_placement_error'])} | "
            f"{_fmt(e['chance_abs_placement_error'])} | "
            f"{_fmt(e['capture_rate'])} | {_fmt(e['capture_chance'])} | "
            f"{_fmt(e['plane_switch_rate'])} | "
            f"{_fmt(e['median_plane_score'], 6)} | "
            f"{_fmt(e['median_dist_to_incumbent_band'])} |"
        )
    add("")
    add("## Honesty 1: is it about the edit rather than the plane?")
    add("")
    conf = summary.get("confounds") or {}
    add("| column | mean high | mean low | p (two-sided) | flagged |")
    add("|---|---|---|---|---|")
    for col in CONFOUND_COLUMNS:
        e = conf.get(col)
        if not e:
            continue
        add(
            f"| {col} | {_fmt(e.get('mean_high'), 6)} | {_fmt(e.get('mean_low'), 6)} | "
            f"{_fmt(e.get('p'))} | {e.get('flagged')} |"
        )
    add("")
    add(f"**Verdict:** {conf.get('verdict')}")
    add("")
    add(f"{conf.get('note_du_is_global')}")
    add("")
    add("## Honesty 2: the one predictor that already survived")
    add("")
    cond = summary.get("conditioning") or {}
    dt = cond.get("paired_dist_to_incumbent") or {}
    if dt:
        add(
            f"Distance to the incumbent band, high vs low: mean "
            f"{_fmt(dt.get('mean_high'))} vs {_fmt(dt.get('mean_low'))}, "
            f"median diff {_fmt(dt.get('median_diff'))}, p = {_fmt(dt.get('p'))}. "
            f"Arms differ: {dt.get('arms_differ')}."
        )
        add("")
    sp = cond.get("spearman_err_delta_vs_dist_delta")
    if sp:
        add(
            f"Spearman(err_delta, dist_delta) = {_fmt(sp['rho'])}, "
            f"p = {_fmt(sp['p'])}, n = {sp['n_glasses']}. {sp['note']}."
        )
        add("")
    m = cond.get("incumbent_distance_matched")
    if m:
        add(
            "Incumbent-distance-matched contrast "
            f"({cond.get('incumbent_distance_matched_definition')}): "
            f"n = {m['n_glasses']}, median diff {_fmt(m['median_diff'])}, "
            f"p = {_fmt(m['p'])}."
        )
        add("")
    add("## Protocol receipts")
    add("")
    mag = summary.get("magnitude") or {}
    add(f"- magnitude matched across arms and on convention: {mag.get('matched')}")
    add(
        "- worst total_disp_norm relative spread: "
        f"{mag.get('worst_total_disp_norm_rel_spread')}"
    )
    add(
        f"- campaign norm {_fmt(mag.get('campaign_target_norm'), 6)} matches the "
        f"declared 3.101794: {mag.get('matches_declared_digits')}"
    )
    add(
        f"- ref_gamma {_fmt(summary.get('ref_gamma'))}, equals flow_window[0]: "
        f"{summary.get('ref_gamma_equals_flow_window_lo')}"
    )
    add(
        "- localisation observables finite fraction: "
        f"{_fmt(summary.get('localisation_finite_fraction'))}"
    )
    add(
        f"- plane-switch rate vs target: "
        f"{_fmt(summary.get('plane_switch_rate_overall'))}; vs reference family: "
        f"{_fmt(summary.get('plane_switch_rate_vs_ref_overall'))} "
        "(existing map: 0.371)"
    )
    sepr = summary.get("arm_separation") or {}
    if sepr:
        add(
            "- distance between the two arms' edit centres: min "
            f"{_fmt(sepr.get('min'))}, median {_fmt(sepr.get('median'))}; "
            f"coincident pairs {sepr.get('n_coincident_pairs')}, pairs whose edit "
            f"shells overlap {sepr.get('n_overlapping_shell_pairs')}"
        )
    add(
        "- non-incumbent low-index family selected: "
        f"{_fmt(summary.get('conjugate_family_selected_rate'))} of arms; the two "
        "arms sat on different families in "
        f"{_fmt(summary.get('arms_on_different_families_rate'))} of glasses"
    )
    add(
        "- map-comparable capture chance is 0.1778 (the MEAN of the per-row "
        "capture_chance, whose values are 0.1667/0.2/0.3); 0.1667 is its median "
        "and is the wrong baseline for a mean capture rate"
    )
    add("")
    text = "\n".join(lines) + "\n"

    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    head, sections = _split_report(p.read_text() if p.exists() else "")
    sections[marker] = "\n".join(lines[1:]).strip("\n")
    out = [head]
    for m in RESULT_MARKERS:
        if m in sections:
            out.append("\n" + m + "\n\n" + sections[m] + "\n")
    p.write_text("".join(out))
    return text


# --------------------------------------------------------------------------- #
# The campaign
# --------------------------------------------------------------------------- #


def run_plane_selector(
    root,
    *,
    n: int = 1024,
    n_parents: int = MIN_GLASSES,
    T_prep: float = 0.07,
    n_sweeps: int = 100_000,
    n_tiles: int = 36,
    dose: float = CAMPAIGN_DOSE,
    halfwidth: float = DEFAULT_HALFWIDTH,
    n_offsets: int = N_OFFSETS,
    halfwidth_grid=HALFWIDTH_GRID,
    selector_variant: str = DEFAULT_SELECTOR_VARIANT,
    workers: int = 8,
    seed0: int = 910_000,
    gamma_max: float = 0.20,
    dgamma: float = 1e-4,
    ftol: float = 1e-10,
    flow_window=FLOW_WINDOW,
    r_pert: float = CAMPAIGN_R_PERT,
    n_score_sites: int = 256,
    stepper: str = "fire",
    write: bool = True,
    out_path=None,
    report_path=None,
) -> pd.DataFrame:
    """Run the prospective plane-selection campaign on ``n_parents`` fresh glasses.

    Per glass: one unedited reference shear, one propensity field, a
    zero-shear scan of ``2 * n_offsets`` candidate planes, then exactly THREE
    shears -- the softest plane, the stiffest plane, and the displaced control.
    Budget is ``n_parents * 4`` shears.

    ``seed0`` defaults to 910_000, distinct from the controllability map's
    800_000 and from the du-selector campaign's 900_000, so the glasses are
    independent of the ones the retrospective correlation was measured on. That
    is the point of a prospective test and it must not be "fixed" to reuse them.

    ``stepper`` chooses the AQS minimizer for all four shears of every glass --
    the unedited reference and the three arms -- and defaults to ``"fire"``, the
    unchanged existing path. ``"newton"`` selects the branch follower of
    :mod:`codimension.engine.newton`, which is protocol-identical and validated
    against FIRE in ``tests/test_newton.py`` and
    ``tests/test_stepper_plumbing.py``. It is validated HERE rather than only
    inside ``aqs_shear`` because the alternative is discovering the typo
    after the swap-MC preparation of a 4096-particle glass.
    """
    root = pathlib.Path(root)
    if str(stepper) not in ("fire", "newton"):
        raise ValueError(f"unknown stepper {stepper!r}; expected 'fire' or 'newton'")
    d = float(dose)
    if not math.isfinite(d) or d <= 0.0:
        raise ValueError("dose must be positive and finite")
    if int(workers) < 1:
        raise ValueError("workers must be >= 1")
    fw = tuple(float(x) for x in flow_window)
    if len(fw) != 2 or not (fw[0] < fw[1]):
        raise ValueError("flow_window must be (lo, hi) with lo < hi")
    if str(selector_variant) not in SELECTOR_VARIANTS:
        raise ValueError(
            f"unknown selector variant {selector_variant!r}; expected one of "
            f"{tuple(SELECTOR_VARIANTS)}"
        )
    target_norm = edit_target_norm(d, float(r_pert))

    n_sweeps_equil = int(n_sweeps)
    n_sweeps_prod = max(int(n_sweeps) // 5, 200)
    ctx = multiprocessing.get_context("spawn")

    stage1 = []
    for i in range(int(n_parents)):
        base_job = (
            i,
            int(n),
            float(T_prep),
            int(seed0 + 1013 * i),
            n_sweeps_equil,
            n_sweeps_prod,
            float(gamma_max),
            float(dgamma),
            float(ftol),
            fw,
            d,
            float(r_pert),
            int(n_tiles),
            int(seed0 + 1013 * i + 500_000),
            SOFTNESS_FIELD,
            int(n_score_sites),
            str(stepper),
        )
        stage1.append(
            (
                base_job,
                float(halfwidth),
                int(n_offsets),
                tuple(halfwidth_grid),
                str(selector_variant),
            )
        )

    if int(workers) <= 1:
        payloads = [_planesel_reference(job) for job in stage1]
    else:
        with ProcessPoolExecutor(max_workers=int(workers), mp_context=ctx) as ex:
            payloads = list(ex.map(_planesel_reference, stage1))

    stage2 = [
        (
            payload,
            arm,
            float(gamma_max),
            float(dgamma),
            float(ftol),
            fw,
            d,
            float(r_pert),
            float(target_norm),
            str(stepper),
        )
        for payload in payloads
        for arm in PLANESEL_ARMS
    ]

    if int(workers) <= 1:
        rows = [_planesel_arm(job) for job in stage2]
    else:
        with ProcessPoolExecutor(max_workers=int(workers), mp_context=ctx) as ex:
            rows = list(ex.map(_planesel_arm, stage2))

    df = (
        pd.DataFrame(rows).sort_values(["parent_index", "arm"]).reset_index(drop=True)
    )
    scores = pd.concat([p["plane_scores"] for p in payloads], ignore_index=True)
    stability = pd.concat([p["plane_stability"] for p in payloads], ignore_index=True)

    mag = verify_campaign_magnitude(df)
    df["magnitude_matched"] = bool(mag["matched"])
    df["magnitude_rel_spread"] = float(mag["worst_total_disp_norm_rel_spread"])
    df["magnitude_target_norm"] = float(target_norm)
    if not mag["matched"]:
        raise RuntimeError(
            "edit magnitude is not on the frozen campaign convention: worst "
            f"relative spread {mag['worst_total_disp_norm_rel_spread']:.3e}, "
            f"worst deviation from {CAMPAIGN_TOTAL_DISP_NORM:.6f} is "
            f"{mag['worst_abs_deviation_from_campaign_norm']:.3e}. The arms are "
            "only comparable at matched magnitude, so this is fatal."
        )

    summary = summarize_plane_selector(df)
    summary["halfwidth_stability"] = {
        "n_rows": int(len(stability)),
        "same_high_plane_fraction": (
            float(stability["same_high_as_frozen"].astype(float).mean())
            if len(stability)
            else float("nan")
        ),
    }

    if write:
        cfg = load_config(SPEC_DIR / "model_2d_poly.yaml")
        out = (
            pathlib.Path(out_path)
            if out_path is not None
            else root / "results" / "plane_selector.parquet"
        )
        write_table(
            df,
            out,
            produced_by=PRODUCED_BY,
            config=cfg,
            extra={
                "n": n,
                "n_parents": n_parents,
                "T_prep": T_prep,
                "dose": d,
                "halfwidth": halfwidth,
                "n_offsets": n_offsets,
                "families": ",".join(FAMILIES),
                "seed0": seed0,
                "ref_gamma": fw[0],
                "gamma_max": gamma_max,
                "endpoint": ENDPOINT,
                "prediction": STATED_PREDICTION,
                "arms": ",".join(PLANESEL_ARMS),
                "magnitude_matched": str(mag["matched"]),
                "campaign_total_disp_norm": f"{CAMPAIGN_TOTAL_DISP_NORM:.6f}",
                "selector": (
                    "mean propensity_trace over particles within halfwidth of the "
                    "candidate plane; HIGHER = SOFTER"
                ),
                "glasses_independent_of": (
                    "results/controllability_map.parquet, results/du_selector.parquet"
                ),
            },
        )
        write_table(
            scores,
            out.with_name(out.stem + "_plane_scores.parquet"),
            produced_by=PRODUCED_BY + "_plane_scores",
            config=cfg,
            extra={
                "n_parents": n_parents,
                "sheared": "False",
                "purpose": "integrated softness of every candidate plane, no shear",
            },
        )
    if report_path is not None:
        write_plane_selector_report(summary, report_path)

    df.attrs["plane_scores"] = scores
    df.attrs["plane_stability"] = stability
    df.attrs["summary"] = summary
    return df
