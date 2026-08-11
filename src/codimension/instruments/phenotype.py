"""Continuous failure phenotype and the frozen composite brittle score.

The composite score is the mean of signed z-scores of seven observables.
Calibration (per-observable mean and sd) is fitted on the Gate 0A feasibility
set ONLY and frozen thereafter; confirmatory samples never re-fit it.
"""

from __future__ import annotations

from math import gcd

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from codimension.engine.shear import net_nonaffine_displacement

OBSERVABLES = (
    "drop_max",
    "overshoot",
    "ppr",
    "band_width",
    "loc_frac",
    "loc_index",
    "flow_inhomog",
)

#: The four observables that read a spatial mobility field. They are reported
#: twice by `failure_observables`: under their bare names, measured on the
#: accumulated post-yield flow field (the endpoint definition), and under a
#: `_event` suffix, measured on the single largest-drop event field (the legacy
#: probe, retained for the supplementary comparison).
LOCALIZATION_OBSERVABLES = ("ppr", "band_width", "loc_frac", "loc_index")

EVENT_SUFFIX = "_event"

# +1 means "larger value is more brittle"
SIGNS = {
    "drop_max": +1,
    "overshoot": +1,
    "ppr": -1,
    "band_width": -1,
    "loc_frac": +1,
    "loc_index": +1,
    "flow_inhomog": +1,
}


def participation_ratio(d) -> float:
    """(sum d^2)^2 / (N sum d^4): 1 for uniform, 1/N for a single participant."""
    d = np.asarray(d, dtype=np.float64)
    d2 = d * d
    s2 = d2.sum()
    s4 = (d2 * d2).sum()
    if s4 <= 0.0:
        return float("nan")
    return float(s2 * s2 / (len(d) * s4))


def localization_index(d) -> float:
    """1 - participation ratio: 0 for uniform, ->1 for a single-particle event.

    A moment ratio, hence an exact function of `participation_ratio`. It is used
    only for `flow_inhomog`, which averages it over the flow-window fields; the
    `loc_index` observable uses `top_decile_share` instead, because a signed
    z-score of 1 - pr is identical to the signed z-score of pr and would make the
    composite double-weight one localization axis.
    """
    pr = participation_ratio(d)
    return float(1.0 - pr) if np.isfinite(pr) else float("nan")


def top_decile_share(d, *, frac: float = 0.1) -> float:
    """Share of the total squared nonaffine displacement carried by the most
    mobile `frac` of the particles: `frac` for a uniform field, ->1 for a
    single-particle event.

    An upper-tail mass rather than a moment ratio, so it is not a function of
    the participation ratio: fields can share a participation ratio and differ
    here, which is what makes it an independent localization observable.
    """
    d = np.asarray(d, dtype=np.float64)
    n = d.size
    if n == 0:
        return float("nan")
    d2 = d * d
    total = float(d2.sum())
    if not np.isfinite(total) or total <= 0.0:
        return float("nan")
    m = min(n, max(1, int(np.ceil(frac * n))))
    return float(np.partition(d2, n - m)[n - m :].sum() / total)


def largest_cluster_fraction(
    d, pos, L, gamma=0.0, *, quantile=0.9, link=1.5
) -> float:
    """Fraction of total squared nonaffine displacement in the largest
    connected cluster of high-mobility particles."""
    d = np.asarray(d, dtype=np.float64)
    pos = np.asarray(pos, dtype=np.float64)
    total = float((d * d).sum())
    if total <= 0.0:
        return float("nan")
    thr = np.quantile(d, quantile)
    idx = np.flatnonzero(d >= thr)
    if idx.size == 0:
        return float("nan")
    p = pos[idx]
    dx = p[:, None, 0] - p[None, :, 0]
    dy = p[:, None, 1] - p[None, :, 1]
    iy = np.round(dy / L)
    dy -= iy * L
    dx -= iy * gamma * L
    dx -= np.round(dx / L) * L
    adj = (dx * dx + dy * dy) < link * link
    np.fill_diagonal(adj, False)
    n_comp, labels = connected_components(sparse.csr_matrix(adj), directed=False)
    weights = d[idx] ** 2
    best = max(weights[labels == c].sum() for c in range(n_comp))
    return float(best / total)


BAND_MAX_ORDER = 3


def _band_families(L: float, gamma: float, max_order: int = BAND_MAX_ORDER):
    """Unit normals and periods of the low-index stripe families of the cell.

    A band in a periodic cell must close on itself, so its normal is a
    reciprocal-lattice direction: with Lees-Edwards cell vectors (L, 0) and
    (gamma L, L) the dual basis gives k = (2 pi / L) (p, q - p gamma) for coprime
    integers (p, q), whose plane wave is cell-periodic. Orders above ~3 describe
    stripes shorter than the box and are not resolvable bands.
    """
    out, seen = [], set()
    for p in range(-max_order, max_order + 1):
        for q in range(-max_order, max_order + 1):
            if (p, q) == (0, 0) or gcd(abs(p), abs(q)) != 1:
                continue
            key = max((p, q), (-p, -q))
            if key in seen:
                continue
            seen.add(key)
            k = (2.0 * np.pi / L) * np.array([p, q - p * gamma], dtype=np.float64)
            kn = float(np.hypot(k[0], k[1]))
            out.append((k / kn, 2.0 * np.pi / kn))
    return out


def band_axis(d, pos, L, gamma=0.0, *, min_snr: float = 3.0):
    """Normal and period of the stripe family that best captures the mobility.

    Returns (unit normal, period, contrast-to-noise). Families are ranked by the
    mobility-weighted first-harmonic amplitude A = |sum w exp(i k.r)| / sum w,
    which is translation invariant on the torus. A weighted covariance of the
    positions is not: a band straddling a periodic boundary, or any tilted band
    whose periodic images split the primary cell, gives a covariance whose
    principal axis is the band NORMAL, which inverts the width. An unstructured
    field of the same participation N_eff has A ~ 1/sqrt(N_eff), so A is reported
    relative to that noise floor and the y axis (the legacy definition) is
    returned when no family clears `min_snr`.
    """
    d = np.asarray(d, dtype=np.float64)
    pos = np.asarray(pos, dtype=np.float64)
    w = d * d
    tot = float(w.sum())
    sq = float((w * w).sum())
    y_axis = (np.array([0.0, 1.0]), float(L))
    if not np.isfinite(tot) or tot <= 0.0 or sq <= 0.0:
        return (*y_axis, float("nan"))

    best_amp, best = -1.0, y_axis
    for nhat, period in _band_families(float(L), float(gamma)):
        phase = (2.0 * np.pi / period) * (pos @ nhat)
        re = float(np.sum(w * np.cos(phase)))
        im = float(np.sum(w * np.sin(phase)))
        amp = np.hypot(re, im) / tot
        if amp > best_amp:
            best_amp, best = amp, (nhat, period)
    snr = float(best_amp * np.sqrt(tot * tot / sq))
    if not np.isfinite(snr) or snr < min_snr:
        return (*y_axis, snr)
    return (*best, snr)


def band_width_from_profile(d, pos, L, gamma=0.0, *, nbins: int = 32) -> float:
    """Participation width of the mobility profile along the band normal.

    Uniform profiles give ~L; a single-bin band gives ~period/nbins. The profile
    direction comes from `band_axis` rather than being fixed to y: binning y only
    reads a 45-degree band as wide as a uniform field, and since
    SIGNS["band_width"] = -1 that scores a maximally localized sample as ductile.
    The participation width is invariant under permutation of the bins, so a band
    split by the periodic boundary is still measured as one band.
    """
    d = np.asarray(d, dtype=np.float64)
    pos = np.asarray(pos, dtype=np.float64)
    nhat, period, _ = band_axis(d, pos, L, gamma)
    v = (pos @ nhat) % period
    prof, _ = np.histogram(v, bins=nbins, range=(0.0, period), weights=d * d)
    s1 = prof.sum()
    s2 = (prof * prof).sum()
    if s2 <= 0.0:
        return float("nan")
    return float((period / nbins) * s1 * s1 / s2)


def flow_window_steps(aqs: dict, flow_window) -> np.ndarray:
    """Indices into `nonaffine_per_step` whose strain lies in the flow window.

    Step k of `nonaffine_per_step` carries the configuration from gamma[k] to
    gamma[k + 1], so it is labelled by its END strain gamma[k + 1] = g[1:][k].
    """
    g = np.asarray(aqs["gamma"], dtype=np.float64)
    step_g = g[1:]
    lo, hi = float(flow_window[0]), float(flow_window[1])
    return np.flatnonzero((step_g >= lo) & (step_g <= hi))


def _box_length(aqs: dict, L=None):
    """The box length the Lees-Edwards unwrap of the net field needs, or None.

    Returns None when neither the caller nor the run supplies one, which makes
    the net field unavailable rather than fatal, the same degradation as a run
    that retained no reference configuration.
    """
    if L is None:
        L = aqs.get("L")
    return None if L is None else float(L)


def _strain_step(g) -> float:
    """The run's strain increment, read off the MEASURED part of `gamma`.

    `shear.aqs_shear(..., resume=...)` NaN-fills `gamma[0:k_start]`, so
    `g[1] - g[0]` is NaN for every restart at `k_start >= 1`. That NaN used to
    reach the window tolerance below, and every `> tol` comparison against NaN is
    False, so the checks accepted any reference strain at all: FAIL-OPEN, on
    exactly the runs the restart plumbing exists for. The step is therefore the
    first FINITE difference, which is the same float as `g[1] - g[0]` on an
    uninterrupted run, and 0.0 -- an exact-match tolerance, fail-closed -- when
    the array holds no two consecutive measured strains.
    """
    a = np.asarray(g, dtype=np.float64)
    if a.size < 2:
        return 0.0
    d = np.diff(a)
    finite = d[np.isfinite(d)]
    return float(finite[0]) if finite.size else 0.0


def flow_window_reference(aqs: dict, flow_window):
    """The configuration and strain at the g_lo end of the flow window, if any.

    Returns `(positions, gamma)` when the run really can be measured over
    `flow_window`, and `(None, nan)` (UNAVAILABLE, never a raise) when it
    cannot. :func:`require_flow_window_reference` is the fail-closed form for
    consumers that pin `ref_gamma` themselves.

    UNAVAILABLE, NOT WRONG. The net accumulated field is defined on
    `[gamma_at_ref, gamma[-1]]`; `gamma_at_ref` is fixed while the run is SHEARED
    (`shear.aqs_shear(..., ref_gamma=...)`) and `flow_window` is chosen while it
    is ANALYSED, so the two can disagree. Three cases, one answer:

    * the run kept NO reference (`positions_at_ref is None`, or `gamma_at_ref`
      NaN): `aqs_shear` records none whenever the run never reaches `ref_gamma`,
      so every run shorter than `shear.REF_GAMMA_DEFAULT` lands here, as does any
      caller that shears without the keyword (`ensemble._one_realization`,
      `anchors._one_anchor`);
    * it kept one at some strain OTHER than `flow_window[0]`, so the field would
      span a different strain interval than the one requested;
    * the window does not end where the run ends, and the far end of the net
      field is `positions_final` with nothing else retained.

    All three DEGRADE, because the alternatives are worse in both directions.
    Raising made a whole class of legitimate pre-existing callers fatal: a run
    that simply was not sheared for this window is not a bug, and killing the
    ensemble over it loses the six observables that ARE measurable. Silently
    measuring `[gamma_at_ref, gamma[-1]]` instead would put a number computed
    over the wrong strain interval in the right column. NaN is the third option
    and the safe one: it enters a Gate 0A comparison as a FAILED comparison
    rather than a passing wrong answer, it leaves the two stress observables, the
    per-step `flow_inhomog` and the four `_event` diagnostics intact, and it is
    visible in the table as a missing measurement.

    The strain tolerance the two comparisons use comes from :func:`_strain_step`,
    which reads the increment off the MEASURED part of `gamma`, so a restarted
    run's NaN pre-history cannot disable either check.
    """
    g = np.asarray(aqs["gamma"], dtype=np.float64)
    lo, hi = float(flow_window[0]), float(flow_window[1])
    tol = max(1.5 * abs(_strain_step(g)), 1e-12)

    pos_ref = aqs.get("positions_at_ref")
    gamma_ref = float(aqs.get("gamma_at_ref", float("nan")))
    if pos_ref is None or not np.isfinite(gamma_ref):
        return None, float("nan")
    if abs(gamma_ref - lo) > tol:
        return None, float("nan")
    if abs(float(g[-1]) - hi) > tol:
        return None, float("nan")
    return np.asarray(pos_ref, dtype=np.float64), gamma_ref


def accumulated_flow_displacement(aqs: dict, *, flow_window=(0.15, 0.20), L=None):
    """THE accumulated post-yield nonaffine displacement field of a run.

    Every consumer that wants "the accumulated field" calls THIS name, and the
    definition behind it is the TRUE NET nonaffine displacement over the window,
    implemented by :func:`net_flow_displacement`:

        d_i = | r_i(g_hi) - A(g_hi - g_lo) r_i(g_lo) |

    the global affine simple-shear map of the WHOLE window removed and the
    existing Lees-Edwards unwrap applied at `g_hi`. It is the finite-window form
    of the per-step field already in use (literally
    `shear.nonaffine_displacement` with `dgamma` equal to the window width) and
    it is what this literature calls *the* nonaffine displacement field. (It is
    NOT Falk-Langer D^2min, which subtracts a best-fit LOCAL deformation gradient
    per neighbourhood; cite that as the local-strain-resolved alternative, do not
    call this by its name.)

    THE DECISION, and the two definitions it retires. Three accumulators over the
    flow window `[g_lo, g_hi]` were in play; all three remain computable, under
    their own names, and none is deleted:

    (i)   PATH LENGTH, `sum_k |d_ik|` (:func:`nonaffine_path_length`), the
          accumulator `placement.accumulated_flow_field` used;
    (ii)  ROOT-SUM-SQUARE, `sqrt(sum_k |d_ik|^2)` (:func:`rss_flow_displacement`),
          the accumulator this module used;
    (iii) TRUE NET displacement (:func:`net_flow_displacement`): PRIMARY, this
          function.

    WHY (iii). (ii) is not a functional of the trajectory at all: its square is
    the QUADRATIC VARIATION of the nonaffine path, so it is a function of the
    trajectory PLUS the integrator's step list, and it is nonzero on an
    event-free elastic branch only because AQS resolves the branch into discrete
    steps. A headline observable whose value is set by the step list is not a
    physical quantity, which is also why it has no name in any literature.
    Measured: on an event-free window at N=64 over a 4x `dgamma` range the net
    field is invariant to 5.7e-9 (mean) and 5.1e-8 (per-particle max, relative to
    the mean field), while (ii) drifts 52.7% and (i) 11.5%
    (`tests/test_phenotype.py::test_net_field_is_independent_of_the_strain_increment`);
    RSS/|net| on an event-free window is 0.479 at `dgamma = 8e-4`, 0.170 at 1e-4,
    0.085 at 2.5e-5, i.e. an elastic pedestal that shrinks only as
    `sqrt(dgamma)`. In the real flow window (ii) is the LEAST `dgamma`-stable of
    the three (worst-case spread over a 4x range: net 0.13%, RSS 1.61%) with a
    monotone drift rather than scatter, i.e. a bias. The protocol-sensitivity
    sweep already reports `dgamma` as the dominant sensitivity axis of exactly the four
    RSS-derived spatial observables and of essentially nothing else; (ii) is the
    mechanism that generated it. (i) IS a legitimate continuum object
    (~ `integral |du/dgamma| dgamma`) but converges to the wrong one: its limit
    carries an additive elastic sweep `|u_i| * Delta_gamma`, O(0.1) diameters over
    `Delta_gamma = 0.05` and comparable to the true net motion of a particle
    OUTSIDE the band. Every observable here is a `d^2`-weighted ratio, so a
    pedestal on a localized field systematically DELOCALIZES the measurement
    (far-field floor of the band profile, 3 glasses: path length
    0.151/0.293/0.278, RSS 0.049/0.166/0.125, net 0.074/0.139/0.032).

    WHAT (iii) GIVES UP, stated rather than hidden. Net displacement measures
    TRANSPORT, not ACTIVITY: it cannot distinguish a particle that moved out and
    came back from one that never moved, and ten hops with the same endpoints as
    one hop are identical to it. Measured, that loss is modest and cuts the right
    way: the reversible-wiggle cancellation is LARGER for quiescent particles
    than for band particles (median net/path 0.70/0.77/0.91 in the mobile decile
    against 0.61/0.62/0.63 in the quiescent half), so discarding it SHARPENS band
    contrast (`band_width` 10.4/12.7/12.4 -> 9.7/7.4/7.9, `loc_frac`
    0.32/0.21/0.24 -> 0.44/0.40/0.44). A shear band is by definition a persistent
    net offset, so the quantity that keeps only the net offset is the correct
    probe. For a target about where plastic events OCCUR rather than where
    material MOVES, :func:`nonaffine_path_length` is the better label; that is the
    one reason it is kept.

    AVAILABILITY, and what happens when the field cannot be measured. (iii) needs
    the CONFIGURATION at `g_lo`, which only a run sheared with
    `aqs_shear(..., ref_gamma=flow_window[0])` retains (16 KB at N=1024, +0.2%
    against the `nonaffine_per_step` array already held, and zero extra
    minimizations); a sum of vectors is not a function of their lengths, so it
    cannot be reconstructed from the stored per-step magnitudes. A run that kept
    no usable reference returns `(None, None, nan)` and the caller reports NaN: a
    missing measurement, which enters any comparison as a FAILURE, never a number
    measured over some other strain interval, which would enter it as a passing
    wrong answer. Consumers that must not tolerate that silently should call
    :func:`require_flow_window_reference`, which raises with the one-line fix
    (`placement._shear_and_phenotype` does, and pins `ref_gamma` to
    `flow_window[0]`). Runs that still shear without `ref_gamma` therefore lose
    the four spatial observables rather than reporting a different definition in
    the same column; the fix is one keyword at the `aqs_shear` call site.

    CALIBRATION. Every `band_width`/`loc_frac`/`loc_index`/`ppr` number moves (the
    three fields correlate only 0.77-0.96 pairwise), so the frozen
    calibration in :func:`fit_calibration` must be RE-FIT on the feasibility set.
    That is a cost of this change and it is why it lands before the Gate 0A
    calibration rather than after: a definition must not change under a
    published calibration, and the calibration has not been fitted yet.

    ONE DEFINITION, BOTH CONSUMERS. Band width (here) and band offset
    (`placement.accumulated_flow_field`, which calls this function) are measured
    on the same array. :func:`compare_flow_field_definitions` puts all three
    definitions in one table from the arrays a run already holds, so "what would
    the headline number be under the other definition" is a call, not a re-run;
    publishing that table is what makes this choice auditable rather than
    outcome-driven.

    Returns `(field, positions, gamma)` paired with the FINAL configuration and
    the FINAL strain, or `(None, None, nan)` when the window holds fewer than two
    steps (not a window) or the run kept no usable reference; the caller reports
    NaN.
    """
    return net_flow_displacement(aqs, flow_window=flow_window, L=L)


def require_flow_window_reference(aqs: dict, flow_window):
    """Fail-closed form of :func:`flow_window_reference`: raises, never degrades.

    Returns `(positions, gamma)` when the run carries a reference configuration
    that really does sit at `flow_window[0]` and ends where the window ends, and
    raises `ValueError` naming the one-line fix otherwise. This is the check for
    consumers that pin `ref_gamma` themselves and for which "the accumulated
    field is unavailable" is a protocol error rather than a missing row: the
    coupling between `aqs_shear(..., ref_gamma=...)` and `flow_window[0]` is then
    asserted rather than assumed, in the repo's fail-closed style
    (task 2). `failure_observables` deliberately does NOT use it (a run sheared
    without `ref_gamma` reports NaN there instead of killing the ensemble), so a
    consumer that wants the strict behaviour must ask for it.
    """
    pos_ref, gamma_ref = flow_window_reference(aqs, flow_window)
    if pos_ref is not None:
        return pos_ref, gamma_ref
    lo, hi = float(flow_window[0]), float(flow_window[1])
    g = np.asarray(aqs["gamma"], dtype=np.float64)
    raise ValueError(
        "the accumulated post-yield field cannot be measured over "
        f"[{lo!r}, {hi!r}]: this run retained gamma_at_ref="
        f"{aqs.get('gamma_at_ref', None)!r} and ends at gamma={float(g[-1])!r}. "
        f"Shear it with aqs_shear(..., ref_gamma={lo!r}) and use a window that "
        "ends with the run, so the net field spans exactly the window requested."
    )


def nonaffine_path_length(aqs: dict, *, flow_window=(0.15, 0.20), L=None):
    """DEFINITION (i), nonaffine PATH LENGTH: `sum_k d_ik` over the window.

    A genuine continuum object (~ `integral |du/dgamma| dgamma`) and the right
    label for ACTIVITY (how much nonaffine motion a particle took part in,
    counting the out-and-back excursions that a net displacement cancels), but
    it carries an additive elastic pedestal that survives `dgamma -> 0` and
    therefore delocalizes every `d^2`-weighted observable, which is why it is
    retired as a definition of the accumulated field (see
    :func:`accumulated_flow_displacement`). It is the accumulator
    `placement.accumulated_flow_field` used before the definition was unified;
    kept computable, under its own name, so the numbers it has already produced
    stay reproducible and comparable, and because it is the honest label for the
    one question net displacement cannot answer: which particles took part in
    plastic activity, including the excursions that cancel. `L` is accepted only for
    signature symmetry with the other two definitions and is unused.

    Same `(field, positions, gamma)` contract as the primary definition.
    """
    steps = flow_window_steps(aqs, flow_window)
    if steps.size < 2:
        return None, None, float("nan")
    na = np.asarray(aqs["nonaffine_per_step"])[steps].astype(np.float64)
    pos = np.asarray(aqs["positions_final"], dtype=np.float64)
    g = np.asarray(aqs["gamma"], dtype=np.float64)
    return na.sum(axis=0), pos, float(g[-1])


def rss_flow_displacement(aqs: dict, *, flow_window=(0.15, 0.20), L=None):
    """DEFINITION (ii), RETIRED as "the accumulated field": `sqrt(sum_k d_ik^2)`.

    The accumulator this module used before the definition was unified. Its
    square is the QUADRATIC VARIATION of the nonaffine trajectory, hence a
    function of the integrator's step list rather than of the trajectory: it has
    no `dgamma -> 0` limit at fixed physics and it is the mechanism behind the
    `dgamma` sensitivity the protocol-sensitivity sweep reports for the four
    spatial observables (see :func:`accumulated_flow_displacement`). Kept
    computable, under its own name, so that the Gate 0A numbers it has already
    produced stay reproducible and can be tabulated against the primary
    definition; it is never a second version of the primary. `L` is accepted for
    signature symmetry and is unused.

    Same `(field, positions, gamma)` contract as the other two definitions:
    paired with `positions_final` and the final strain, `(None, None, nan)` when
    the window holds fewer than two steps.
    """
    steps = flow_window_steps(aqs, flow_window)
    if steps.size < 2:
        return None, None, float("nan")
    # Slice before widening: `nonaffine_per_step` is float32 and ~8 MB per
    # parent, and every worker holds one.
    na = np.asarray(aqs["nonaffine_per_step"])[steps].astype(np.float64)
    pos = np.asarray(aqs["positions_final"], dtype=np.float64)
    g = np.asarray(aqs["gamma"], dtype=np.float64)
    return np.sqrt(np.square(na).sum(axis=0)), pos, float(g[-1])


def net_flow_displacement(aqs: dict, *, flow_window=(0.15, 0.20), L=None):
    """DEFINITION (iii), TRUE NET displacement across the whole window.

        d_i = | r_i(g_hi) - A(g_hi - g_lo) r_i(g_lo) |

    the global affine simple-shear map of the WHOLE window removed and the
    Lees-Edwards unwrap applied in the `g_hi` cell, literally
    `shear.net_nonaffine_displacement` of the retained reference configuration
    against `positions_final`. The only one of the three definitions that is
    `dgamma`-independent by construction, the object this literature recognises,
    and THE PRIMARY definition: :func:`accumulated_flow_displacement` returns
    exactly this and records why, what it costs (transport rather than activity,
    and a re-fit of the frozen calibration) and what to do about the runs that
    kept no reference configuration.

    DEGRADES TO NaN, never raises. Returns `(None, None, nan)` when the window
    holds fewer than two steps, when the run retained no reference configuration
    at `flow_window[0]` (see :func:`flow_window_reference`), or when no box
    length is available; the caller reports NaN for the observables that read
    this field. NaN enters a comparison as a failure, which is the safe
    direction; a number measured over some other strain interval would not.

    Same `(field, positions, gamma)` contract as the other two definitions.
    """
    steps = flow_window_steps(aqs, flow_window)
    if steps.size < 2:
        return None, None, float("nan")
    pos_ref, gamma_ref = flow_window_reference(aqs, flow_window)
    if pos_ref is None:
        return None, None, float("nan")
    box = L if L is not None else aqs.get("L")
    if box is None:
        return None, None, float("nan")
    pos = np.asarray(aqs["positions_final"], dtype=np.float64)
    g = np.asarray(aqs["gamma"], dtype=np.float64)
    g_hi = float(g[-1])
    acc = net_nonaffine_displacement(
        pos_ref, pos, _box_length(aqs, box), g_hi, g_hi - gamma_ref
    )
    return acc, pos, g_hi


#: The three accumulators of the post-yield window, PRIMARY FIRST. `net` is the
#: definition every consumer measures on (see
#: :func:`accumulated_flow_displacement` for why); `rss` and `path_length` are
#: the two retired definitions, kept computable so that the numbers each has
#: already produced remain reproducible and comparable in one table. Nothing here
#: is deleted and nothing here is a second version of the primary.
FLOW_FIELD_DEFINITIONS = {
    "net": net_flow_displacement,
    "rss": rss_flow_displacement,
    "path_length": nonaffine_path_length,
}

PRIMARY_FLOW_FIELD = "net"


def compare_flow_field_definitions(
    aqs: dict, L: float, *, flow_window=(0.15, 0.20)
) -> dict:
    """The four localization observables under all three accumulators.

    One row per definition in :data:`FLOW_FIELD_DEFINITIONS`, primary first, so
    the supplementary table that reports what the choice of definition did to the
    headline numbers is a call rather than a re-run. Publishing it is what
    pre-empts the question of whether the choice was outcome-driven.

    The `rss` and `path_length` rows are computable from the arrays every run
    retains. The `net` row (the PRIMARY definition) is NaN unless the run was
    sheared with `aqs_shear(..., ref_gamma=flow_window[0])`, so a NaN row says
    "this run cannot answer that question", not "the two definitions agree".
    """
    out = {}
    for name, fn in FLOW_FIELD_DEFINITIONS.items():
        d, pos, gamma = fn(aqs, flow_window=flow_window, L=L)
        if d is None:
            out[name] = {k: float("nan") for k in LOCALIZATION_OBSERVABLES}
        else:
            out[name] = localization_observables(d, pos, float(L), gamma)
    return out


def localization_observables(d, pos, L: float, gamma: float = 0.0) -> dict:
    """The four spatial localization observables of ONE mobility field.

    Shared by both probes so that the flow-field and event-field versions differ
    only in their input, never in their definition.
    """
    return {
        "ppr": float(participation_ratio(d)),
        "band_width": float(band_width_from_profile(d, pos, L, gamma)),
        "loc_frac": float(largest_cluster_fraction(d, pos, L, gamma)),
        "loc_index": float(top_decile_share(d)),
    }


def event_localization_observables(aqs: dict, L: float) -> dict:
    """Legacy single-event probe: localization of the largest-drop mobility field.

    Paired with the configuration and strain recorded AT that step, not with the
    end of the run, which has drifted (up to 17% in band_width). Retained under
    the `_event` suffix because the two probes disagree in an interesting way:
    across three annealing depths at N=1024 the event field's `loc_frac` is
    non-monotonic (0.322 / 0.307 / 0.333) where the accumulated flow field's is
    monotone (0.132 / 0.191 / 0.316), and that comparison is a result, not
    scaffolding to be deleted.
    """
    return localization_observables(
        np.asarray(aqs["nonaffine_at_max_drop"], dtype=np.float64),
        np.asarray(aqs["positions_at_max_drop"], dtype=np.float64),
        L,
        float(aqs["gamma_at_max_drop"]),
    )


def failure_observables(
    aqs: dict, pos_ref, L: float, *, flow_window=(0.15, 0.20)
) -> dict:
    """Compute the seven continuous failure observables from an AQS run.

    Returns the seven `OBSERVABLES` plus four extra `*_event` columns holding the
    legacy single-event probe of the same four spatial observables. The scored
    set, and every sign in `SIGNS`, is unchanged: this is a change of INPUT
    FIELD, not of the observable set, and the `_event` columns are diagnostics
    that no composite consumes.

    `drop_max` and `overshoot` are referenced to the stress at zero strain: a
    quenched glass carries a residual sigma_xy(0) of either sign (roughly -0.11
    to +0.18 at N=128), so dividing by the absolute peak mixes the stress drop
    with an arbitrary offset, and a short or low-strain run can even have a
    nonpositive peak. Both are normalized by the stress rise peak - sigma_0,
    which is offset-free; if that rise is not positive the run has no elastic
    branch to reference and the two are NaN rather than fatal to the run. Both
    are stress quantities and are untouched by which mobility field is probed.

    The four spatial observables (`ppr`, `band_width`, `loc_frac`, `loc_index`)
    are measured on the ACCUMULATED post-yield flow field returned by
    `accumulated_flow_displacement` (the TRUE NET nonaffine displacement over
    the window, which is the project's single definition of that field, and the
    decision to make it that rather than either alternative is recorded
    there), not on the mobility field of the single
    largest stress drop. One avalanche in a 1024-particle box is not a shear
    band; a band develops over many post-yield events, and the measurement bears
    this out: across three annealing depths at N=1024 (5 glasses each) the
    single-event `loc_frac` is non-monotonic (ductile 0.322, mid 0.307, deep
    0.333) while the accumulated-flow `loc_frac` orders cleanly and spans 2.4x
    (0.132, 0.191, 0.316). The single-event field carries no annealing signal, so
    it cannot be the probe for a band-like endpoint. The legacy single-event
    values are still returned, under the `_event` suffix, so the two probes can
    be tabulated side by side.

    PAIRING. The accumulated field spans the flow window, so no intermediate
    configuration is its reference; it is paired with `positions_final` and the
    final strain, which for the default window `(0.15, 0.20)` at
    `gamma_max = 0.20` is exactly the end of the window. The event field keeps
    its own pairing: the configuration and strain recorded AT the drop, since the
    end-of-run configuration has drifted (up to 17% in band_width). Both the
    Lees-Edwards unwrap in `largest_cluster_fraction` and the stripe families in
    `band_axis` depend on the strain, so each field must travel with its own.

    ONE FIELD, BOTH CONSUMERS. The band WIDTH here and the band OFFSET recorded
    by `placement.accumulated_flow_field` are measured on the same array:
    `placement.accumulated_flow_field` calls `accumulated_flow_displacement`. The
    two accumulators that preceded it (root-sum-square here, sum of per-step
    magnitudes in the placement pilot) are retired as definitions of this field
    and survive as the named diagnostics `rss_flow_displacement` and
    `nonaffine_path_length`, tabulated against the primary definition by
    `compare_flow_field_definitions`. The fields correlate 0.77-0.96 pairwise, so
    this was never a cosmetic difference.

    `flow_inhomog` is unchanged: it is the mean per-step localization index over
    the same window, i.e. an average over single-event fields rather than a
    measurement on the accumulated one, and remains the phenotype's only
    per-event flow observable.

    A flow window holding fewer than two steps cannot accumulate anything: the
    four flow observables are NaN there (as `flow_inhomog` already was) rather
    than silently falling back to the event field, which would put two different
    physical quantities in one column. A run that kept no reference
    configuration at `flow_window[0]` is the same story: the four flow
    observables are NaN, because the primary definition needs the configuration
    at the g_lo end of the window and neither retired accumulator may be
    substituted into a column that means net displacement. Nothing about the flow
    window is fatal HERE (`ensemble` and `anchors` shear without `ref_gamma` and
    must not die on it), but a consumer for which that is a protocol error rather
    than a missing row should call `require_flow_window_reference`, which raises
    with the one-line fix, as `placement._shear_and_phenotype` does.
    """
    g = np.asarray(aqs["gamma"], dtype=np.float64)
    s = np.asarray(aqs["sigma_xy"], dtype=np.float64)
    if not np.isfinite(s).any():
        raise ValueError("no finite shear stress; check the AQS run")
    sigma_0 = float(s[0])
    peak = float(np.nanmax(s))
    rise = peak - sigma_0

    in_flow = (g >= flow_window[0]) & (g <= flow_window[1])
    flow = float(s[in_flow].mean()) if in_flow.any() else float(s[-1])

    drops = s[:-1] - s[1:]
    if rise > 0.0:
        drop_max = float(drops.max() / rise) if len(drops) else 0.0
        overshoot = float((peak - flow) / rise)
    else:
        drop_max = float("nan")
        overshoot = float("nan")

    event = event_localization_observables(aqs, L)

    d_flow, pos_flow, gamma_flow = accumulated_flow_displacement(
        aqs, flow_window=flow_window, L=L
    )
    if d_flow is None:
        flow_loc = {k: float("nan") for k in LOCALIZATION_OBSERVABLES}
    else:
        flow_loc = localization_observables(d_flow, pos_flow, L, gamma_flow)

    flow_steps = flow_window_steps(aqs, flow_window)
    if flow_steps.size >= 2:
        na = np.asarray(aqs["nonaffine_per_step"], dtype=np.float64)
        locs = np.array([localization_index(na[i]) for i in flow_steps])
        flow_inhomog = float(np.nanmean(locs))
    else:
        flow_inhomog = float("nan")

    out = {
        "drop_max": drop_max,
        "overshoot": overshoot,
        "flow_inhomog": flow_inhomog,
    }
    out.update({k: flow_loc[k] for k in LOCALIZATION_OBSERVABLES})
    out.update({k + EVENT_SUFFIX: event[k] for k in LOCALIZATION_OBSERVABLES})
    return out


def fit_calibration(rows) -> dict:
    """Per-observable mean and sd. Fit ONCE on the feasibility set."""
    out = {}
    for k in OBSERVABLES:
        v = np.array([r[k] for r in rows], dtype=np.float64)
        v = v[np.isfinite(v)]
        sd = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
        out[k] = {
            "mean": float(v.mean()) if len(v) else float("nan"),
            "sd": sd,
        }
    return out


def composite_brittle_score(obs: dict, calib: dict) -> float:
    """Mean of signed z-scores; degenerate observables are skipped."""
    zs = []
    for k in OBSERVABLES:
        sd = calib[k]["sd"]
        if not np.isfinite(sd) or sd <= 0:
            continue
        z = (obs[k] - calib[k]["mean"]) / sd
        if np.isfinite(z):
            zs.append(SIGNS[k] * z)
    if not zs:
        return float("nan")
    return float(np.mean(zs))
