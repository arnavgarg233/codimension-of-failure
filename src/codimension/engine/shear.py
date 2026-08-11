"""Athermal quasistatic (AQS) simple shear under Lees-Edwards boundaries.

Each step applies an affine strain increment then minimizes at fixed strain.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from codimension.engine.kernels import affine_shear, energy_forces_stress
from codimension.engine.minimize import fire_minimize


def nonaffine_displacement_vector(
    pos_before, pos_after, L, gamma_before, dgamma, *, Ly: float | None = None
):
    """Per-particle displacement VECTOR with the affine part removed, shape (N, 2).

    ``d_i = r_i(gamma_before + dgamma) - A(dgamma) r_i(gamma_before)`` where
    ``A`` is the global affine simple-shear map, unwrapped for the Lees-Edwards
    images at the POST-step strain. This is the primitive: both the per-step
    magnitude (:func:`nonaffine_displacement`) and the finite-window net field
    (:func:`net_nonaffine_displacement`) are this vector, so the affine removal
    and the unwrap exist in exactly one place.

    IMAGE CONVENTION, which is not optional. At strain ``gamma`` the periodic
    images of a point are ``r + n_x (L, 0) + n_y (gamma Ly, Ly)``: a shift of one
    box in y carries a shift of ``gamma Ly`` in x. ``Ly=None`` means ``Ly=L``.
    The unwrap below reduces the residual by exactly that lattice, at the
    POST-step strain, which is the same convention as ``kernels.le_fold`` and
    ``kernels.minimum_image`` and therefore the same one the engine's forces and
    stresses use. Positions from ``aqs_shear``/``fire_minimize`` are free
    coordinates, never folded, so callers that fold by hand must use
    ``kernels.le_fold(pos, L, gamma, Ly)`` rather than componentwise modulo.

    The unwrap is valid whenever no particle moves more than half a box in the
    interval, which is why the window form must be applied to a strain interval
    and not to the whole run.
    """
    predicted = affine_shear(
        np.ascontiguousarray(pos_before, dtype=np.float64), float(dgamma)
    )
    d = np.asarray(pos_after, dtype=np.float64) - predicted
    # Lees-Edwards aware unwrapping at the post-step strain
    gamma = gamma_before + dgamma
    if Ly is None:
        iy = np.round(d[:, 1] / L)
        d[:, 1] -= iy * L
        d[:, 0] -= iy * gamma * L
        d[:, 0] -= np.round(d[:, 0] / L) * L
    else:
        Lyy = float(Ly)
        iy = np.round(d[:, 1] / Lyy)
        d[:, 1] -= iy * Lyy
        d[:, 0] -= iy * gamma * Lyy
        d[:, 0] -= np.round(d[:, 0] / L) * L
    return d


def nonaffine_displacement(
    pos_before, pos_after, L, gamma_before, dgamma, *, Ly: float | None = None
):
    """Per-particle displacement magnitude with the affine part removed.

    ``|d_i|`` of :func:`nonaffine_displacement_vector`. Over one AQS step this is
    the per-step mobility field; over a whole window it is the net field, which
    is what :func:`net_nonaffine_displacement` names.
    """
    if Ly is None:
        d = nonaffine_displacement_vector(pos_before, pos_after, L, gamma_before, dgamma)
    else:
        d = nonaffine_displacement_vector(
            pos_before, pos_after, L, gamma_before, dgamma, Ly=Ly
        )
    return np.hypot(d[:, 0], d[:, 1])


def net_nonaffine_displacement(
    pos0, pos1, L, gamma_end, dgamma_total, *, Ly: float | None = None
):
    """TRUE NET nonaffine displacement magnitude over a finite strain window.

    ``d_i = |r_i(g_hi) - A(g_hi - g_lo) r_i(g_lo)|`` with the global affine map
    of the WHOLE window removed and the Lees-Edwards unwrap applied at ``g_hi``.
    ``gamma_end`` is ``g_hi``, ``dgamma_total`` is ``g_hi - g_lo``.

    This is the project's single definition of the accumulated post-yield
    nonaffine displacement field; see
    :func:`codimension.instruments.phenotype.accumulated_flow_displacement` for the rationale and
    for the two retired accumulators kept as named diagnostics. It is literally
    :func:`nonaffine_displacement` evaluated over the window rather than over one
    step: a functional of the trajectory endpoints only, hence independent of the
    strain increment used to integrate between them.

    WHICH STRAIN THE UNWRAP USES, since a window has two. ``g_hi``, not the
    window width: the residual is reduced by the image lattice of the cell the
    two endpoints share, and they share the ``g_hi`` cell.  ``r_i(g_hi)`` lives
    there by construction, and ``A(g_hi - g_lo)`` maps the ``g_lo`` lattice
    ``{(L, 0), (g_lo Ly, Ly)}`` onto ``{(L, 0), (g_hi Ly, Ly)}``, so both terms are
    defined modulo the same lattice and the unwrap is exact for any window width.
    Passing the width instead would leave a residue of ``g_lo Ly`` on every
    particle whose y coordinate wrapped.
    """
    if Ly is None:
        return nonaffine_displacement(
            pos0, pos1, L, float(gamma_end) - float(dgamma_total), float(dgamma_total)
        )
    return nonaffine_displacement(
        pos0,
        pos1,
        L,
        float(gamma_end) - float(dgamma_total),
        float(dgamma_total),
        Ly=Ly,
    )


def shear_modulus(gamma, sigma_xy, *, gamma_fit_max: float = 0.005) -> float:
    """Least-squares slope through the origin over the initial elastic window."""
    g = np.asarray(gamma, dtype=np.float64)
    s = np.asarray(sigma_xy, dtype=np.float64)
    m = g <= gamma_fit_max
    if m.sum() < 3:
        return float("nan")
    gg, ss = g[m], s[m] - s[0]
    denom = float(gg @ gg)
    return float(gg @ ss / denom) if denom > 0 else float("nan")


#: Default strain at which `aqs_shear` retains the reference configuration for
#: the accumulated post-yield field. It MUST equal `flow_window[0]` in the
#: consumers, and it equals the default `flow_window[0]` of every consumer in the
#: repo, which is why the production protocol (`gamma_max = 0.20`, window
#: `(0.15, 0.20)`) needs no keyword at the call site. A run whose window starts
#: anywhere else has to say so: `aqs_shear(..., ref_gamma=flow_window[0])`.
#: Consumers do NOT assume the coupling. `phenotype.flow_window_reference`
#: reports the field as unavailable (NaN observables) when it does not hold, and
#: `placement.accumulated_flow_field` raises through
#: `phenotype.require_flow_window_reference` because a band OFFSET measured on
#: the wrong field is a wrong number rather than a missing one.
REF_GAMMA_DEFAULT = 0.15


@dataclass(frozen=True)
class ResumeState:
    """Everything an EXACT continuation of an AQS run needs, and nothing else.

    A restart that is not bitwise identical to the uninterrupted run is unusable
    for a committor-style measurement: the drift between the continuation and the
    original would be read as a response to the perturbation that was applied at
    the restart. Four fields exist purely to close a silent-corruption route, and
    each is checked by a deliberate red test in
    ``tests/test_shear_resume.py``:

    * ``k_start`` is the GLOBAL step index of the stored configuration, and
      :func:`aqs_shear` keeps ``gamma = k * dgamma`` with that global ``k``.
      Rebuilding the strain locally as ``k_start * dgamma + k_local * dgamma``
      changes the float in the last bits (``1500 * 1e-4`` is
      0.15000000000000002, ``0.15 + 0.0`` is 0.15), which changes the
      Lees-Edwards image, the forces and every subsequent step.
    * ``best_drop``, ``k_drop``, ``pos_drop`` and ``gamma_drop`` carry the
      running maximum stress drop over the WHOLE run. A restart that starts its
      own maximum at ``-inf`` recovers only the tail's maximum and silently
      returns a different event.
    * ``nonaffine_drop`` is the ``(N,)`` float32 mobility field of that inherited
      drop, stored verbatim because it is NOT reconstructible after a restart:
      ``nonaffine_per_step[0:k_start]`` is NaN on a resumed run and the state
      holds the configuration at ``k_drop + 1`` rather than at ``k_drop``. It is
      one of the two band-field sources, so omitting it corrupts exactly the
      readout the restart exists to measure.
    * ``pos_ref``/``gamma_ref`` carry the retained flow-window reference. A
      restart at or past ``ref_gamma`` never captures it again, and
      ``phenotype.flow_window_reference`` DEGRADES to unavailable rather than
      raising, so a missing reference would silently NaN the band field;
      :func:`aqs_shear` raises instead.

    ``sxy_prev`` is ``sigma_xy`` at ``k_start``, which the ``k_start + 1`` drop
    test needs and which no other field determines.
    """

    k_start: int
    pos: np.ndarray
    best_drop: float
    k_drop: int
    pos_drop: np.ndarray | None
    gamma_drop: float
    nonaffine_drop: np.ndarray | None
    pos_ref: np.ndarray | None
    gamma_ref: float
    sxy_prev: float


@dataclass(frozen=True)
class RunningBestDrop:
    """The running maximum stress drop of a finished run up to a given step."""

    best_drop: float
    k_drop: int
    pos_drop: np.ndarray | None
    gamma_drop: float
    nonaffine_drop: np.ndarray | None


def _per_step_snapshots(base: dict) -> np.ndarray:
    """The snapshot series of `base`, checked to be one snapshot per step.

    :func:`aqs_shear` appends at the END of iteration k, so ``snapshots[j]`` is
    the configuration at step ``j + 1``: the off-by-one is the difference between
    a state that continues the run and a state a whole strain increment ahead of
    its own ``sxy_prev``. The correspondence is asserted here rather than assumed,
    because a reference run sheared with any other ``snapshot_every`` cannot
    supply a restart state at an arbitrary step at all.
    """
    snaps = np.asarray(base["snapshots"], dtype=np.float64)
    gamma = np.asarray(base["gamma"], dtype=np.float64)
    snap_gamma = np.asarray(base["snapshot_gamma"], dtype=np.float64)
    if snaps.shape[0] != gamma.size - 1 or not np.array_equal(snap_gamma, gamma[1:]):
        raise ValueError(
            "a resume state needs one snapshot per step: shear the reference run "
            "with aqs_shear(..., snapshot_every=1)"
        )
    return snaps


def running_best_drop_at(base: dict, k: int) -> RunningBestDrop:
    """The max-drop bookkeeping of `base` as it stood at the END of step `k`.

    Reproduces the running maximum of :func:`aqs_shear` exactly, including its
    strict comparison (the FIRST of two equal drops wins) and its ``-inf``
    starting value. For the drop whose step is ``l <= k``: ``best_drop`` is
    ``sxy[l-1] - sxy[l]``, ``k_drop`` is ``l-1`` (the index into
    ``nonaffine_per_step``), ``pos_drop`` is ``snapshots[l-1]`` (the
    configuration AT step ``l``), ``gamma_drop`` is ``gamma[l]`` and
    ``nonaffine_drop`` is ``nonaffine_per_step[l-1]``.

    ``k = 0`` has no step to drop over and returns the engine's own initial
    state: ``-inf``, ``k_drop = 0``, and no arrays.
    """
    sxy = np.asarray(base["sigma_xy"], dtype=np.float64)
    kk = int(k)
    if not 0 <= kk <= sxy.size - 1:
        raise ValueError(f"k must lie in [0, {sxy.size - 1}], got {kk}")
    if kk == 0:
        return RunningBestDrop(-np.inf, 0, None, 0.0, None)
    drops = sxy[:kk] - sxy[1 : kk + 1]
    ell = int(np.argmax(drops)) + 1
    return RunningBestDrop(
        best_drop=float(drops[ell - 1]),
        k_drop=ell - 1,
        pos_drop=np.ascontiguousarray(_per_step_snapshots(base)[ell - 1]),
        gamma_drop=float(np.asarray(base["gamma"], dtype=np.float64)[ell]),
        nonaffine_drop=np.array(
            np.asarray(base["nonaffine_per_step"])[ell - 1], dtype=np.float32
        ),
    )


def resume_state_at(
    base: dict,
    k: int,
    pos,
    diam,
    L,
    *,
    dgamma: float = 1e-4,
    ftol: float = 1e-10,
    ref_gamma: float | None = REF_GAMMA_DEFAULT,
    Ly: float | None = None,
) -> ResumeState:
    """The :class:`ResumeState` of a finished run `base` at global step `k`.

    `pos`, `diam`, `L`, `ftol` and `Ly` are the arguments `base` itself was
    sheared with, and are used only for ``k == 0``: the snapshot series covers
    steps 1..n_steps, so step 0 has no snapshot and ``snapshots[-1]`` is the
    gamma_max configuration, i.e. a state built from it would "restart" from the
    END of the trajectory. ``k == 0`` therefore re-derives the state with
    ``fire_minimize(pos, diam, L, 0.0, ftol=ftol)``, which is the call `aqs_shear`
    makes itself and is bitwise identical to the run's own step-0 state.

    ``dgamma`` and ``ref_gamma`` must be the ones `base` was sheared with: the
    reference configuration is carried whenever `k` is at or past the step that
    captured it, and a `base` that retained none cannot supply such a state.
    """
    kk = int(k)
    gamma = np.asarray(base["gamma"], dtype=np.float64)
    sxy = np.asarray(base["sigma_xy"], dtype=np.float64)
    if not 0 <= kk <= gamma.size - 1:
        raise ValueError(f"k must lie in [0, {gamma.size - 1}], got {kk}")
    if kk == 0:
        pos0 = np.ascontiguousarray(pos, dtype=np.float64)
        diam0 = np.ascontiguousarray(diam, dtype=np.float64)
        if Ly is None:
            pos_k = fire_minimize(pos0, diam0, L, 0.0, ftol=ftol)[0]
        else:
            pos_k = fire_minimize(pos0, diam0, L, 0.0, ftol=ftol, Ly=float(Ly))[0]
    else:
        pos_k = np.ascontiguousarray(_per_step_snapshots(base)[kk - 1])
    bd = running_best_drop_at(base, kk)
    want_ref = None if ref_gamma is None else float(ref_gamma)
    pos_ref, gamma_ref = None, float("nan")
    if want_ref is not None and kk * dgamma >= want_ref - 0.5 * dgamma:
        if base["positions_at_ref"] is None:
            raise ValueError(
                f"a resume state at gamma={kk * dgamma!r} is at or past "
                f"ref_gamma={want_ref!r}, but this run retained no "
                "positions_at_ref: shear it with aqs_shear(..., "
                f"ref_gamma={want_ref!r})"
            )
        pos_ref = np.ascontiguousarray(base["positions_at_ref"], dtype=np.float64)
        gamma_ref = float(base["gamma_at_ref"])
    return ResumeState(
        k_start=kk,
        pos=pos_k,
        best_drop=bd.best_drop,
        k_drop=bd.k_drop,
        pos_drop=bd.pos_drop,
        gamma_drop=bd.gamma_drop,
        nonaffine_drop=bd.nonaffine_drop,
        pos_ref=pos_ref,
        gamma_ref=gamma_ref,
        sxy_prev=float(sxy[kk]),
    )


def aqs_shear(
    pos,
    diam,
    L,
    *,
    dgamma: float = 1e-4,
    gamma_max: float = 0.20,
    ftol: float = 1e-10,
    snapshot_every: int = 0,
    ref_gamma: float | None = REF_GAMMA_DEFAULT,
    Ly: float | None = None,
    stepper: str = "fire",
    resume: ResumeState | None = None,
) -> dict:
    """Shear a configuration quasistatically and record the mechanical response.

    Returns strain, shear stress, energy, pressure, the per-step nonaffine
    displacement field, and the field, configuration and strain at the largest
    stress drop. The mobility field of the drop is only interpretable against
    the configuration it was measured in, so that configuration is tracked as a
    running best (one copy, not one per step: a full snapshot series is ~8 MB
    per parent). `positions_final` is retained for compatibility.

    `ref_gamma` is the strain at which ONE extra configuration is retained,
    `positions_at_ref`, together with the strain it was actually recorded at,
    `gamma_at_ref`. It is the g_lo end of the accumulated post-yield window: the
    net nonaffine displacement over the flow window is
    `net_nonaffine_displacement(positions_at_ref, positions_final, L, gamma[-1],
    gamma[-1] - gamma_at_ref)`, and the field cannot be reconstructed from the
    stored per-step MAGNITUDES, so the configuration has to be kept. One (N, 2)
    float64 array is 16 KB at N = 1024, i.e. +0.2% against the 8.19 MB
    `nonaffine_per_step` already retained, and costs no extra minimization.

    `ref_gamma` must equal the `flow_window[0]` the consumers will use, and it
    defaults to that value for the production protocol (`gamma_max = 0.20`,
    window `(0.15, 0.20)`), so only a run analysed over some OTHER window has to
    pass it. `ref_gamma=None`, or a `ref_gamma` the run never reaches (any run
    shorter than 0.15 strain), records `positions_at_ref=None` and
    `gamma_at_ref=nan`. The accumulated field is then UNAVAILABLE rather than
    silently measured over the wrong interval: `failure_observables` reports NaN
    for the four spatial observables and keeps the other three, and the placement
    pilot raises. Neither consumer assumes the coupling; see
    `phenotype.flow_window_reference`.

    ``L`` is the x length. ``Ly=None`` preserves the scalar square path; pass a
    positive finite ``Ly`` to use the rectangular lower engine.

    ``stepper`` selects the minimizer used at each strain step and DEFAULTS TO
    THE EXISTING ONE. ``"fire"`` is this function, unchanged, byte for byte;
    ``"newton"`` delegates to :func:`codimension.engine.newton.newton_aqs_shear`, which follows
    the elastic branch with Newton corrections and falls back to this same FIRE
    minimizer, unchanged, whenever the branch is destroyed by a plastic event.
    The protocol -- affine kick, strain increment, ``ftol``, convergence
    criterion -- is identical either way. The head-to-head equivalence and
    fallback behavior are regression-tested in ``tests/test_newton.py`` and
    ``tests/test_stepper_plumbing.py``. A campaign already in flight must not
    switch steppers mid-run.

    ``resume`` is ADDITIVE AND DEFAULT-OFF: ``resume=None`` is this function
    unchanged, byte for byte. A :class:`ResumeState` continues a finished run
    from its global step ``k_start`` instead of minimizing at zero strain and
    stepping from there, and the continuation is BITWISE identical to the
    uninterrupted run -- ``sigma_xy[k_start+1:]``, ``energy[k_start+1:]``,
    ``pressure[k_start+1:]``, ``positions_final``, the three max-drop entries,
    ``nonaffine_at_max_drop`` and the reference configuration all agree bit for
    bit (``tests/test_shear_resume.py``). That is what makes a restarted replica a
    measurement of the perturbation rather than of the restart.

    THE PRE-RESTART HISTORY IS NOT MEASURED, AND SAYS SO. On a resumed run
    indices ``[0:k_start]`` of ``gamma``, ``sigma_xy``, ``energy`` and
    ``pressure``, and rows ``[0:k_start]`` of ``nonaffine_per_step``, are filled
    with NaN, and the returned ``k_start`` says where the measured segment
    begins; ``energy`` and ``pressure`` AT ``k_start`` are NaN as well, because
    the state carries only ``sxy_prev`` there. Consumers must never treat a
    resumed run's pre-``k_start`` history as measured. ``n_unconverged`` and
    ``worst_fmax`` likewise cover the resumed segment only, so a receipt that
    needs the whole trajectory has to accumulate them per segment.

    The state must be built by :func:`resume_state_at`, and the configuration it
    carries must be the ``pos`` argument (the driver perturbs and re-minimizes
    both, or neither); a restart at or past ``ref_gamma`` that carries no
    ``pos_ref`` raises rather than returning a run whose band field is silently
    unavailable. ``stepper="newton"`` has no restart path and refuses a state.
    """
    if resume is not None and stepper != "fire":
        raise ValueError(f"stepper={stepper!r} has no resume path; use 'fire'")
    if stepper == "newton":
        from codimension.engine.newton import newton_aqs_shear      # deferred: newton imports us

        return newton_aqs_shear(
            pos, diam, L, dgamma=dgamma, gamma_max=gamma_max, ftol=ftol,
            snapshot_every=snapshot_every, ref_gamma=ref_gamma, Ly=Ly,
        )
    if stepper != "fire":
        raise ValueError(f"unknown stepper {stepper!r}; expected 'fire' or 'newton'")
    if Ly is not None and (not np.isfinite(float(Ly)) or float(Ly) <= 0.0):
        raise ValueError(f"Ly must be positive and finite, got {Ly}")
    pos = np.ascontiguousarray(pos, dtype=np.float64)
    diam = np.ascontiguousarray(diam, dtype=np.float64)
    rectangular = Ly is not None
    Lyy = float(L) if Ly is None else float(Ly)
    n_steps = int(round(gamma_max / dgamma))
    k_start = 0 if resume is None else int(resume.k_start)
    if not 0 <= k_start <= n_steps:
        raise ValueError(f"resume.k_start must lie in [0, {n_steps}], got {k_start}")
    want_ref = None if ref_gamma is None else float(ref_gamma)

    gammas = np.empty(n_steps + 1)
    sxy = np.empty(n_steps + 1)
    ener = np.empty(n_steps + 1)
    press = np.empty(n_steps + 1)
    nonaffine_per_step = np.empty((n_steps, len(diam)), dtype=np.float32)
    snapshots, snap_gamma = [], []
    # The field of the inherited maximum drop, kept verbatim while that drop
    # stands and dropped as soon as a larger one is found after the restart.
    nonaffine_drop = None

    if resume is None:
        if rectangular:
            cur, info0 = fire_minimize(pos, diam, L, 0.0, ftol=ftol, Ly=Lyy)
        else:
            cur, info0 = fire_minimize(pos, diam, L, 0.0, ftol=ftol)
        n_unconverged = 0 if info0["converged"] else 1
        worst_fmax = info0["fmax"]
        if rectangular:
            U, _, s, P = energy_forces_stress(cur, diam, L, 0.0, Lyy)
        else:
            U, _, s, P = energy_forces_stress(cur, diam, L, 0.0)
        gammas[0], sxy[0], ener[0], press[0] = 0.0, s, U, P
        k_drop, best_drop = 0, -np.inf
        pos_drop, gamma_drop = cur, 0.0
        # One retained configuration at the g_lo end of the accumulated flow window.
        pos_ref, gamma_ref = None, float("nan")
    else:
        cur = np.ascontiguousarray(resume.pos, dtype=np.float64)
        if cur.shape != pos.shape or not np.array_equal(cur, pos):
            raise ValueError(
                "resume.pos must be the configuration passed as pos; a driver that "
                "perturbs one and not the other measures the restart, not the "
                "perturbation"
            )
        n_unconverged, worst_fmax = 0, -np.inf
        for hist in (gammas, sxy, ener, press):
            hist[:k_start] = np.nan
        nonaffine_per_step[:k_start] = np.nan
        gammas[k_start] = k_start * dgamma
        sxy[k_start] = float(resume.sxy_prev)
        ener[k_start], press[k_start] = np.nan, np.nan
        k_drop, best_drop = int(resume.k_drop), float(resume.best_drop)
        pos_drop = (
            cur
            if resume.pos_drop is None
            else np.ascontiguousarray(resume.pos_drop, dtype=np.float64)
        )
        gamma_drop = float(resume.gamma_drop)
        if resume.nonaffine_drop is not None:
            nonaffine_drop = np.asarray(resume.nonaffine_drop, dtype=np.float32)
        pos_ref = (
            None
            if resume.pos_ref is None
            else np.ascontiguousarray(resume.pos_ref, dtype=np.float64)
        )
        gamma_ref = float(resume.gamma_ref)
        if (
            want_ref is not None
            and pos_ref is None
            and k_start * dgamma >= want_ref - 0.5 * dgamma
        ):
            raise ValueError(
                f"a restart at gamma={k_start * dgamma!r} is at or past "
                f"ref_gamma={want_ref!r} and will never capture the reference "
                "configuration again, so resume.pos_ref must carry it: the "
                "accumulated flow field would otherwise be silently unavailable"
            )

    prev_pos, prev_gamma = cur, k_start * dgamma

    for k in range(k_start + 1, n_steps + 1):
        gamma = k * dgamma
        trial = affine_shear(prev_pos, dgamma)
        if rectangular:
            cur, info = fire_minimize(trial, diam, L, gamma, ftol=ftol, Ly=Lyy)
        else:
            cur, info = fire_minimize(trial, diam, L, gamma, ftol=ftol)
        if not info["converged"]:
            n_unconverged += 1
        worst_fmax = max(worst_fmax, info["fmax"])
        if rectangular:
            U, _, s, P = energy_forces_stress(cur, diam, L, gamma, Lyy)
        else:
            U, _, s, P = energy_forces_stress(cur, diam, L, gamma)
        gammas[k], sxy[k], ener[k], press[k] = gamma, s, U, P
        if rectangular:
            nonaffine_per_step[k - 1] = nonaffine_displacement(
                prev_pos, cur, L, prev_gamma, dgamma, Ly=Lyy
            )
        else:
            nonaffine_per_step[k - 1] = nonaffine_displacement(
                prev_pos, cur, L, prev_gamma, dgamma
            )
        if sxy[k - 1] - sxy[k] > best_drop:
            best_drop = sxy[k - 1] - sxy[k]
            k_drop, pos_drop, gamma_drop = k - 1, cur.copy(), gamma
            nonaffine_drop = None
        if (
            want_ref is not None
            and pos_ref is None
            and gamma >= want_ref - 0.5 * dgamma
        ):
            pos_ref, gamma_ref = cur.copy(), float(gamma)
        if snapshot_every > 0 and k % snapshot_every == 0:
            snapshots.append(cur.copy())
            snap_gamma.append(gamma)
        prev_pos, prev_gamma = cur, gamma

    return {
        "L": float(L),
        "Ly": Lyy,
        "gamma": gammas,
        "sigma_xy": sxy,
        "energy": ener,
        "pressure": press,
        "positions_final": prev_pos,
        "positions_at_ref": pos_ref,
        "gamma_at_ref": gamma_ref,
        "ref_gamma_requested": float("nan") if want_ref is None else want_ref,
        "positions_at_max_drop": pos_drop,
        "gamma_at_max_drop": float(gamma_drop),
        "snapshots": (
            np.array(snapshots) if snapshots else np.empty((0, len(diam), 2))
        ),
        "snapshot_gamma": np.array(snap_gamma),
        "nonaffine_at_max_drop": (
            nonaffine_per_step[k_drop].astype(np.float64)
            if nonaffine_drop is None
            else nonaffine_drop.astype(np.float64)
        ),
        "nonaffine_per_step": nonaffine_per_step,
        "k_max_drop": k_drop,
        "k_start": k_start,
        "n_unconverged": n_unconverged,
        "worst_fmax": worst_fmax,
    }
