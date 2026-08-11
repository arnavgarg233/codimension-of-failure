"""Newton branch-following stepper for athermal quasistatic simple shear.

WHAT THIS REPLACES AND WHAT IT DOES NOT. The AQS protocol is unchanged: same
affine kick, same strain increment, same force tolerance, same convergence
CRITERION (``max|F| < ftol``, componentwise, exactly as
:func:`codimension.engine.minimize.fire_minimize` uses). Only the ROUTE to the minimum
changes, and only while the minimum survives.

WHY. Along an elastic branch the affine kick displaces the configuration
O(dgamma) from a minimum that still exists, so the residual is small and the
map is smooth: Newton converges quadratically and needs 2-3 corrections.
FIRE, being a first-order method, converges linearly at a rate set by
1 - O(1/sqrt(kappa)), so driving the residual the same ten decades costs
several hundred iterations independent of how close the start was. Measured on
this engine at N=1024: 684 FIRE iterations per step against 3 force traversals
plus 3 back-substitutions.

WHEN IT MUST NOT BE USED. A plastic event is the destruction of the minimum
being followed (a saddle-node bifurcation): there is no nearby root for Newton
to find, the Hessian loses positive definiteness, and the iteration does not
contract. That is exactly the signature this module monitors, and when it fires
the step is handed to :func:`codimension.engine.minimize.fire_minimize`, UNCHANGED, starting
from the same affinely-kicked configuration the existing code starts from. The
post-event basin is therefore selected by the same damped dynamics as before,
not by Newton.

FACTORISATION REUSE, AND WHY IT IS BOUNDED. The Hessian is NOT constant along
an elastic branch: the stiffness block carries a prestress term v'(r)/r, which
is finite in a jammed solid, and the contact normals rotate under shear. Reuse
is therefore a chord iteration whose contraction rate degrades with strain, and
it is capped two ways -- a hard age cap (:data:`MAX_AGE`) and an explicit
contraction monitor that refactorises the moment a correction fails to reduce
``max|F|`` by :data:`THETA_MAX`.

GUARDS, all cheap, all O(N):
  * ``dx . F > 0`` on every correction. With H positive definite and dx solving
    ``H dx = F`` this holds identically, so a failure is a definiteness failure
    and means the point is not a minimum. This is what stops Newton walking
    onto a saddle.
  * ``max|dx| < dx_cap``: a diverging or basin-hopping correction is rejected
    before it is applied.
  * contraction: ``max|F|`` must fall by ``THETA_MAX`` per correction.
  * a hard iteration budget.
Any of them failing routes the step to FIRE. The stepper is fail-safe by
construction: the worst case is that it does FIRE's work plus a few wasted
traversals.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import splu

from codimension.engine.hessian import HessianWorkspace, hessian_csc
from codimension.engine.kernels import _pair_loop, affine_shear
from codimension.engine.minimize import fire_minimize
from codimension.engine.shear import REF_GAMMA_DEFAULT, nonaffine_displacement

#: Hard cap on how many strain steps one factorisation may be reused for. The
#: Hessian moves along the branch (prestress + rotating normals), so this is a
#: ceiling on extrapolation, not a target; the contraction monitor and
#: :data:`REFRESH_ITERS` usually refactorise sooner.
#:
#: MEASURED, at N=1024, dgamma=1e-4, on a real parent: the contraction ratio of
#: the frozen-Hessian (chord) iteration is 0.046 with a Hessian from this step,
#: 0.051 one step back, 0.20 five steps back, 0.375 ten steps back and 0.91
#: twenty steps back -- at twenty steps it has effectively stopped converging.
#: That is the caveat made quantitative, and it is why the cap is 6 and not
#: "reuse it forever".
#:
#: TUNED, not guessed: on a full 2000-step production run at N=1024 the total
#: wall time is flat at 14.0-14.6 s over max_age 3 to 8 (22.1x to 22.7x) and
#: degrades outside it -- 16.3 s at max_age=10/refresh=10 and 16.9 s at 15/13,
#: because the extra chord corrections cost more than the factorisations they
#: save. 6 sits in the middle of the plateau.
MAX_AGE = 6

#: Required contraction of ``max|F|`` per Newton correction. Above this the
#: factorisation is refreshed once; if it still fails, the step is a plastic
#: event and goes to FIRE. Chosen above the measured age-10 chord ratio (0.375)
#: so that an aged-but-usable factorisation is not mistaken for an event, and
#: well below 1 so that a real loss of contraction is caught in one correction.
THETA_MAX = 0.5

#: Iteration budget per strain step before declaring the step non-elastic. One
#: chord correction is one force traversal plus one back-substitution, 0.34 ms
#: at N=1024 against 125 ms for a FIRE step, so a generous budget is cheap: the
#: worst case (a genuine event that burns the whole budget before falling back)
#: adds 4% to that step. Crossing the ~8 decades from the affine kick to
#: ftol=1e-10 needs 6 corrections at a fresh Hessian and 14 at age 10.
MAX_NEWTON = 16

#: If a step needed more than this many corrections, the factorisation has aged
#: out in practice whatever its nominal age; refresh it for the next step. This
#: is what makes the reuse length adaptive rather than a guess, and it is why
#: the MEASURED mean reuse age (3.8 steps at N=1024) is well below `MAX_AGE`.
REFRESH_ITERS = 8

#: Largest correction, in length units, that is treated as elastic. One affine
#: kick at dgamma = 1e-4 in a box of side 32 moves a particle at most 3.2e-3,
#: so this is ~30x the physical scale of an elastic correction and only trips
#: on a genuine divergence.
DX_CAP = 0.1


#: ``_pair_loop``'s pair-output buffer, never written when ``want_pairs`` is
#: False; this is the same placeholder ``codimension.engine.kernels.energy_forces_stress``
#: allocates per call, hoisted so a Newton sweep does not reallocate it.
_NO_PAIRS = np.empty((1, 2), dtype=np.int64)


def _pair(pos, diam, L, gamma, Ly_arg):
    """U, F, sigma_xy, pressure from ONE traversal.

    Identical arithmetic to :func:`codimension.engine.kernels.energy_forces_stress` -- it is
    the same ``_pair_loop`` call with the same arguments -- so the recorded
    stress/energy/pressure of a Newton step are bitwise what the existing
    stepper would record for the same configuration.
    """
    U, F, sxy, vir, _ = _pair_loop(pos, diam, L, gamma, False, _NO_PAIRS, Ly_arg)
    V = L * (L if Ly_arg <= 0.0 else Ly_arg)
    return U, F, sxy / V, -vir / (2.0 * V)


class BranchFollower:
    """One LU factorisation of the pinned Hessian, plus its age and monitor."""

    __slots__ = ("lu", "age", "n", "ws", "max_age", "n_fact", "n_solve", "ages",
                 "forced", "n_singular", "free", "gauge", "n_rattler_steps")

    def __init__(self, n: int, max_age: int = MAX_AGE):
        self.lu = None
        self.age = 0
        self.n = int(n)
        self.ws = HessianWorkspace(int(n))
        self.max_age = int(max_age)
        self.n_fact = 0
        self.n_solve = 0
        self.ages = []
        self.forced = False
        self.n_singular = 0
        self.free = None
        self.gauge = 0
        self.n_rattler_steps = 0

    @property
    def stale(self) -> bool:
        return self.lu is None or self.forced or self.age >= self.max_age

    def invalidate(self):
        """Drop the factorisation (called after every plastic event)."""
        if self.lu is not None:
            self.ages.append(self.age)
        self.lu = None
        self.forced = False

    def refactor(self, pos, diam, L, gamma, Ly_arg):
        """Assemble H at ``pos`` and factorise. Returns ``(F, U, sxy, P, ok)``.

        ``ok=False`` means the factorisation failed because the Hessian is
        SINGULAR. That is not an error to be recovered from -- it is the
        sharpest possible statement of the event signature. An AQS plastic
        event is a saddle-node bifurcation, at which an eigenvalue of the
        Hessian passes through zero, and a configuration kicked past that point
        can present SuperLU with an exact zero pivot. MEASURED: none of the 30
        production parents has a rattler (a particle with no neighbour inside
        the cutoff, which would make the Hessian structurally singular at every
        strain), so every singular factorisation seen in a production run is a
        bifurcation. The caller routes the step to FIRE, which is the right
        answer either way -- with a rattler the run stays CORRECT and merely
        loses the speedup, and the `n_singular` counter says so.
        """
        if self.lu is not None:
            self.ages.append(self.age)
        H, F, U, sxy, P, _m, self.ws, free = hessian_csc(
            pos, diam, L, gamma, Ly=None if Ly_arg <= 0.0 else Ly_arg, ws=self.ws
        )
        self.gauge = int(np.argmax(free)) if free.any() else 0
        if free.all():
            self.free = None                       # the common case: no rattlers
        else:
            self.free = free.copy()
            self.n_rattler_steps += 1
        try:
            self.lu = splu(H, permc_spec="MMD_AT_PLUS_A",
                           options=dict(SymmetricMode=True))
        except RuntimeError:
            self.lu = None
            self.forced = False
            self.n_singular += 1
            return F.copy(), U, sxy, P, False
        self.age = 0
        self.forced = False
        self.n_fact += 1
        return F.copy(), U, sxy, P, True

    def solve(self, F):
        """Centre-of-mass-preserving Newton correction ``dx`` from ``H dx = F``.

        ``F`` is the FORCE (``-grad U``), so the Newton direction toward the
        minimum is ``+H^{-1} F``. The right-hand side is zeroed on the pinned
        degrees of freedom, and the mean is removed from the result: the null
        space of the unpinned Hessian is exactly the two uniform translations,
        so both the pinned solution and the mean-removed one solve the true
        system, and the mean-removed one is the branch that keeps the centre of
        mass fixed -- which is what FIRE does, since it starts from rest and the
        total force vanishes.

        WITH RATTLERS the mean is taken over the NON-rattlers only, and the
        rattlers stay at ``dx = 0``. Both properties hold for FIRE
        simultaneously and for the same reason: a rattler's force is zero, so
        FIRE never moves it, and the remaining forces therefore also sum to
        zero on their own, so the non-rattler centre of mass is preserved too.
        """
        b = F.reshape(-1).copy()
        b[2 * self.gauge] = 0.0
        b[2 * self.gauge + 1] = 0.0
        if self.free is not None:
            b.reshape(-1, 2)[~self.free] = 0.0
        dx = self.lu.solve(b).reshape(-1, 2)
        self.n_solve += 1
        if self.free is None:
            dx -= dx.mean(axis=0)
        else:
            dx[self.free] -= dx[self.free].mean(axis=0)
            dx[~self.free] = 0.0
        return dx


def newton_step(
    trial,
    diam,
    L,
    gamma,
    Ly_arg,
    br: BranchFollower,
    *,
    ftol: float = 1e-10,
    max_newton: int = MAX_NEWTON,
    theta_max: float = THETA_MAX,
    dx_cap: float = DX_CAP,
    refresh_iters: int = REFRESH_ITERS,
):
    """One elastic branch-following step from an affinely-kicked configuration.

    Returns ``(pos, U, sxy, P, fmax, ok, n_force, n_iter, reason)``. ``ok=False``
    means the caller must fall back to FIRE from ``trial``; nothing this
    function did is kept in that case.
    """
    x = trial
    if br.stale:
        F, U, sxy, P, ok = br.refactor(x, diam, L, gamma, Ly_arg)
        if not ok:
            return x, U, sxy, P, float(np.abs(F).max()), False, 1, 0, "singular"
    else:
        U, F, sxy, P = _pair(x, diam, L, gamma, Ly_arg)
    n_force = 1
    total_it = 0
    f = float(np.abs(F).max())
    if f < ftol:
        br.age += 1
        return x, U, sxy, P, f, True, n_force, 0, "no_correction"

    # TWO ROUNDS. The first uses whatever factorisation is in hand; if it does
    # not finish, the second refactorises at the current iterate and tries
    # again with a genuinely current Hessian. Only a failure with a CURRENT
    # Hessian is evidence that the minimum is gone -- a failure with an aged
    # one is evidence that the factorisation is stale, and calling that a
    # plastic event costs a 300 ms FIRE minimization for nothing. The retry
    # costs one factorisation plus at most `max_newton` traversals, ~5% of the
    # FIRE call it is trying to avoid.
    for rnd in (0, 1):
        stalled = False
        for _ in range(int(max_newton)):
            dx = br.solve(F)
            # descent / definiteness probe: dx.F = F^T H^-1 F > 0 iff H is
            # positive definite along this ray. This is what stops Newton
            # walking onto a saddle when the minimum has been destroyed.
            if not np.isfinite(dx).all() or float(np.einsum("ij,ij->", dx, F)) <= 0.0:
                return (x, U, sxy, P, f, False, n_force, total_it,
                        "not_positive_definite")
            if float(np.abs(dx).max()) > dx_cap:
                return x, U, sxy, P, f, False, n_force, total_it, "dx_too_large"
            x = x + dx
            U, F, sxy, P = _pair(x, diam, L, gamma, Ly_arg)
            n_force += 1
            total_it += 1
            fn = float(np.abs(F).max())
            if fn < ftol:
                br.age += 1
                if total_it > refresh_iters:
                    # Converged, but slowly: whatever its nominal age, this
                    # factorisation has aged out. Refresh before the next step.
                    br.forced = True
                return x, U, sxy, P, fn, True, n_force, total_it, "converged"
            if fn > theta_max * f:
                stalled = True
                f = fn
                break
            f = fn
        if rnd == 1:
            return (x, U, sxy, P, f, False, n_force, total_it,
                    "no_contraction" if stalled else "budget_exhausted")
        F, U, sxy, P, ok = br.refactor(x, diam, L, gamma, Ly_arg)
        f = float(np.abs(F).max())
        if not ok:
            return x, U, sxy, P, f, False, n_force, total_it, "singular"
    raise AssertionError("unreachable")                       # pragma: no cover


def newton_aqs_shear(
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
    max_newton: int = MAX_NEWTON,
    max_age: int = MAX_AGE,
    theta_max: float = THETA_MAX,
    dx_cap: float = DX_CAP,
    refresh_iters: int = REFRESH_ITERS,
    predictor: bool = True,
) -> dict:
    """Drop-in replacement for :func:`codimension.engine.shear.aqs_shear` using Newton steps.

    Same arguments, same returned dictionary, plus a ``"newton"`` entry holding
    the fallback fraction, the factorisation count and the reason histogram.
    The protocol is unchanged; see the module docstring for what is and is not
    the same as the FIRE stepper. There is no restart path here, so this always
    runs the whole trajectory and reports ``k_start = 0``; ``aqs_shear`` refuses
    a ``resume`` state under ``stepper="newton"`` rather than dropping it.
    """
    if Ly is not None and (not np.isfinite(float(Ly)) or float(Ly) <= 0.0):
        raise ValueError(f"Ly must be positive and finite, got {Ly}")
    pos = np.ascontiguousarray(pos, dtype=np.float64)
    diam = np.ascontiguousarray(diam, dtype=np.float64)
    rectangular = Ly is not None
    Lyy = float(L) if Ly is None else float(Ly)
    Ly_arg = 0.0 if Ly is None else float(Ly)
    n_steps = int(round(gamma_max / dgamma))

    gammas = np.empty(n_steps + 1)
    sxy = np.empty(n_steps + 1)
    ener = np.empty(n_steps + 1)
    press = np.empty(n_steps + 1)

    if rectangular:
        cur, info0 = fire_minimize(pos, diam, L, 0.0, ftol=ftol, Ly=Lyy)
    else:
        cur, info0 = fire_minimize(pos, diam, L, 0.0, ftol=ftol)
    n_unconverged = 0 if info0["converged"] else 1
    worst_fmax = info0["fmax"]
    U, _F, s, P = _pair(cur, diam, float(L), 0.0, Ly_arg)
    gammas[0], sxy[0], ener[0], press[0] = 0.0, s, U, P

    snapshots, snap_gamma = [], []
    prev_pos, prev_gamma = cur, 0.0
    nonaffine_per_step = np.empty((n_steps, len(diam)), dtype=np.float32)
    k_drop, best_drop = 0, -np.inf
    pos_drop, gamma_drop = cur, 0.0
    pos_ref, gamma_ref = None, float("nan")
    want_ref = None if ref_gamma is None else float(ref_gamma)

    br = BranchFollower(len(diam), max_age=max_age)
    n_fallback = 0
    n_force_newton = 0
    n_iter_hist: dict[int, int] = {}
    reasons: dict[str, int] = {}
    fallback_steps: list[int] = []

    dx_prev = None
    for k in range(1, n_steps + 1):
        gamma = k * dgamma
        trial = affine_shear(prev_pos, dgamma)
        # PREDICTOR. The nonaffine correction per unit strain varies smoothly
        # along an elastic branch, so the previous step's correction is a good
        # guess for this one and removes the leading O(dgamma) term of the
        # residual before the first solve. It changes the STARTING POINT only:
        # the accepted point still has max|F| < ftol, and the FIRE fallback
        # still starts from the pure affine kick `trial`, unchanged.
        start = trial if (dx_prev is None or not predictor) else trial + dx_prev
        cur, U, s, P, fmax, ok, nf, nit, reason = newton_step(
            start, diam, float(L), gamma, Ly_arg, br,
            ftol=ftol, max_newton=max_newton, theta_max=theta_max, dx_cap=dx_cap,
            refresh_iters=refresh_iters,
        )
        n_force_newton += nf
        reasons[reason] = reasons.get(reason, 0) + 1
        if ok:
            n_iter_hist[nit] = n_iter_hist.get(nit, 0) + 1
            dx_prev = cur - trial
        else:
            # PLASTIC EVENT. Discard everything Newton did and hand the step,
            # unchanged, to the existing minimizer from the same affinely
            # kicked configuration the existing stepper would have used.
            n_fallback += 1
            fallback_steps.append(k)
            br.invalidate()
            dx_prev = None
            if rectangular:
                cur, info = fire_minimize(trial, diam, L, gamma, ftol=ftol, Ly=Lyy)
            else:
                cur, info = fire_minimize(trial, diam, L, gamma, ftol=ftol)
            if not info["converged"]:
                n_unconverged += 1
            fmax = info["fmax"]
            U, _F, s, P = _pair(cur, diam, float(L), gamma, Ly_arg)
        worst_fmax = max(worst_fmax, fmax)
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
        if want_ref is not None and pos_ref is None and gamma >= want_ref - 0.5 * dgamma:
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
        "snapshots": np.array(snapshots) if snapshots else np.empty((0, len(diam), 2)),
        "snapshot_gamma": np.array(snap_gamma),
        "nonaffine_at_max_drop": nonaffine_per_step[k_drop].astype(np.float64),
        "nonaffine_per_step": nonaffine_per_step,
        "k_max_drop": k_drop,
        "k_start": 0,
        "n_unconverged": n_unconverged,
        "worst_fmax": worst_fmax,
        "newton": {
            "n_steps": n_steps,
            "n_fallback": n_fallback,
            "fallback_frac": n_fallback / max(n_steps, 1),
            "n_factorisations": br.n_fact,
            "n_singular": br.n_singular,
            "n_rattler_factorisations": br.n_rattler_steps,
            "n_solves": br.n_solve,
            "n_force_newton": n_force_newton,
            "mean_age": float(np.mean(br.ages)) if br.ages else float("nan"),
            "iters_hist": dict(sorted(n_iter_hist.items())),
            "reasons": dict(sorted(reasons.items())),
            "fallback_steps": np.array(fallback_steps, dtype=np.int64),
        },
    }
