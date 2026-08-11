"""FIRE 2.0 minimization to the inherent structure at fixed shear strain."""

from __future__ import annotations

import numpy as np
from numba import njit

from codimension.engine.kernels import _pair_loop

_JIT = dict(fastmath=True, cache=True, nogil=True)

N_MIN = 5
F_INC = 1.1
F_DEC = 0.5
ALPHA_START = 0.1
F_ALPHA = 0.99


@njit(**_JIT)
def _fire(pos, diam, L, gamma, ftol, max_steps, dt_start, dt_max, max_disp, Ly=0.0):
    dummy = np.empty((1, 2), dtype=np.int64)
    n = pos.shape[0]
    p = pos.copy()
    v = np.zeros_like(p)
    dt = dt_start
    alpha = ALPHA_START
    n_pos = 0
    U, F, _, _, _ = _pair_loop(p, diam, L, gamma, False, dummy, Ly)

    steps = 0
    fmax = np.abs(F).max()
    converged = fmax < ftol
    while steps < max_steps and not converged:
        power = 0.0
        for i in range(n):
            power += v[i, 0] * F[i, 0] + v[i, 1] * F[i, 1]

        if power > 0.0:
            n_pos += 1
            vnorm = 0.0
            fnorm = 0.0
            for i in range(n):
                vnorm += v[i, 0] * v[i, 0] + v[i, 1] * v[i, 1]
                fnorm += F[i, 0] * F[i, 0] + F[i, 1] * F[i, 1]
            vnorm = np.sqrt(vnorm)
            fnorm = np.sqrt(fnorm)
            if fnorm > 0.0:
                scale = alpha * vnorm / fnorm
                for i in range(n):
                    v[i, 0] = (1.0 - alpha) * v[i, 0] + scale * F[i, 0]
                    v[i, 1] = (1.0 - alpha) * v[i, 1] + scale * F[i, 1]
            if n_pos > N_MIN:
                dt = min(dt * F_INC, dt_max)
                alpha *= F_ALPHA
        else:
            n_pos = 0
            # FIRE 2.0: back up half a step at the OLD dt, then freeze and shrink
            for i in range(n):
                p[i, 0] -= 0.5 * dt * v[i, 0]
                p[i, 1] -= 0.5 * dt * v[i, 1]
                v[i, 0] = 0.0
                v[i, 1] = 0.0
            dt *= F_DEC
            alpha = ALPHA_START

        # semi-implicit Euler (unit masses)
        for i in range(n):
            v[i, 0] += dt * F[i, 0]
            v[i, 1] += dt * F[i, 1]

        # Cap the per-step displacement. The x^-12 core makes forces enormous
        # for even mild overlap (fmax ~ 1e5 is routine after an affine shear
        # kick), and an uncapped dt*v step throws particles across the box,
        # after which FIRE oscillates instead of relaxing.
        smax = 0.0
        for i in range(n):
            s = dt * np.sqrt(v[i, 0] * v[i, 0] + v[i, 1] * v[i, 1])
            if s > smax:
                smax = s
        if smax > max_disp:
            scale = max_disp / smax
            for i in range(n):
                v[i, 0] *= scale
                v[i, 1] *= scale

        for i in range(n):
            p[i, 0] += dt * v[i, 0]
            p[i, 1] += dt * v[i, 1]

        U, F, _, _, _ = _pair_loop(p, diam, L, gamma, False, dummy, Ly)
        fmax = np.abs(F).max()
        converged = fmax < ftol
        steps += 1

    return p, steps, fmax, U, converged


def fire_minimize(
    pos,
    diam,
    L,
    gamma,
    *,
    ftol: float = 1e-10,
    max_steps: int = 200_000,
    dt_start: float = 0.005,
    dt_max: float = 0.05,
    max_disp: float = 0.001,
    retries: int = 3,
    Ly: float | None = None,
):
    """Minimize to the inherent structure at fixed strain.

    Returns (minimized_positions, info) where info carries ``steps``,
    ``fmax``, ``energy``, ``converged`` and ``attempts``.

    On failure the step size is halved and the displacement cap quartered, then
    the minimization is retried. Plain FIRE stalls at a plastic instability --
    measured failure at gamma=0.074 during an otherwise ordinary AQS sweep --
    and an unconverged step silently corrupts the stress at exactly the strains
    the failure phenotype cares about most. ``max_disp`` defaults to 0.001. The
    inherent-structure energy is not converged at 0.02 (dU/N up to 1.15e-2) and
    is STILL not converged at 0.005 (residual 4.3e-3, i.e. as large as the error
    that ruled out 0.02); the plateau begins at or below 0.002. u_inherent is a
    matching covariate downstream, so this has to be in the converged regime.
    Note the cap only binds on the initial quench of a liquid -- along an AQS
    sweep a 1e-4 affine kick never reaches it, so 0.02 vs 0.005 was a literal
    no-op there.

    ``L`` is the x box length. ``Ly=None`` (the default) means a square box and
    takes the identical code path as before the box was allowed to be
    rectangular; pass ``Ly`` for a (Lx, Ly) Lees-Edwards cell.
    """
    pos = np.ascontiguousarray(pos, dtype=np.float64)
    diam = np.ascontiguousarray(diam, dtype=np.float64)
    Ly_arg = 0.0 if Ly is None else float(Ly)
    total = 0
    dt0, dtm, mdisp = float(dt_start), float(dt_max), float(max_disp)
    best = None
    for attempt in range(int(retries) + 1):
        p, steps, fmax, U, converged = _fire(
            pos, diam, float(L), float(gamma), float(ftol),
            int(max_steps), dt0, dtm, mdisp, Ly_arg,
        )
        total += int(steps)
        # Keep the BEST attempt, not the last. Each retry shrinks dt and the
        # displacement cap, so a later attempt covers less ground on the same
        # step budget: returning the last one made a forced failure come back
        # five orders of magnitude worse in fmax than doing no retry at all.
        if best is None or fmax < best[2]:
            best = (p, steps, fmax, U, converged, attempt + 1)
        if converged:
            break
        dt0 *= 0.5
        dtm *= 0.5
        mdisp *= 0.25
    p, _, fmax, U, converged, best_attempt = best
    return p, {
        "steps": total,
        "fmax": float(fmax),
        "energy": float(U),
        "converged": bool(converged),
        "attempts": attempt + 1,
        "best_attempt": best_attempt,
    }
