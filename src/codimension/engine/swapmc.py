"""NVT swap Monte Carlo for the continuously polydisperse model.

A sweep is N attempted moves. Each attempt is a diameter swap with
probability ``swap_prob``, otherwise a single-particle translation. Local
energy differences use a cell-list neighbour scan, so a move costs
O(neighbours) rather than O(N).

Swaps are restricted to pairs with ``|sigma_i - sigma_j| < swap_dmax``. An
unrestricted swap almost always proposes a large diameter change into a tight
cage and is rejected; the restriction is what makes deep annealing tractable.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from codimension.engine.kernels import (
    _pair_loop,
    _sigma_ij,
    build_cell_list,
    cell_grid,
    minimum_image,
)
from codimension.engine.model import C0, C2, C4, XC

_JIT = dict(fastmath=True, cache=True, nogil=True)


@njit(inline="always", **_JIT)
def _pair_energy(dx, dy, sij):
    r2 = dx * dx + dy * dy
    rc = XC * sij
    if r2 >= rc * rc or r2 == 0.0:
        return 0.0
    x2 = r2 / (sij * sij)
    return x2**-6.0 + C0 + C2 * x2 + C4 * x2 * x2


@njit(**_JIT)
def _local_energy(pos, diam, Lx, Ly, head, nxt, ncx_n, ncy_n, cwx, cwy, i, xi, yi, si):
    """Energy of particle i at (xi, yi) with diameter si against all j != i.

    Scans the 3x3 cell block around (xi, yi). Valid because preparation runs
    at zero strain, so no Lees-Edwards x-stripe widening is needed. The box may
    be rectangular: the grid is ncx_n x ncy_n with cell sides (cwx, cwy), and at
    Lx == Ly it is the square 3x3 scan unchanged.
    """
    e = 0.0
    cx = int((xi % Lx) / cwx)
    cy = int((yi % Ly) / cwy)
    if cx >= ncx_n:
        cx = ncx_n - 1
    if cy >= ncy_n:
        cy = ncy_n - 1
    for dcy in range(-1, 2):
        ncy = (cy + dcy) % ncy_n
        for dcx in range(-1, 2):
            ncx = (cx + dcx) % ncx_n
            j = head[ncy * ncx_n + ncx]
            while j != -1:
                if j != i:
                    dx, dy = minimum_image(
                        xi - pos[j, 0], yi - pos[j, 1], Lx, 0.0, Ly
                    )
                    e += _pair_energy(dx, dy, _sigma_ij(si, diam[j]))
                j = nxt[j]
    return e


@njit(**_JIT)
def _run(
    pos, diam, L, T, n_sweeps, swap_prob, disp_max, swap_dmax, seed, sample_every,
    Ly=0.0,
):
    np.random.seed(seed)
    n = pos.shape[0]
    p = pos.copy()
    d = diam.copy()
    beta = 1.0 / T
    Lyy = L if Ly <= 0.0 else Ly

    rcm = XC * d.max()
    nc_x, nc_y, cwx, cwy = cell_grid(L, rcm, Lyy)

    trace = np.empty(n_sweeps, dtype=np.float64)
    acc_t = 0
    att_t = 0
    acc_s = 0
    att_s = 0  # proposals passing the dmax gate (the denominator quoted in the literature)
    prop_s = 0  # all swap proposals, including dmax-ineligible null moves

    n_saved = 0 if sample_every <= 0 else n_sweeps // sample_every
    saved = np.empty((max(n_saved, 1), n, 2), dtype=np.float64)
    saved_d = np.empty((max(n_saved, 1), n), dtype=np.float64)
    k_saved = 0

    dummy = np.empty((1, 2), dtype=np.int64)
    head, nxt = build_cell_list(p, L, 0.0, rcm, Lyy)
    since_rebuild = 0

    for sweep in range(n_sweeps):
        for _ in range(n):
            if np.random.random() < swap_prob:
                prop_s += 1
                i = np.random.randint(0, n)
                j = np.random.randint(0, n)
                if i == j:
                    continue
                si = d[i]
                sj = d[j]
                dd = si - sj
                if dd < 0.0:
                    dd = -dd
                # A dmax-ineligible proposal is a symmetric null move: it keeps
                # the chain valid but is not an attempt in the reported rate.
                if dd == 0.0 or dd >= swap_dmax:
                    continue
                att_s += 1
                e_old = _local_energy(
                    p, d, L, Lyy, head, nxt, nc_x, nc_y, cwx, cwy,
                    i, p[i, 0], p[i, 1], si,
                )
                e_old += _local_energy(
                    p, d, L, Lyy, head, nxt, nc_x, nc_y, cwx, cwy,
                    j, p[j, 0], p[j, 1], sj,
                )
                # Apply the swap to d BEFORE measuring e_new. Passing the trial
                # diameter while d still holds the old one makes the i-j pair
                # itself wrong whenever i and j are mutual neighbours: it scores
                # v(sigma(sj,sj)) + v(sigma(si,si)) instead of 2*v(sigma(si,sj)),
                # whose true contribution to dE is exactly zero. The error is
                # always positive and symmetric under i<->j, so the chain
                # samples exp(-2*beta*U) on those moves -- an effective T/2, not
                # Boltzmann at any temperature. Hits ~n_neighbours/N of proposals.
                d[i] = sj
                d[j] = si
                e_new = _local_energy(
                    p, d, L, Lyy, head, nxt, nc_x, nc_y, cwx, cwy,
                    i, p[i, 0], p[i, 1], sj,
                )
                e_new += _local_energy(
                    p, d, L, Lyy, head, nxt, nc_x, nc_y, cwx, cwy,
                    j, p[j, 0], p[j, 1], si,
                )
                dE = e_new - e_old
                d[i] = si
                d[j] = sj
                if dE <= 0.0 or np.random.random() < np.exp(-beta * dE):
                    d[i] = sj
                    d[j] = si
                    acc_s += 1
            else:
                att_t += 1
                i = np.random.randint(0, n)
                si = d[i]
                e_old = _local_energy(
                    p, d, L, Lyy, head, nxt, nc_x, nc_y, cwx, cwy,
                    i, p[i, 0], p[i, 1], si,
                )
                nx = p[i, 0] + disp_max * (2.0 * np.random.random() - 1.0)
                ny = p[i, 1] + disp_max * (2.0 * np.random.random() - 1.0)
                e_new = _local_energy(
                    p, d, L, Lyy, head, nxt, nc_x, nc_y, cwx, cwy, i, nx, ny, si
                )
                dE = e_new - e_old
                if dE <= 0.0 or np.random.random() < np.exp(-beta * dE):
                    p[i, 0] = nx % L
                    p[i, 1] = ny % Lyy
                    acc_t += 1
                    since_rebuild += 1

        # Rebuild the cell list once per sweep: accepted translations are
        # bounded by disp_max, so a stale list would silently drop pairs.
        if since_rebuild > 0:
            head, nxt = build_cell_list(p, L, 0.0, rcm, Lyy)
            since_rebuild = 0

        U, _, _, _, _ = _pair_loop(p, d, L, 0.0, False, dummy, Lyy)
        trace[sweep] = U / n
        if sample_every > 0 and (sweep + 1) % sample_every == 0 and k_saved < n_saved:
            saved[k_saved] = p
            saved_d[k_saved] = d
            k_saved += 1

    at = acc_t / att_t if att_t > 0 else 0.0
    asw = acc_s / att_s if att_s > 0 else 0.0
    return p, d, trace, at, asw, att_s, prop_s, saved[:k_saved], saved_d[:k_saved]


def swap_mc_run(
    pos,
    diam,
    L,
    T,
    *,
    n_sweeps: int,
    swap_prob: float = 0.2,
    disp_max: float = 0.115,
    swap_dmax: float = 0.2,
    seed: int = 0,
    sample_every: int = 0,
    Ly: float | None = None,
) -> dict:
    """Run NVT swap MC. ``L`` is the x box length; ``Ly=None`` means square."""
    Ly_arg = 0.0 if Ly is None else float(Ly)
    p, d, trace, at, asw, att_s, prop_s, saved, saved_d = _run(
        np.ascontiguousarray(pos, dtype=np.float64),
        np.ascontiguousarray(diam, dtype=np.float64),
        float(L),
        float(T),
        int(n_sweeps),
        float(swap_prob),
        float(disp_max),
        float(swap_dmax),
        int(seed),
        int(sample_every),
        Ly_arg,
    )
    overlap = (
        np.array(
            [self_overlap(saved[k], saved[0], L, Ly=Ly) for k in range(len(saved))]
        )
        if len(saved)
        else np.empty(0)
    )
    return {
        "pos": p,
        "diam": d,
        "energy_trace": trace,
        "accept_trans": float(at),
        "accept_swap": float(asw),
        "n_swap_attempts": int(att_s),
        "n_swap_proposals": int(prop_s),
        "swap_eligible_frac": float(att_s / prop_s) if prop_s else 0.0,
        "overlap_trace": overlap,
        "sampled_configs": saved,
        "sampled_diams": saved_d,
    }


def self_overlap(pos_a, pos_b, L, a: float = 0.3, *, Ly: float | None = None) -> float:
    """Fraction of particles still within ``a`` of where they were.

    Unsheared periodic wrap (preparation runs at gamma = 0): x on L, y on Ly.
    ``Ly=None`` means Ly = L and reproduces the square wrap exactly.
    """
    d = np.asarray(pos_a) - np.asarray(pos_b)
    Lyy = float(L) if Ly is None else float(Ly)
    d[:, 0] -= np.round(d[:, 0] / L) * L
    d[:, 1] -= np.round(d[:, 1] / Lyy) * Lyy
    return float((np.hypot(d[:, 0], d[:, 1]) < a).mean())


def equilibration_report(
    energy_trace, *, tail_frac: float = 0.5, max_drift_frac: float = 0.05
) -> dict:
    """Test whether the energy trace has plateaued.

    Criterion: the residual drift across the trace tail must be a small
    fraction of the total relaxation the run achieved.

    A pure drift_z test (drift over its own standard error) is NOT usable here.
    The standard error shrinks as the trace lengthens, so for a long,
    well-sampled trace any systematic drift at all -- however physically
    negligible -- registers as "not equilibrated", while a short trace passes
    on noise. Measured across ten temperatures that criterion produced
    scattered 0/0.33/0.67/1.0 pass rates with no temperature trend, including
    failures at T=1.0 where equilibration is trivial. drift_z is still
    reported as a diagnostic, but the verdict uses the physical scale.
    """
    u = np.asarray(energy_trace, dtype=np.float64)
    if len(u) < 8:
        return {
            "u_mean": float(u.mean()) if len(u) else float("nan"),
            "u_sem": float("nan"),
            "drift_z": float("nan"),
            "drift_frac": float("nan"),
            "total_relaxation": float("nan"),
            "equilibrated": False,
        }
    k = max(int(len(u) * (1.0 - tail_frac)), 0)
    tail = u[k:]
    half = len(tail) // 2
    first, second = tail[:half], tail[half:]

    sem = np.sqrt(first.var(ddof=1) / len(first) + second.var(ddof=1) / len(second))
    drift = float(second.mean() - first.mean())
    drift_z = drift / sem if sem > 0 else 0.0

    # Total relaxation achieved: from the initial plateau to the final tail.
    head = u[: max(len(u) // 20, 1)]
    total = float(head.mean() - tail.mean())
    tail_sd = float(tail.std(ddof=1))

    # Accept the drift if it is EITHER a small fraction of the total relaxation
    # OR inside the trace's own fluctuation band. The second clause matters for
    # an already-flat trace, where total relaxation is ~0 and the ratio alone
    # is undefined -- dividing by it would fail a perfectly equilibrated run.
    tolerance = max(max_drift_frac * abs(total), tail_sd)
    drift_frac = abs(drift) / abs(total) if abs(total) > 1e-12 else float("nan")

    return {
        "u_mean": float(tail.mean()),
        "u_sem": tail_sd / np.sqrt(len(tail)),
        "drift_z": float(drift_z),
        "drift_frac": float(drift_frac),
        "total_relaxation": total,
        "tail_sd": tail_sd,
        "equilibrated": bool(abs(drift) < tolerance),
    }
