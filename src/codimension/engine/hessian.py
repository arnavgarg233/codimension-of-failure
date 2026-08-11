"""Sparse Hessian of the NBC pair potential, fused with the force traversal.

The stiffness block of a central pair potential v(r), with n = r_ij / r:

    K_ij = (v''(r) - v'(r)/r) n n^T + (v'(r)/r) I

so d2U/dr_i dr_i and d2U/dr_j dr_j each receive +K_ij and the two cross blocks
receive -K_ij. The second term is the PRESTRESS (or "tension") part: it is what
makes the Hessian change along an elastic branch even when no contact is made
or broken, because v'/r is finite and the unit normals n rotate. See
:func:`hessian_csc` for the consequences.

TRAVERSAL. :func:`_pair_loop_hess` is :func:`codimension.engine.kernels._pair_loop` with the
Hessian accumulation added inside the innermost ``if r2 < rc*rc`` branch and
nothing else changed: same fold, same cell grid, same x-stripe logic, same
cell-ordered renumbering (:func:`codimension.engine.kernels.build_cell_order`),
same neighbour ordering, same energy/force/stress arithmetic in the same order.
The ``U``, ``F``, ``sxy`` and ``vir`` it returns are therefore bitwise identical
to what ``_pair_loop`` returns for the same arguments, which is asserted in
``tests/test_hessian.py``. That identity is a property of the ORDER of
accumulation, so the two traversals have to be kept in step: when ``_pair_loop``
moved from the linked-list pointer chase to the cell-ordered contiguous scan,
this one had to move with it.

SIGN CONVENTION, which is the one place this is easy to get wrong. The engine's
``F`` is the FORCE, ``F = -dU/dx``. A Newton correction toward a minimum is
therefore

    H dx = +F        (not -F, which is the gradient form)

and :func:`codimension.engine.newton` uses that sign.
"""

from __future__ import annotations

import numpy as np
from numba import njit
from scipy import sparse

from codimension.engine.kernels import (
    _max_cut,
    _sigma_ij,
    build_cell_order,
    cell_grid,
    le_fold,
    minimum_image,
)
from codimension.engine.model import C0, C2, C4, XC

_JIT = dict(fastmath=True, cache=True, nogil=True)


@njit(**_JIT)
def _pair_loop_hess(pos_raw, diam, L, gamma, Ly, pi, pj, pk, Hd, F):
    """Fused force + Hessian traversal. Returns (U, sxy, vir, npairs).

    ``pi``/``pj`` (int64, capacity C) and ``pk`` (float64, (C, 3)) receive the
    pair index lists and the three independent components (Kxx, Kxy, Kyy) of
    each pair's stiffness block; ``Hd`` (float64, (n, 3)) receives the
    accumulated diagonal blocks and ``F`` (float64, (n, 2)) the forces. All four
    are overwritten. If ``npairs`` exceeds the capacity of ``pi`` the pair
    arrays are not filled beyond it and the caller must retry with a larger
    buffer; the count returned is always the true one.
    """
    Lyy = L if Ly <= 0.0 else Ly
    pos = le_fold(pos_raw, L, gamma, Lyy)
    n = pos.shape[0]
    rcm = _max_cut(diam)
    start, order = build_cell_order(pos, L, rcm, Lyy)
    ncell_x, ncell_y, cwx, cwy = cell_grid(L, rcm, Lyy)

    if Lyy == L:
        g_eff = gamma - np.round(gamma)
        xspan = int(np.ceil(abs(g_eff) * L / cwx)) + 1
    else:
        shift = gamma * Lyy
        shift -= np.round(shift / L) * L
        xspan = int(np.ceil(abs(shift) / cwx)) + 1

    y_short = ncell_y < 4 and (Lyy - 2.0 * cwy) < rcm and ncell_x > 3

    cap = pi.shape[0]
    U = 0.0
    sxy = 0.0
    vir = 0.0
    npairs = 0

    # Particle data in cell order, packed exactly as in ``_pair_loop``. The two
    # write-only accumulators (force, diagonal stiffness block) live in the same
    # slot numbering and are scattered back through ``order`` at the end, so the
    # caller still sees ``F`` and ``Hd`` in its own indexing.
    q = np.empty((n, 3), dtype=np.float64)
    for t in range(n):
        o = order[t]
        q[t, 0] = pos[o, 0]
        q[t, 1] = pos[o, 1]
        q[t, 2] = diam[o]
    qf = np.zeros_like(pos)
    qh = np.zeros((n, 3), dtype=np.float64)

    for cy in range(ncell_y):
        for cx in range(ncell_x):
            c_self = cy * ncell_x + cx
            for i in range(start[c_self], start[c_self + 1]):
                xi = q[i, 0]
                yi = q[i, 1]
                di = q[i, 2]
                fxi = 0.0
                fyi = 0.0
                hxx = 0.0
                hxy = 0.0
                hyy = 0.0
                for dcy in range(-1, 2):
                    ncy = cy + dcy
                    wrapped = False
                    if ncy < 0:
                        ncy += ncell_y
                        wrapped = True
                    elif ncy >= ncell_y:
                        ncy -= ncell_y
                        wrapped = True
                    if wrapped or y_short:
                        if 2 * xspan + 1 >= ncell_x:
                            n_scan = ncell_x
                            base = 0
                        else:
                            n_scan = 2 * xspan + 1
                            base = cx - xspan
                    else:
                        n_scan = 3
                        base = cx - 1
                    for k in range(n_scan):
                        ncx = (base + k) % ncell_x
                        c_nb = ncy * ncell_x + ncx
                        lo = start[c_nb]
                        if lo <= i:
                            lo = i + 1
                        for j in range(lo, start[c_nb + 1]):
                            dx, dy = minimum_image(
                                xi - q[j, 0],
                                yi - q[j, 1],
                                L,
                                gamma,
                                Lyy,
                            )
                            r2 = dx * dx + dy * dy
                            sij = _sigma_ij(di, q[j, 2])
                            rc = XC * sij
                            if r2 < rc * rc and r2 > 0.0:
                                r = np.sqrt(r2)
                                x = r / sij
                                x2 = x * x
                                x4 = x2 * x2
                                xm12 = x2**-6.0
                                U += xm12 + C0 + C2 * x2 + C4 * x4
                                dvdr = (
                                    -12.0 * xm12 / x
                                    + 2.0 * C2 * x
                                    + 4.0 * C4 * x * x2
                                ) / sij
                                fr = -dvdr / r
                                fxi += fr * dx
                                fyi += fr * dy
                                qf[j, 0] -= fr * dx
                                qf[j, 1] -= fr * dy
                                sxy += dvdr * dx * dy / r
                                vir += dvdr * r
                                # --- Hessian block -------------------- #
                                # v'' = (156 x^-14 + 2 c2 + 12 c4 x^2)/s^2
                                d2v = (
                                    156.0 * xm12 / x2 + 2.0 * C2 + 12.0 * C4 * x2
                                ) / (sij * sij)
                                b = dvdr / r
                                a = (d2v - b) / r2
                                kxx = a * dx * dx + b
                                kxy = a * dx * dy
                                kyy = a * dy * dy + b
                                # The block is invariant under swapping the two
                                # members (dx, dy both negate, every entry is
                                # quadratic in them), so the renumbering leaves
                                # it bit for bit alone; only the original
                                # indices have to be recovered.
                                if npairs < cap:
                                    pi[npairs] = order[i]
                                    pj[npairs] = order[j]
                                    pk[npairs, 0] = kxx
                                    pk[npairs, 1] = kxy
                                    pk[npairs, 2] = kyy
                                hxx += kxx
                                hxy += kxy
                                hyy += kyy
                                qh[j, 0] += kxx
                                qh[j, 1] += kxy
                                qh[j, 2] += kyy
                                npairs += 1
                qf[i, 0] += fxi
                qf[i, 1] += fyi
                qh[i, 0] += hxx
                qh[i, 1] += hxy
                qh[i, 2] += hyy

    for t in range(n):
        o = order[t]
        F[o, 0] = qf[t, 0]
        F[o, 1] = qf[t, 1]
        Hd[o, 0] = qh[t, 0]
        Hd[o, 1] = qh[t, 1]
        Hd[o, 2] = qh[t, 2]
    return U, sxy, vir, npairs


class HessianWorkspace:
    """Reusable buffers for :func:`hessian_csc`, so a sweep allocates once."""

    __slots__ = ("n", "cap", "pi", "pj", "pk", "Hd", "F", "rows", "cols", "vals")

    def __init__(self, n: int, cap: int | None = None):
        self.n = int(n)
        self.cap = int(cap) if cap is not None else max(64, 8 * int(n))
        self._alloc()

    def _alloc(self):
        self.pi = np.empty(self.cap, dtype=np.int64)
        self.pj = np.empty(self.cap, dtype=np.int64)
        self.pk = np.empty((self.cap, 3), dtype=np.float64)
        self.Hd = np.empty((self.n, 3), dtype=np.float64)
        self.F = np.empty((self.n, 2), dtype=np.float64)
        # index/value scratch for the COO assembly, sized on first use
        self.rows = None
        self.cols = None
        self.vals = None

    def grow(self, cap: int):
        self.cap = int(cap)
        self._alloc()


def hessian_csc(pos, diam, L, gamma, *, Ly=None, ws: HessianWorkspace | None = None,
                pin: bool = True):
    """Assemble the sparse Hessian and the forces in ONE pair traversal.

    Returns ``(H, F, U, sigma_xy, pressure, npairs, ws, free)`` with ``H`` in
    CSC (what :func:`scipy.sparse.linalg.splu` wants), ``F``, ``U``,
    ``sigma_xy``, ``pressure`` bitwise equal to
    :func:`codimension.engine.kernels.energy_forces_stress`, and ``free`` the boolean mask of
    particles that have at least one interaction.

    THE HESSIAN IS NOT CONSTANT ALONG AN ELASTIC BRANCH. Both terms of the
    stiffness block move: ``v'(r)/r`` is the prestress, nonzero in a jammed
    solid at rest, and ``n n^T`` rotates as the contact normals rotate under
    shear. A factorisation is therefore an approximation whose quality decays
    with strain, which is why :func:`codimension.engine.newton.newton_aqs_shear` reuses one
    only under an explicit contraction monitor and a hard age cap.

    ``pin=True`` applies a Dirichlet elimination (rows and columns dropped,
    unit diagonals in their place) of

    * the two degrees of freedom of one GAUGE particle, which kills the two
      translational zero modes. That is exact, not a regularisation: the
      unpinned Hessian's null space is exactly the two uniform translations, so
      the pinned system has the unique solution of the full system that holds
      the gauge particle fixed, and subtracting the mean of that solution
      recovers the centre-of-mass-preserving one;
    * both degrees of freedom of every RATTLER -- a particle with no neighbour
      inside the cutoff, whose 2x2 diagonal block is identically zero and which
      therefore contributes two more exact zero modes. This is also exact
      rather than a convenience: a rattler feels no force at any time, so
      ``fire_minimize``, which starts from rest, never moves it, and pinning it
      at ``dx = 0`` is what FIRE does. MEASURED: one of the 30 production
      parents at N=1024 (seed 925195) grows a rattler at gamma = 0.0812 and
      keeps losing and regaining it thereafter, taking the Hessian from 2 zero
      modes to 4. Without this the factorisation is structurally singular, the
      solve returns garbage, the contraction monitor catches it and the step
      falls back to FIRE -- correct, but that parent's fallback fraction went
      to 6.7% and its speedup to 5.0x against ~18x for the rest.

    The gauge particle is the first NON-rattler, because pinning a rattler
    fixes no gauge: its degrees of freedom are already decoupled.

    With no rattlers this is byte for byte the previous behaviour: ``free`` is
    all true, the gauge is particle 0, and the mean is taken over everything.
    """
    pos = np.ascontiguousarray(pos, dtype=np.float64)
    diam = np.ascontiguousarray(diam, dtype=np.float64)
    n = pos.shape[0]
    Ly_arg = 0.0 if Ly is None else float(Ly)
    if ws is None or ws.n != n:
        ws = HessianWorkspace(n)
    while True:
        U, sxy, vir, m = _pair_loop_hess(
            pos, diam, float(L), float(gamma), Ly_arg,
            ws.pi, ws.pj, ws.pk, ws.Hd, ws.F,
        )
        if m <= ws.cap:
            break
        ws.grow(2 * m)

    pi = ws.pi[:m]
    pj = ws.pj[:m]
    kxx = ws.pk[:m, 0]
    kxy = ws.pk[:m, 1]
    kyy = ws.pk[:m, 2]
    Hd = ws.Hd

    nnz = 4 * n + 8 * m
    if ws.rows is None or ws.rows.size != nnz:
        ws.rows = np.empty(nnz, dtype=np.int32)
        ws.cols = np.empty(nnz, dtype=np.int32)
        ws.vals = np.empty(nnz, dtype=np.float64)
    rows, cols, vals = ws.rows, ws.cols, ws.vals

    d0 = 2 * np.arange(n, dtype=np.int32)
    d1 = d0 + 1
    rows[0:4 * n:4] = d0
    cols[0:4 * n:4] = d0
    vals[0:4 * n:4] = Hd[:, 0]
    rows[1:4 * n:4] = d0
    cols[1:4 * n:4] = d1
    vals[1:4 * n:4] = Hd[:, 1]
    rows[2:4 * n:4] = d1
    cols[2:4 * n:4] = d0
    vals[2:4 * n:4] = Hd[:, 1]
    rows[3:4 * n:4] = d1
    cols[3:4 * n:4] = d1
    vals[3:4 * n:4] = Hd[:, 2]

    o = 4 * n
    i0 = (2 * pi).astype(np.int32)
    i1 = i0 + 1
    j0 = (2 * pj).astype(np.int32)
    j1 = j0 + 1
    # block (i, j) = -K and block (j, i) = -K (K is symmetric)
    for s, (rr, cc, vv) in enumerate(
        (
            (i0, j0, kxx), (i0, j1, kxy), (i1, j0, kxy), (i1, j1, kyy),
            (j0, i0, kxx), (j0, i1, kxy), (j1, i0, kxy), (j1, i1, kyy),
        )
    ):
        rows[o + s:o + 8 * m:8] = rr
        cols[o + s:o + 8 * m:8] = cc
        np.negative(vv, out=vals[o + s:o + 8 * m:8])

    free = (Hd[:, 0] != 0.0) | (Hd[:, 1] != 0.0) | (Hd[:, 2] != 0.0)
    if pin:
        held = ~free                       # rattlers
        gauge = int(np.argmax(free)) if free.any() else 0
        held = held.copy()
        held[gauge] = True                 # plus the translational gauge
        pin_dof = np.repeat(held, 2)
        keep = ~pin_dof[rows] & ~pin_dof[cols]
        d = np.flatnonzero(pin_dof).astype(np.int32)
        rows_k = np.concatenate([rows[keep], d])
        cols_k = np.concatenate([cols[keep], d])
        vals_k = np.concatenate([vals[keep], np.ones(d.size)])
    else:
        rows_k, cols_k, vals_k = rows, cols, vals

    H = sparse.coo_matrix(
        (vals_k, (rows_k, cols_k)), shape=(2 * n, 2 * n)
    ).tocsc()
    V = float(L) * (float(L) if Ly is None else float(Ly))
    return H, ws.F, U, sxy / V, -vir / (2.0 * V), m, ws, free
