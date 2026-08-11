"""numba kernels: Lees-Edwards minimum image, cell list, energy/force/stress.

Sign conventions (fixed once, relied on downstream):
    r_ij = r_i - r_j
    F_i  = -(dv/dr) * r_ij / r
    sigma_xy = (1/V) * sum_{i<j} (dv/dr) * (1/r) * r_ij_x * r_ij_y
    pressure = -(1/(2V)) * sum_{i<j} (dv/dr) * r      (2D)

BOX SHAPE. The box is (Lx, Ly) with Lees-Edwards cell vectors

    a1 = (Lx, 0)                a2 = (gamma * Ly, Ly)

so one image step in y carries gamma * Ly in x, y wraps on Ly and x wraps on
Lx. Every public kernel takes the x length as its ``L`` argument plus an
OPTIONAL trailing ``Ly``; ``Ly <= 0`` (the default) means Ly = Lx. That default
path executes the identical sequence of floating-point operations as the
square-only kernel it replaced, so it is bitwise backward compatible; the
regression tests in ``tests/test_kernels.py`` pin that equivalence operation
by operation.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from codimension.engine.model import C0, C2, C4, NONADDITIVITY, XC

_JIT = dict(fastmath=True, cache=True, nogil=True)


@njit(inline="always", **_JIT)
def _sigma_ij(si, sj):
    d = si - sj
    if d < 0.0:
        d = -d
    return 0.5 * (si + sj) * (1.0 - NONADDITIVITY * d)


@njit(**_JIT)
def minimum_image(dx, dy, L, gamma, Ly=0.0):
    """Lees-Edwards minimum image for a box (L, Ly) sheared along x by gamma.

    ``L`` is the x length; ``Ly <= 0`` means Ly = L (square, the legacy call).

    Derivation from the cell vectors a1 = (Lx, 0), a2 = (gamma*Ly, Ly): the
    y component of an image offset is n2*Ly alone, so the y wrap uses Ly; that
    same image step drags x by n2*gamma*Ly; and what remains in x is wrapped by
    multiples of Lx. Hence, in order: wrap y on Ly, subtract iy*gamma*Ly from
    dx, wrap x on Lx.

    This SEQUENTIAL wrap always returns a valid image and is the globally
    shortest one whenever the true shortest separation is below half the SHORT
    box side. The interaction cutoff is
    ~1.9, so at every box this project runs it is exact by a wide margin.
    """
    Lyy = L if Ly <= 0.0 else Ly
    iy = np.round(dy / Lyy)
    dy -= iy * Lyy
    dx -= iy * gamma * Lyy
    dx -= np.round(dx / L) * L
    return dx, dy


@njit(**_JIT)
def affine_shear(pos, dgamma):
    out = np.empty_like(pos)
    for i in range(pos.shape[0]):
        out[i, 0] = pos[i, 0] + dgamma * pos[i, 1]
        out[i, 1] = pos[i, 1]
    return out


@njit(**_JIT)
def _max_cut(diam):
    return XC * diam.max()


@njit(**_JIT)
def cell_grid(L, r_cut_max, Ly=0.0):
    """(ncx, ncy, cwx, cwy) for a box (L, Ly); ``Ly <= 0`` means Ly = L.

    Each direction is divided independently, so an elongated box gets an
    elongated grid rather than square cells that no longer tile it. At L == Ly
    both directions reduce to the single ``nc = int(L/rcm)``, ``cw = L/nc`` of
    the square kernel, value for value.

    The floor of 3 cells per direction is what makes the +-1 neighbour scan
    complete: with fewer than 3 cells a scan of dc in {-1, 0, 1} would visit the
    same cell twice and double count. At the floor the box is smaller than three
    cutoffs, the +-1 scan covers the whole row, and coverage is still complete.
    """
    Lyy = L if Ly <= 0.0 else Ly
    ncx = int(L / r_cut_max)
    if ncx < 3:
        ncx = 3
    ncy = int(Lyy / r_cut_max)
    if ncy < 3:
        ncy = 3
    return ncx, ncy, L / ncx, Lyy / ncy


@njit(**_JIT)
def build_cell_list(pos, L, gamma, r_cut_max, Ly=0.0):
    """Bin particles into cells of side >= r_cut_max in each direction.

    Cells are built on wrapped, unsheared coordinates; the shear offset is
    handled by the caller widening the x-stripe scanned for y-boundary cells.
    Cell id is ``cy * ncx + cx``, i.e. x is the fast index, which reduces to the
    square ``cy * nc + cx`` when Ly = L.
    """
    Lyy = L if Ly <= 0.0 else Ly
    ncx, ncy, cwx, cwy = cell_grid(L, r_cut_max, Lyy)
    n = pos.shape[0]
    head = np.full(ncx * ncy, -1, dtype=np.int64)
    nxt = np.full(n, -1, dtype=np.int64)
    for i in range(n):
        x = pos[i, 0] % L
        y = pos[i, 1] % Lyy
        cx = int(x / cwx)
        cy = int(y / cwy)
        if cx >= ncx:
            cx = ncx - 1
        if cy >= ncy:
            cy = ncy - 1
        c = cy * ncx + cx
        nxt[i] = head[c]
        head[c] = i
    return head, nxt


@njit(**_JIT)
def build_cell_order(pos, L, r_cut_max, Ly=0.0):
    """Counting sort of the particles into cell order. Returns (start, order).

    Same binning arithmetic, same cell ids and the same grid as
    :func:`build_cell_list` -- expression for expression, so a particle lands in
    the same cell in both -- but the membership is delivered as a permutation
    instead of a linked list. Cell ``c`` owns the slots ``start[c]:start[c+1]``
    of ``order``, and ``order[k]`` is the original index of the particle in slot
    ``k``. ``start`` has ``ncx*ncy + 1`` entries.

    WHY. ``build_cell_list`` hands the traversal a chain, and ``j = nxt[j]``
    then chases arbitrary indices into ``pos``, ``diam`` and ``F``: every step
    is a dependent load of a random cache line, nothing prefetches and nothing
    vectorises. Reordering the particle DATA into this permutation turns the
    inner loop into a contiguous scan of one cell's slice. Cell ids are
    row major (x fastest), so the nine-cell stencil is three contiguous runs
    rather than nine random chains.

    The sort is stable (particles are appended to their cell in increasing
    original index), so ``order`` is a deterministic function of the binning
    alone -- no dependence on traversal history.
    """
    Lyy = L if Ly <= 0.0 else Ly
    ncx, ncy, cwx, cwy = cell_grid(L, r_cut_max, Lyy)
    n = pos.shape[0]
    ncell = ncx * ncy
    cell = np.empty(n, dtype=np.int64)
    start = np.zeros(ncell + 1, dtype=np.int64)
    for i in range(n):
        x = pos[i, 0] % L
        y = pos[i, 1] % Lyy
        cx = int(x / cwx)
        cy = int(y / cwy)
        if cx >= ncx:
            cx = ncx - 1
        if cy >= ncy:
            cy = ncy - 1
        c = cy * ncx + cx
        cell[i] = c
        start[c + 1] += 1
    for c in range(ncell):
        start[c + 1] += start[c]
    fill = start[:ncell].copy()
    order = np.empty(n, dtype=np.int64)
    for i in range(n):
        c = cell[i]
        order[fill[c]] = i
        fill[c] += 1
    return start, order


@njit(**_JIT)
def le_fold(pos, L, gamma, Ly=0.0):
    """Fold positions into the Lees-Edwards primary cell [0,Lx) x [0,Ly).

    This is an exact symmetry of the sheared periodic system: shifting a
    particle down by one box in y must also shift it by -gamma*L in x.

    It is REQUIRED before binning. The binners bin on ``y % L`` while
    ``minimum_image`` decides whether to apply the gamma*L offset from the raw
    dy, and those two criteria agree only when every raw y already lies in
    [0, L). Nothing upstream guarantees that -- FIRE returns free coordinates
    and the AQS driver never folds -- so without this, two particles sitting in
    the SAME wrapped row can still have iy != 0, their true separation carries a
    gamma*L shift, and the +-1 x-cell scan never looks far enough to find them.
    Measured effect: 23 of 697 pairs silently dropped at gamma=0.3, energy
    4.5e6 instead of 5.1e12.

    Rectangular form: one y image is a2 = (gamma*Ly, Ly), so folding y by Ly
    carries gamma*Ly in x; the leftover x is then folded by Lx.
    """
    Lyy = L if Ly <= 0.0 else Ly
    out = np.empty_like(pos)
    for i in range(pos.shape[0]):
        ny = np.floor(pos[i, 1] / Lyy)
        y = pos[i, 1] - ny * Lyy
        x = pos[i, 0] - ny * gamma * Lyy
        x -= np.floor(x / L) * L
        out[i, 0] = x
        out[i, 1] = y
    return out


@njit(**_JIT)
def _pair_loop(pos_raw, diam, L, gamma, want_pairs, out_pairs, Ly=0.0):
    """Fused traversal. Returns (U, F, sigma_xy_sum, virial_sum, npairs).

    ``L`` is Lx; ``Ly <= 0`` means Ly = Lx (square, the legacy call).

    TRAVERSAL ORDER. The particle data is renumbered into cell order
    (:func:`build_cell_order`) before the scan and the forces are permuted back
    at the end, so the inner loop reads a CONTIGUOUS slice of one cell instead
    of chasing ``j = nxt[j]`` through a linked list. Nothing outside this
    function ever sees the renumbering: ``F`` is returned in the caller's
    indexing and ``out_pairs`` carries original indices.

    WHAT THIS CHANGES, EXACTLY. Every per-pair quantity is unchanged bit for
    bit. Reordering can swap which member of a pair plays ``i``, and the pair
    term is invariant under that swap in exact IEEE arithmetic: ``sij`` is
    symmetric (``a + b`` commutes, ``|a - b| = |b - a|``), ``minimum_image`` is
    exactly odd (negation, multiplication by a constant and round-half-even all
    commute with the sign), so ``(dx, dy)`` merely negates, ``r2``, ``r``,
    ``U``, ``dvdr`` and ``fr`` are untouched, and the two force writes exchange
    places while keeping their values. What DOES change is the ORDER in which
    those identical terms are added into ``U``, ``sxy``, ``vir`` and each
    ``F[i]``, so the sums differ in the last bits. The accepted pair SET is
    unchanged: each unordered pair is enumerated exactly twice by the stencil
    (the cell relation it uses is symmetric in the two cells) and ``>`` keeps
    one, for any numbering.
    """
    Lyy = L if Ly <= 0.0 else Ly
    pos = le_fold(pos_raw, L, gamma, Lyy)
    n = pos.shape[0]
    rcm = _max_cut(diam)
    start, order = build_cell_order(pos, L, rcm, Lyy)
    ncell_x, ncell_y, cwx, cwy = cell_grid(L, rcm, Lyy)

    # A y-image shift displaces x by gamma*Ly, and the final dx wrap removes
    # whole multiples of Lx from it. So the x-stripe only has to cover
    # (gamma*Ly) reduced modulo Lx into [-Lx/2, Lx/2]; reducing keeps the
    # scanned stripe narrow and makes the traversal exactly periodic under
    # gamma*Ly -> gamma*Ly + Lx.
    #
    # At Lx == Ly that reduction is gamma -> gamma - round(gamma), and the
    # SQUARE EXPRESSION IS KEPT VERBATIM in that case. The two forms are equal
    # in exact arithmetic but not necessarily to the last bit, and xspan
    # controls which cells are visited in which order, hence the order of the
    # energy summation. Preserving the square expression is what makes the
    # scalar-L path bitwise identical to the pre-rectangular kernel.
    if Lyy == L:
        g_eff = gamma - np.round(gamma)
        xspan = int(np.ceil(abs(g_eff) * L / cwx)) + 1
    else:
        shift = gamma * Lyy
        shift -= np.round(shift / L) * L
        xspan = int(np.ceil(abs(shift) / cwx)) + 1

    # A pair in two y-rows that are adjacent WITHOUT wrapping normally cannot
    # carry a y image (iy != 0 needs |dy| > Ly/2, and the leftover |dy - Ly| is
    # then >= Ly - 2*cwy >= cwy >= r_cut, i.e. out of range). That argument
    # fails only when the y grid was clamped to 3 cells and cwy < r_cut, which
    # in a rectangular box can happen while x still has many cells. There the
    # x-stripe must be widened on unwrapped rows too. The ncell_x > 3 clause
    # excludes the square box, where the +-1 x scan already covers the whole
    # row, so this can never perturb the legacy path.
    y_short = ncell_y < 4 and (Lyy - 2.0 * cwy) < rcm and ncell_x > 3

    U = 0.0
    sxy = 0.0
    vir = 0.0
    npairs = 0

    # Particle data in cell order, with (x, y, diameter) packed into one row:
    # everything the inner test needs about a candidate partner is 24 adjacent
    # bytes, and a cell's members are one run of consecutive cache lines. The
    # force accumulator is kept separate (it is written, not read) and is
    # scattered back to the caller's numbering at the end.
    q = np.empty((n, 3), dtype=np.float64)
    for t in range(n):
        o = order[t]
        q[t, 0] = pos[o, 0]
        q[t, 1] = pos[o, 1]
        q[t, 2] = diam[o]
    qf = np.zeros_like(pos)

    for cy in range(ncell_y):
        for cx in range(ncell_x):
            c_self = cy * ncell_x + cx
            for i in range(start[c_self], start[c_self + 1]):
                xi = q[i, 0]
                yi = q[i, 1]
                di = q[i, 2]
                # Hold this particle's force in registers for the whole
                # stencil; only the partner side has to touch memory.
                fxi = 0.0
                fyi = 0.0
                for dcy in range(-1, 2):
                    ncy = cy + dcy
                    wrapped = False
                    if ncy < 0:
                        ncy += ncell_y
                        wrapped = True
                    elif ncy >= ncell_y:
                        ncy -= ncell_y
                        wrapped = True
                    # Choose an x-cell range that visits each cell EXACTLY once.
                    # A modular stripe wider than the row would revisit cells
                    # and double-count pairs, so fall back to a full-row scan.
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
                        # ``j > i`` as a loop BOUND, not a test. A cell's slots
                        # ascend, so the accepted partners are exactly the tail
                        # of the slice; the half of the stencil that lies below
                        # i is never touched instead of being walked and
                        # rejected. Same predicate, same order, same pairs.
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
                                if want_pairs:
                                    oi = order[i]
                                    oj = order[j]
                                    if oi > oj:
                                        oi, oj = oj, oi
                                    out_pairs[npairs, 0] = oi
                                    out_pairs[npairs, 1] = oj
                                npairs += 1
                qf[i, 0] += fxi
                qf[i, 1] += fyi

    F = np.empty_like(pos)
    for t in range(n):
        o = order[t]
        F[o, 0] = qf[t, 0]
        F[o, 1] = qf[t, 1]
    return U, F, sxy, vir, npairs


@njit(**_JIT)
def energy_forces_stress(pos, diam, L, gamma, Ly=0.0):
    """Energy, forces, sigma_xy and pressure. ``Ly <= 0`` means Ly = L.

    The area is V = Lx * Ly, so at aspect != 1 both intensive quantities carry
    the rectangular area, not L**2.
    """
    dummy = np.empty((1, 2), dtype=np.int64)
    U, F, sxy, vir, _ = _pair_loop(pos, diam, L, gamma, False, dummy, Ly)
    V = L * (L if Ly <= 0.0 else Ly)
    return U, F, sxy / V, -vir / (2.0 * V)


@njit(**_JIT)
def energy(pos, diam, L, gamma, Ly=0.0):
    dummy = np.empty((1, 2), dtype=np.int64)
    U, _, _, _, _ = _pair_loop(pos, diam, L, gamma, False, dummy, Ly)
    return U


@njit(**_JIT)
def forces(pos, diam, L, gamma, Ly=0.0):
    dummy = np.empty((1, 2), dtype=np.int64)
    _, F, _, _, _ = _pair_loop(pos, diam, L, gamma, False, dummy, Ly)
    return F


def neighbor_pairs(pos, diam, L, gamma, Ly=0.0):
    """Two-pass count-then-fill. Returns int64 array of shape (M, 2)."""
    pos = np.ascontiguousarray(pos, dtype=np.float64)
    diam = np.ascontiguousarray(diam, dtype=np.float64)
    dummy = np.empty((1, 2), dtype=np.int64)
    *_, m = _pair_loop(pos, diam, float(L), float(gamma), False, dummy, float(Ly))
    out = np.empty((max(m, 1), 2), dtype=np.int64)
    *_, m2 = _pair_loop(pos, diam, float(L), float(gamma), True, out, float(Ly))
    assert m == m2
    return out[:m]
