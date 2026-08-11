"""Parent-glass preparation: swap MC equilibration then FIRE quench."""

from __future__ import annotations

import math
import pathlib
import time

import numpy as np
import pandas as pd

from codimension.engine.kernels import energy_forces_stress
from codimension.engine.minimize import fire_minimize
from codimension.engine.model import box_length, sample_diameters
from codimension.engine.swapmc import equilibration_report, swap_mc_run


def parent_id(n: int, T_prep: float, seed: int) -> str:
    return f"N{n}_T{T_prep:.4f}_s{seed:06d}"


def initial_config(
    n: int, L: float, seed: int, *, jitter: float = 0.15, Ly: float | None = None
):
    """A jittered lattice without the deep overlaps of a uniform-random start."""
    if Ly is None or float(Ly) == float(L):
        side = int(np.ceil(np.sqrt(n)))
        a = L / side
        gx, gy = np.meshgrid(np.arange(side), np.arange(side), indexing="ij")
        lattice = np.column_stack([gx.ravel(), gy.ravel()])[:n].astype(np.float64) * a
        rng = np.random.default_rng(seed)
        pos = (lattice + jitter * a * rng.standard_normal((n, 2))) % L
        return np.ascontiguousarray(pos)

    Lx, Lyy = float(L), float(Ly)
    if not (np.isfinite(Lx) and np.isfinite(Lyy) and Lx > 0.0 and Lyy > 0.0):
        raise ValueError(f"box lengths must be positive and finite, got {Lx}, {Lyy}")
    nx = max(1, int(round(np.sqrt(n * Lx / Lyy))))
    ny = int(np.ceil(n / nx))
    ax, ay = Lx / nx, Lyy / ny
    gx, gy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    lattice = np.column_stack([gx.ravel() * ax, gy.ravel() * ay])[:n]
    rng = np.random.default_rng(seed)
    scale = np.array([ax, ay], dtype=np.float64)
    pos = (lattice + jitter * scale * rng.standard_normal((n, 2))) % [Lx, Lyy]
    return np.ascontiguousarray(pos)


def prepare_parent(
    n: int,
    T_prep: float,
    seed: int,
    *,
    rho: float = 1.0,
    aspect: float = 1.0,
    n_sweeps_equil: int,
    n_sweeps_prod: int,
    swap_prob: float = 0.2,
    swap_dmax: float = 0.2,
    out_dir: str | pathlib.Path | None = None,
) -> dict:
    t0 = time.perf_counter()
    aspect = float(aspect)
    if not np.isfinite(aspect) or aspect <= 0.0:
        raise ValueError(f"aspect Ly/Lx must be positive and finite, got {aspect}")
    rectangular = aspect != 1.0
    if rectangular:
        area = float(n) / float(rho)
        L = math.sqrt(area / aspect)
        Ly = aspect * L
        pos = initial_config(n, L, seed, Ly=Ly)
    else:
        L = box_length(n, rho)
        Ly = L
        pos = initial_config(n, L, seed)
    diam = sample_diameters(n, seed=seed)

    if rectangular:
        equil = swap_mc_run(
            pos,
            diam,
            L,
            T_prep,
            n_sweeps=n_sweeps_equil,
            swap_prob=swap_prob,
            swap_dmax=swap_dmax,
            seed=seed,
            Ly=Ly,
        )
    else:
        equil = swap_mc_run(
            pos,
            diam,
            L,
            T_prep,
            n_sweeps=n_sweeps_equil,
            swap_prob=swap_prob,
            swap_dmax=swap_dmax,
            seed=seed,
        )
    if rectangular:
        prod = swap_mc_run(
            equil["pos"],
            equil["diam"],
            L,
            T_prep,
            n_sweeps=n_sweeps_prod,
            swap_prob=swap_prob,
            swap_dmax=swap_dmax,
            seed=seed + 10_000_000,
            Ly=Ly,
        )
    else:
        prod = swap_mc_run(
            equil["pos"],
            equil["diam"],
            L,
            T_prep,
            n_sweeps=n_sweeps_prod,
            swap_prob=swap_prob,
            swap_dmax=swap_dmax,
            seed=seed + 10_000_000,
        )
    rep = equilibration_report(prod["energy_trace"])

    if rectangular:
        inherent, info = fire_minimize(
            prod["pos"], prod["diam"], L, 0.0, ftol=1e-10, Ly=Ly
        )
        U, _, _, P = energy_forces_stress(inherent, prod["diam"], L, 0.0, Ly)
    else:
        inherent, info = fire_minimize(prod["pos"], prod["diam"], L, 0.0, ftol=1e-10)
        U, _, _, P = energy_forces_stress(inherent, prod["diam"], L, 0.0)

    rec = {
        "parent_id": parent_id(n, T_prep, seed),
        "n": int(n),
        "T_prep": float(T_prep),
        "seed": int(seed),
        "L": float(L),
        "Ly": float(Ly),
        "aspect": aspect,
        "aspect_Ly_over_Lx": aspect,
        "ratio_Lx_over_Ly": 1.0 / aspect,
        "u_liquid": float(prod["energy_trace"][-1]),
        "u_inherent": float(U / n),
        "pressure": float(P),
        "shear_modulus": float("nan"),
        "accept_swap": float(prod["accept_swap"]),
        "accept_trans": float(prod["accept_trans"]),
        "swap_eligible_frac": float(prod["swap_eligible_frac"]),
        "drift_z": float(rep["drift_z"]),
        "drift_frac": float(rep["drift_frac"]),
        "total_relaxation": float(rep["total_relaxation"]),
        "tail_sd": float(rep["tail_sd"]),
        "equilibrated": bool(rep["equilibrated"]),
        "fmax": float(info["fmax"]),
        "minimize_steps": int(info["steps"]),
        "n_sweeps_equil": int(n_sweeps_equil),
        "n_sweeps_prod": int(n_sweeps_prod),
        "pos": inherent,
        "diam": prod["diam"],
        "wall_seconds": float(time.perf_counter() - t0),
    }
    if out_dir is not None:
        d = pathlib.Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        if rectangular:
            np.savez_compressed(
                d / f"{rec['parent_id']}.npz",
                pos=inherent,
                diam=prod["diam"],
                L=L,
                Ly=Ly,
                aspect_Ly_over_Lx=aspect,
                ratio_Lx_over_Ly=1.0 / aspect,
                T_prep=T_prep,
                seed=seed,
                u_inherent=rec["u_inherent"],
            )
        else:
            np.savez_compressed(
                d / f"{rec['parent_id']}.npz",
                pos=inherent,
                diam=prod["diam"],
                L=L,
                T_prep=T_prep,
                seed=seed,
                u_inherent=rec["u_inherent"],
            )
    return rec


def preparation_qc(rows: pd.DataFrame) -> dict:
    """Duplicate detection, equilibration and minimization failure counts."""
    n_dup = 0
    for _, grp in rows.groupby("T_prep"):
        u = np.round(grp["u_inherent"].to_numpy(dtype=float), 7)
        n_dup += len(u) - len(np.unique(u))
    n_bad_eq = int((~rows["equilibrated"].astype(bool)).sum())
    n_bad_min = int((rows["fmax"].to_numpy(dtype=float) > 1e-9).sum())
    return {
        "n_parents": int(len(rows)),
        "n_duplicate_energy": int(n_dup),
        "n_not_equilibrated": n_bad_eq,
        "n_minimize_failed": n_bad_min,
        "ok": bool(n_dup == 0 and n_bad_eq == 0 and n_bad_min == 0),
    }
