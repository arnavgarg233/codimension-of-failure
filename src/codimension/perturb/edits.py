"""Local NumPy perturbation operators for two-dimensional configurations.

Every displacement operator works from a copy of the supplied positions and
leaves particles outside its affected set bitwise unchanged.  Random draws
come from a local ``numpy.random.Generator`` seeded by the caller, so repeated
calls with the same inputs and seed are deterministic.  The provenance
dictionary is deliberately target-agnostic: it records what was applied, not
an energy or a later dynamical response.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

from codimension.engine.kernels import minimum_image


R_PERT_DEFAULT = 2.5
_SEED_MODULUS = 2**63 - 1


@dataclass(frozen=True)
class PerturbationProvenance:
    """Immutable record for one local edit.

    The canonical public fields are exactly the fields emitted by
    :meth:`to_dict`.  ``delta``, ``site``, and ``n_perturbed`` properties keep
    the source module's record terminology available to direct callers.
    """

    operator: str
    center: tuple[float, float]
    amplitude: float
    rms_displacement: float
    com_shift: float
    seed: int | None
    n_affected: int
    r_pert: float | None = None
    strain_tensor: tuple[tuple[float, float], ...] | None = None

    @property
    def delta(self) -> float:
        return self.amplitude

    @property
    def site(self) -> tuple[float, float]:
        return self.center

    @property
    def n_perturbed(self) -> int:
        return self.n_affected

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "operator": self.operator,
            "center": list(self.center),
            "amplitude": self.amplitude,
            "rms_displacement": self.rms_displacement,
            "com_shift": self.com_shift,
            "seed": self.seed,
            "n_affected": self.n_affected,
        }
        if self.r_pert is not None:
            payload["r_pert"] = self.r_pert
        if self.strain_tensor is not None:
            payload["strain_tensor"] = [list(row) for row in self.strain_tensor]
        return payload


def _validate_length(L: float) -> float:
    length = float(L)
    if not math.isfinite(length) or length <= 0.0:
        raise ValueError("L must be a positive finite scalar")
    return length


def _validate_positions(pos: Any, L: float) -> tuple[np.ndarray, float]:
    positions = np.asarray(pos, dtype=np.float64)
    length = _validate_length(L)
    if positions.ndim != 2 or positions.shape[1:] != (2,) or positions.shape[0] == 0:
        raise ValueError("pos must have shape (N, 2) with N > 0")
    if not np.all(np.isfinite(positions)):
        raise ValueError("pos must contain only finite values")
    return positions, length


def _validate_center(center: Sequence[float]) -> np.ndarray:
    result = np.asarray(center, dtype=np.float64).reshape(-1)
    if result.shape != (2,) or not np.all(np.isfinite(result)):
        raise ValueError("center must be a finite length-2 coordinate")
    return result


def _validate_delta(delta: float) -> float:
    amplitude = float(delta)
    if not math.isfinite(amplitude) or amplitude < 0.0:
        raise ValueError("delta must be finite and nonnegative")
    return amplitude


def _validate_radius(r_pert: float) -> float:
    radius = float(r_pert)
    if not math.isfinite(radius) or radius <= 0.0:
        raise ValueError("r_pert must be positive and finite")
    return radius


def _seeded_rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(int(seed) % _SEED_MODULUS)


def _relative_positions(
    positions: np.ndarray, center: np.ndarray, length: float, gamma: float
) -> np.ndarray:
    dx, dy = minimum_image(
        positions[:, 0] - center[0], positions[:, 1] - center[1], length, float(gamma)
    )
    return np.column_stack((dx, dy))


def _apply_displacement(
    positions: np.ndarray, displacement: np.ndarray, mask: np.ndarray, length: float
) -> np.ndarray:
    result = positions.copy()
    if np.any(mask):
        result[mask] = np.mod(positions[mask] + displacement[mask], length)
    return result


def _rms_displacement(displacement: np.ndarray, mask: np.ndarray) -> float:
    if not np.any(mask):
        return 0.0
    selected = displacement[mask]
    return float(np.sqrt(np.mean(np.sum(selected * selected, axis=1))))


def _com_shift(displacement: np.ndarray, mask: np.ndarray) -> float:
    if not np.any(mask):
        return 0.0
    return float(np.linalg.norm(displacement[mask].mean(axis=0)))


def _provenance(
    *,
    operator: str,
    center: np.ndarray,
    amplitude: float,
    displacement: np.ndarray,
    mask: np.ndarray,
    seed: int | None,
    r_pert: float | None = None,
    strain_tensor: np.ndarray | None = None,
) -> dict[str, Any]:
    tensor = None
    if strain_tensor is not None:
        tensor = tuple(tuple(float(value) for value in row) for row in strain_tensor.tolist())
    record = PerturbationProvenance(
        operator=operator,
        center=tuple(float(value) for value in center),
        amplitude=float(amplitude),
        rms_displacement=_rms_displacement(displacement, mask),
        com_shift=_com_shift(displacement, mask),
        seed=None if seed is None else int(seed),
        n_affected=int(np.count_nonzero(mask)),
        r_pert=None if r_pert is None else float(r_pert),
        strain_tensor=tensor,
    )
    return record.to_dict()


def o_kick(
    pos: Any,
    center: Sequence[float],
    delta: float,
    L: float,
    seed: int,
    *,
    gamma: float = 0.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Displace the particle nearest ``center`` by a seeded random 2D vector."""

    positions, length = _validate_positions(pos, L)
    site = _validate_center(center)
    amplitude = _validate_delta(delta)
    shear = float(gamma)
    if not math.isfinite(shear):
        raise ValueError("gamma must be finite")

    relative = _relative_positions(positions, site, length, shear)
    index = int(np.argmin(np.linalg.norm(relative, axis=1)))
    displacement = np.zeros_like(positions)
    raw = _seeded_rng(seed).normal(size=2)
    norm = float(np.linalg.norm(raw))
    while norm == 0.0:
        raw = _seeded_rng(int(seed) + 1).normal(size=2)
        norm = float(np.linalg.norm(raw))
    displacement[index] = amplitude * raw / norm
    mask = np.zeros(len(positions), dtype=bool)
    mask[index] = True

    result = _apply_displacement(positions, displacement, mask, length)
    provenance = _provenance(
        operator="O_kick",
        center=site,
        amplitude=amplitude,
        displacement=displacement,
        mask=mask,
        seed=seed,
    )
    return result, provenance


def o_shell(
    pos: Any,
    center: Sequence[float],
    delta: float,
    L: float,
    r_pert: float = R_PERT_DEFAULT,
    *,
    seed: int,
    gamma: float = 0.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Gaussian-displace all particles within ``r_pert`` and conserve local COM."""

    positions, length = _validate_positions(pos, L)
    site = _validate_center(center)
    amplitude = _validate_delta(delta)
    radius = _validate_radius(r_pert)
    shear = float(gamma)
    if not math.isfinite(shear):
        raise ValueError("gamma must be finite")

    relative = _relative_positions(positions, site, length, shear)
    mask = np.linalg.norm(relative, axis=1) < radius
    displacement = np.zeros_like(positions)
    count = int(np.count_nonzero(mask))
    if count:
        # In 2D, delta/sqrt(2) gives an uncentred nominal RMS of delta.
        draws = _seeded_rng(seed).normal(
            loc=0.0, scale=amplitude / math.sqrt(2.0), size=(count, 2)
        )
        displacement[mask] = draws - draws.mean(axis=0, keepdims=True)

    result = _apply_displacement(positions, displacement, mask, length)
    provenance = _provenance(
        operator="O_shell",
        center=site,
        amplitude=amplitude,
        displacement=displacement,
        mask=mask,
        seed=seed,
        r_pert=radius,
    )
    return result, provenance


def shear_tensor(dtype: Any = np.float64) -> np.ndarray:
    """Return the canonical traceless symmetric 2D pure-shear tensor."""

    tensor = np.zeros((2, 2), dtype=dtype)
    tensor[0, 1] = 1.0
    tensor[1, 0] = 1.0
    return tensor


def dilation_tensor(dtype: Any = np.float64) -> np.ndarray:
    """Return the 2D isotropic dilation tensor."""

    return np.eye(2, dtype=dtype)


def o_strain(
    pos: Any,
    center: Sequence[float],
    delta: float,
    L: float,
    r_pert: float = R_PERT_DEFAULT,
    *,
    strain: Any = None,
    seed: int | None = None,
    gamma: float = 0.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply ``r -> r + delta * E @ (r - center)`` within ``r_pert``.

    The default ``E`` is the canonical 2D pure shear.  ``seed`` is accepted
    for a uniform operator-call interface but is intentionally ignored because
    this operator has no random draw, matching the source design.
    """

    positions, length = _validate_positions(pos, L)
    site = _validate_center(center)
    amplitude = _validate_delta(delta)
    radius = _validate_radius(r_pert)
    shear = float(gamma)
    if not math.isfinite(shear):
        raise ValueError("gamma must be finite")

    matrix = shear_tensor() if strain is None else np.asarray(strain, dtype=np.float64)
    if matrix.shape != (2, 2) or not np.all(np.isfinite(matrix)):
        raise ValueError("strain tensor must have shape (2, 2) and finite values")
    relative = _relative_positions(positions, site, length, shear)
    mask = np.linalg.norm(relative, axis=1) < radius
    displacement = np.zeros_like(positions)
    displacement[mask] = amplitude * (relative[mask] @ matrix.T)

    result = _apply_displacement(positions, displacement, mask, length)
    provenance = _provenance(
        operator="O_strain",
        center=site,
        amplitude=amplitude,
        displacement=displacement,
        mask=mask,
        seed=None,
        r_pert=radius,
        strain_tensor=matrix,
    )
    return result, provenance


def stratified_sites(
    L: float,
    k: int,
    min_sep: float,
    *,
    seed: int,
    max_attempts: int = 10000,
    gamma: float = 0.0,
) -> np.ndarray:
    """Draw ``k`` seeded site centers separated by at least ``min_sep``.

    Candidates are sampled uniformly in the primary square cell and accepted
    greedily using the same minimum-image convention as the edit operators.
    """

    length = _validate_length(L)
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k <= 0:
        raise ValueError("k must be a positive integer")
    separation = float(min_sep)
    if not math.isfinite(separation) or separation < 0.0:
        raise ValueError("min_sep must be finite and nonnegative")
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, (int, np.integer)):
        raise ValueError("max_attempts must be a positive integer")
    if max_attempts <= 0:
        raise ValueError("max_attempts must be a positive integer")
    shear = float(gamma)
    if not math.isfinite(shear):
        raise ValueError("gamma must be finite")

    rng = _seeded_rng(seed)
    accepted = np.empty((int(k), 2), dtype=np.float64)
    n_accepted = 0
    attempts = 0
    while n_accepted < int(k) and attempts < int(max_attempts):
        attempts += 1
        candidate = rng.random(2) * length
        if n_accepted:
            dx, dy = minimum_image(
                candidate[0] - accepted[:n_accepted, 0],
                candidate[1] - accepted[:n_accepted, 1],
                length,
                shear,
            )
            if float(np.hypot(dx, dy).min()) < separation:
                continue
        accepted[n_accepted] = candidate
        n_accepted += 1
    if n_accepted < int(k):
        raise ValueError(
            f"could only place {n_accepted} of {int(k)} sites at min_sep={separation} "
            f"in box {length} within {int(max_attempts)} attempts"
        )
    return accepted


def o_swap_diameters(
    pos: Any,
    diam: Any,
    L: float,
    site_mask: Any,
    seed: int,
    *,
    gamma: float = 0.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Permute diameters inside ``site_mask`` while preserving the global multiset.

    This operator has no positional displacement.  Its first return value is
    therefore the copied, edited diameter array (the state component that
    changes), followed by the same provenance dictionary used by displacement
    operators.  The ``pos`` and ``L`` arguments establish the parent-state
    contract and the masked-site center recorded in provenance.
    """

    positions, length = _validate_positions(pos, L)
    diameters = np.asarray(diam, dtype=np.float64).reshape(-1)
    if diameters.shape != (len(positions),) or not np.all(np.isfinite(diameters)):
        raise ValueError("diam must have shape (N,) and contain only finite values")
    if np.any(diameters <= 0.0):
        raise ValueError("diam must be strictly positive")
    mask = np.asarray(site_mask, dtype=bool).reshape(-1)
    if mask.shape != (len(positions),):
        raise ValueError("site_mask must have shape (N,)")
    shear = float(gamma)
    if not math.isfinite(shear):
        raise ValueError("gamma must be finite")

    indices = np.flatnonzero(mask)
    if len(indices):
        center = positions[indices].mean(axis=0)
    else:
        center = np.zeros(2, dtype=np.float64)
    edited = diameters.copy()
    if len(indices) > 1:
        permutation = _seeded_rng(seed).permutation(len(indices))
        edited[indices] = diameters[indices[permutation]]
    displacement = np.zeros_like(positions)
    provenance = _provenance(
        operator="O_swap_diameters",
        center=center,
        amplitude=0.0,
        displacement=displacement,
        mask=mask,
        seed=seed,
    )
    return edited, provenance


OPERATORS = {
    "O_kick": o_kick,
    "O_shell": o_shell,
    "O_strain": o_strain,
    "O_swap_diameters": o_swap_diameters,
}


__all__ = [
    "OPERATORS",
    "R_PERT_DEFAULT",
    "PerturbationProvenance",
    "dilation_tensor",
    "o_kick",
    "o_shell",
    "o_strain",
    "o_swap_diameters",
    "shear_tensor",
    "stratified_sites",
]
