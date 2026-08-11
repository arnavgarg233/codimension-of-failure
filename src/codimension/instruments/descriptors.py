"""Static, per-particle structural descriptors for the two-dimensional model.

The descriptors depend only on the supplied snapshot ``(pos, diam, L)`` and
the geometric Lees--Edwards shear ``gamma``.  They never inspect a target,
forces, trajectories, or any other dynamical state.  Pair calculations are
performed in bounded row blocks, as in the source implementation, so the
largest temporary feature is a block-by-``N`` pair array rather than a full
feature tensor.

ORIENTATION.  The circular-harmonic block emits ``Re(psi_m)``, ``Im(psi_m)``
and ``|psi_m|`` for every order ``m``, with the phase expressed in the LOADING
frame (:data:`DEFAULT_LOADING_ANGLE`, overridable per call).  Retaining only
the modulus, as this module previously did, makes the whole inventory invariant
under the point group of the square torus and hence identical for all four
members of :data:`codimension.stats.ensemble.ORIENTATIONS` (measured 5.4e-14) -- four
loadings whose failure observables differ macroscopically.  ``|psi_m|`` remains
rotation invariant and ``Re``/``Im`` carry the direction; both properties are
asserted numerically in ``tests/test_descriptors.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Sequence

import numpy as np

from codimension.engine.kernels import minimum_image


ArrayLike = np.ndarray | Sequence[float]
_NEIGHBOR_CUTOFF_RATIO = 1.4
_NONADDITIVITY = 0.2
_BLOCK_SIZE = 256

#: Angle of the loading frame's reference axis, in radians, measured from the
#: laboratory ``+x`` axis. The project's default loading is the ``xy`` simple
#: shear of :data:`codimension.stats.ensemble.ORIENTATIONS` (flow along ``+x``, gradient
#: along ``y``), whose flow direction IS ``+x``; the default is therefore
#: exactly ``0.0`` and the loading-frame phase coincides with the laboratory
#: phase. A caller who prefers to phase-reference the extension axis of that
#: shear passes ``loading_angle = pi / 4`` (see
#: :data:`codimension.instruments.thermal.EXTENSION_AXIS_RADIANS`); that is a global unitary
#: ``exp(-i m pi/4)`` on every ``psi_m`` and changes no modulus.
DEFAULT_LOADING_ANGLE = 0.0


@dataclass(frozen=True)
class DescriptorConfig:
    """Configuration for the 2D radial and circular-harmonic inventory.

    ``radial_edges`` are absolute-distance shell boundaries.  Each shell has
    an unweighted occupancy count and a partner-diameter-weighted occupancy
    sum.  ``m_values`` selects the circular bond-order parameters

        psi_m = mean_j exp(1j * m * (theta_j - loading_angle))

    over the neighbour shell, and each order emits THREE columns --
    ``psi_m_re``, ``psi_m_im`` and ``psi_m`` (the modulus).

    ``loading_angle`` is the direction of the loading frame in radians (see
    :data:`DEFAULT_LOADING_ANGLE`).  Only the phase of ``psi_m`` depends on it;
    the modulus does not, so the default of ``0.0`` reproduces the historical
    ``psi_m`` column bit for bit.

    WHY THE PHASE IS KEPT.  ``|psi_m|`` alone is invariant under every element
    of the point group of the square torus, so a descriptor inventory built
    from moduli is invariant under all four members of
    :data:`codimension.stats.ensemble.ORIENTATIONS` -- the four distinct shear realizations
    of one glass -- to float64 round-off (measured 5.4e-14).  Those four
    loadings produce macroscopically different failure, so a modulus-only
    inventory has exactly zero orientation-resolved predictive power before any
    model is fitted.  The phase, expressed in the loading frame, is the entire
    orientation-carrying content of a circular harmonic.

    WHICH ORDERS SEPARATE WHICH LOADINGS.  ``psi_m -> exp(-i m pi/2) psi_m``
    under the 90-degree rotation ``Tmx``, so an order divisible by 4 is blind
    to it: with ``m_values = (4, 8)`` the inventory would again be identical for
    ``xy`` vs ``Tmx`` and for ``mx`` vs ``T``, phases and all.  The default
    ``m_values`` contains ``6``, which separates all four; dropping it
    re-introduces a two-fold degeneracy and must not be done silently.
    """

    radial_edges: tuple[float, ...] = (
        0.0,
        0.8,
        1.0,
        1.2,
        1.4,
        1.6,
        1.8,
        2.0,
        2.5,
        3.0,
        3.6,
    )
    m_values: tuple[int, ...] = (4, 6, 8)
    loading_angle: float = DEFAULT_LOADING_ANGLE

    def __post_init__(self) -> None:
        edges = tuple(float(value) for value in self.radial_edges)
        orders = tuple(int(value) for value in self.m_values)
        angle = float(self.loading_angle)
        object.__setattr__(self, "radial_edges", edges)
        object.__setattr__(self, "m_values", orders)
        object.__setattr__(self, "loading_angle", angle)

        if len(edges) < 2 or not np.all(np.isfinite(edges)) or edges[0] < 0.0:
            raise ValueError("radial_edges must contain at least two finite, non-negative values")
        if np.any(np.diff(edges) <= 0.0):
            raise ValueError("radial_edges must be strictly increasing")
        if any(order < 0 for order in orders):
            raise ValueError("m_values must contain non-negative integers")
        if len(set(orders)) != len(orders):
            raise ValueError("m_values must be unique")
        if not math.isfinite(angle):
            raise ValueError("loading_angle must be finite")


@dataclass(frozen=True)
class DescriptorResult:
    """Descriptor values together with stable audit-friendly column names."""

    values: np.ndarray
    names: tuple[str, ...]

    @property
    def shape(self) -> tuple[int, int]:
        return self.values.shape  # type: ignore[return-value]

    def __array__(self, dtype: Any = None) -> np.ndarray:
        return np.asarray(self.values, dtype=dtype)


def _as_finite_array(value: Any, *, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    return result


def _validate_inputs(
    pos: ArrayLike, diam: ArrayLike, L: float
) -> tuple[np.ndarray, np.ndarray, float]:
    positions = _as_finite_array(pos, name="pos")
    diameters = _as_finite_array(diam, name="diam").reshape(-1)
    length = float(L)
    if not math.isfinite(length) or length <= 0.0:
        raise ValueError("L must be a positive finite scalar")
    if positions.ndim != 2 or positions.shape[1:] != (2,) or positions.shape[0] == 0:
        raise ValueError("pos must have shape (N, 2) with N > 0")
    if diameters.shape != (positions.shape[0],):
        raise ValueError("diam must have shape (N,)")
    if np.any(diameters <= 0.0):
        raise ValueError("diam must be strictly positive")
    return positions, diameters, length


def mixing_diameters(
    diam_i: ArrayLike, diam_j: ArrayLike, *, nonadditivity: float = _NONADDITIVITY
) -> np.ndarray:
    """Return the engine-compatible non-additive pair diameter.

    The coefficient is fixed at ``0.2`` in :func:`compute_descriptors`; the
    keyword is exposed here for direct audit calculations.
    """

    if not math.isfinite(float(nonadditivity)) or not 0.0 <= nonadditivity < 1.0:
        raise ValueError("nonadditivity must be finite and in [0, 1)")
    first = _as_finite_array(diam_i, name="diam_i")
    second = _as_finite_array(diam_j, name="diam_j")
    return 0.5 * (first + second) * (1.0 - nonadditivity * np.abs(first - second))


def minimum_image_displacements(
    displacements: ArrayLike, L: float, gamma: float = 0.0
) -> np.ndarray:
    """Apply the target kernel's 2D Lees--Edwards minimum image convention."""

    values = _as_finite_array(displacements, name="displacements")
    if values.ndim == 0 or values.shape[-1:] != (2,):
        raise ValueError("displacements must have a final dimension of length 2")
    dx, dy = minimum_image(values[..., 0], values[..., 1], float(L), float(gamma))
    result = np.empty_like(values, dtype=np.float64)
    result[..., 0] = dx
    result[..., 1] = dy
    return result


def _pairwise_block(
    positions: np.ndarray,
    diameters: np.ndarray,
    length: float,
    gamma: float,
    start: int,
    stop: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dx = positions[start:stop, None, 0] - positions[None, :, 0]
    dy = positions[start:stop, None, 1] - positions[None, :, 1]
    dx, dy = minimum_image(dx, dy, length, gamma)
    distance = np.hypot(dx, dy)

    local_rows = np.arange(stop - start)
    distance[local_rows, start + local_rows] = np.inf
    pair_diameters = mixing_diameters(
        diameters[start:stop, None], diameters[None, :], nonadditivity=_NONADDITIVITY
    )
    normalized = distance / pair_diameters
    return distance, pair_diameters, normalized, dx, dy


def _feature_names(config: DescriptorConfig) -> tuple[str, ...]:
    n_shells = len(config.radial_edges) - 1
    names = [f"radial_count_shell_{index}" for index in range(n_shells)]
    names.extend(f"radial_size_weighted_shell_{index}" for index in range(n_shells))
    names.extend(
        (
            "neighbor_count",
            "neighbor_distance_mean",
            "neighbor_distance_std",
            "neighbor_distance_min",
            "neighbor_distance_max",
        )
    )
    for order in config.m_values:
        names.extend((f"psi_{order}_re", f"psi_{order}_im", f"psi_{order}"))
    return tuple(names)


#: Number of emitted columns per circular-harmonic order: ``Re``, ``Im``, ``|.|``.
PSI_COLUMNS_PER_ORDER = 3


def descriptor_names(config: DescriptorConfig | None = None) -> tuple[str, ...]:
    """Return deterministic column names for ``config``."""

    return _feature_names(config or DescriptorConfig())


def _resolve_config(
    config: DescriptorConfig | None, loading_angle: float | None
) -> DescriptorConfig:
    """Return the config actually used, applying a ``loading_angle`` override.

    The angle lives on :class:`DescriptorConfig` so that a frozen inventory
    carries its own frame; the keyword is a convenience for callers that hold a
    config but want one other frame, and it never mutates the config passed in.
    """

    resolved = config or DescriptorConfig()
    if loading_angle is None:
        return resolved
    return replace(resolved, loading_angle=float(loading_angle))


def _circular_harmonics(
    dx: np.ndarray,
    dy: np.ndarray,
    neighbour_mask: np.ndarray,
    m_values: Sequence[int],
    loading_angle: float = DEFAULT_LOADING_ANGLE,
) -> np.ndarray:
    """Complex ``psi_m`` per row, expressed in the loading frame.

    ``psi_m = mean_j exp(1j m (theta_j - loading_angle))``, i.e. the laboratory
    phasor multiplied by ``exp(-1j m loading_angle)``.  Rotating the whole
    configuration by ``a`` at fixed loading sends ``theta_j -> theta_j + a`` and
    therefore ``psi_m -> psi_m exp(1j m a)`` exactly; rotating the loading by
    ``a`` instead sends ``psi_m -> psi_m exp(-1j m a)``.  Both are the defining
    covariance of a circular harmonic and both are tested.
    """

    counts = neighbour_mask.sum(axis=1).astype(np.float64)
    row_indices = np.nonzero(neighbour_mask)[0]
    output = np.zeros((len(neighbour_mask), len(m_values)), dtype=np.complex128)
    if len(row_indices) == 0:
        return output

    theta = np.arctan2(dy, dx)
    selected_theta = theta[neighbour_mask]
    nonempty = counts > 0.0
    angle = float(loading_angle)
    for column, order in enumerate(m_values):
        phases = np.exp(1j * float(order) * selected_theta)
        sums = np.zeros(len(neighbour_mask), dtype=np.complex128)
        np.add.at(sums, row_indices, phases)
        means = np.zeros_like(sums)
        means[nonempty] = sums[nonempty] / counts[nonempty]
        if angle != 0.0:
            means = means * np.exp(-1j * float(order) * angle)
        output[:, column] = means
    return output


def _compute_features(
    positions: np.ndarray, diameters: np.ndarray, length: float, config: DescriptorConfig, gamma: float
) -> np.ndarray:
    n_particles = len(positions)
    n_shells = len(config.radial_edges) - 1
    features = np.zeros((n_particles, len(_feature_names(config))), dtype=np.float64)
    psi_start = 2 * n_shells + 5

    for start in range(0, n_particles, _BLOCK_SIZE):
        stop = min(n_particles, start + _BLOCK_SIZE)
        distance, _, normalized, dx, dy = _pairwise_block(
            positions, diameters, length, gamma, start, stop
        )
        finite_distance = np.isfinite(distance)
        neighbour_mask = finite_distance & (distance > np.finfo(np.float64).tiny)
        neighbour_mask &= normalized < _NEIGHBOR_CUTOFF_RATIO

        for shell_index, (lo, hi) in enumerate(
            zip(config.radial_edges[:-1], config.radial_edges[1:])
        ):
            shell_mask = finite_distance & (distance >= lo) & (distance < hi)
            features[start:stop, shell_index] = shell_mask.sum(axis=1)
            features[start:stop, n_shells + shell_index] = shell_mask @ diameters

        count = neighbour_mask.sum(axis=1).astype(np.float64)
        ratio_values = np.where(neighbour_mask, normalized, 0.0)
        ratio_sum = ratio_values.sum(axis=1)
        mean = np.divide(ratio_sum, count, out=np.zeros_like(ratio_sum), where=count > 0.0)
        variance = np.divide(
            (ratio_values * ratio_values).sum(axis=1),
            count,
            out=np.zeros_like(ratio_sum),
            where=count > 0.0,
        ) - mean * mean
        variance = np.maximum(variance, 0.0)
        minimum = np.min(np.where(neighbour_mask, normalized, np.inf), axis=1)
        maximum = np.max(np.where(neighbour_mask, normalized, -np.inf), axis=1)
        minimum = np.where(count > 0.0, minimum, 0.0)
        maximum = np.where(count > 0.0, maximum, 0.0)
        features[start:stop, 2 * n_shells : 2 * n_shells + 5] = np.column_stack(
            (count, mean, np.sqrt(variance), minimum, maximum)
        )
        if config.m_values:
            psi = _circular_harmonics(
                dx, dy, neighbour_mask, config.m_values, config.loading_angle
            )
            for column in range(len(config.m_values)):
                base = psi_start + PSI_COLUMNS_PER_ORDER * column
                features[start:stop, base] = psi[:, column].real
                features[start:stop, base + 1] = psi[:, column].imag
                features[start:stop, base + 2] = np.abs(psi[:, column])
    return features


def compute_descriptors(
    pos: ArrayLike,
    diam: ArrayLike,
    L: float,
    config: DescriptorConfig | None = None,
    gamma: float = 0.0,
    *,
    loading_angle: float | None = None,
) -> np.ndarray:
    """Compute static per-particle 2D structural descriptors.

    The result is a deterministic float64 matrix of shape ``(N, D)``.  Its
    only inputs are the current positions, diameters, box length, the optional
    Lees--Edwards shear, and the loading-frame angle in which the
    circular-harmonic phases are expressed; in particular, it has no target or
    dynamics dependence.

    ``loading_angle`` overrides ``config.loading_angle`` when given.  It is a
    geometric direction, not a mechanical measurement: it carries no strain,
    stress or outcome, only which way the subsequent loading will push.
    """

    positions, diameters, length = _validate_inputs(pos, diam, L)
    shear = float(gamma)
    if not math.isfinite(shear):
        raise ValueError("gamma must be finite")
    descriptor_config = _resolve_config(config, loading_angle)
    result = _compute_features(positions, diameters, length, descriptor_config, shear)
    return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)


def describe(
    pos: ArrayLike,
    diam: ArrayLike,
    L: float,
    config: DescriptorConfig | None = None,
    gamma: float = 0.0,
    *,
    loading_angle: float | None = None,
) -> DescriptorResult:
    """Return descriptors and their names as a small immutable record."""

    descriptor_config = _resolve_config(config, loading_angle)
    return DescriptorResult(
        values=compute_descriptors(pos, diam, L, descriptor_config, gamma),
        names=descriptor_names(descriptor_config),
    )


def descriptors(
    pos: ArrayLike,
    diam: ArrayLike,
    L: float,
    config: DescriptorConfig | None = None,
    gamma: float = 0.0,
    *,
    loading_angle: float | None = None,
) -> np.ndarray:
    """Compatibility alias for :func:`compute_descriptors`."""

    return compute_descriptors(
        pos, diam, L, config, gamma, loading_angle=loading_angle
    )


def radial_shell_features(
    pos: ArrayLike,
    diam: ArrayLike,
    L: float,
    *,
    radial_edges: Sequence[float],
    gamma: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return unweighted and diameter-weighted radial shell features."""

    config = DescriptorConfig(radial_edges=tuple(radial_edges), m_values=())
    values = compute_descriptors(pos, diam, L, config, gamma)
    n_shells = len(config.radial_edges) - 1
    return values[:, :n_shells], values[:, n_shells : 2 * n_shells]


def _psi_block(config: DescriptorConfig, values: np.ndarray) -> np.ndarray:
    """The ``(N, n_orders, 3)`` ``(Re, Im, |.|)`` block of a descriptor matrix."""

    psi_start = 2 * (len(config.radial_edges) - 1) + 5
    width = PSI_COLUMNS_PER_ORDER * len(config.m_values)
    block = values[:, psi_start : psi_start + width]
    return block.reshape(len(values), len(config.m_values), PSI_COLUMNS_PER_ORDER)


def bond_orientational_order(
    pos: ArrayLike,
    diam: ArrayLike,
    L: float,
    *,
    m_values: Sequence[int] = (4, 6, 8),
    gamma: float = 0.0,
) -> np.ndarray:
    """Return per-particle 2D circular bond-order MODULI ``|psi_m|``.

    Rotation invariant by construction, and therefore blind to the loading
    orientation; use :func:`bond_orientational_phasors` when the direction
    matters.
    """

    config = DescriptorConfig(m_values=tuple(m_values))
    values = compute_descriptors(pos, diam, L, config, gamma)
    return np.ascontiguousarray(_psi_block(config, values)[:, :, 2])


def bond_orientational_phasors(
    pos: ArrayLike,
    diam: ArrayLike,
    L: float,
    *,
    m_values: Sequence[int] = (4, 6, 8),
    gamma: float = 0.0,
    loading_angle: float = DEFAULT_LOADING_ANGLE,
) -> np.ndarray:
    """Return the complex ``psi_m`` per particle, in the loading frame.

    ``psi_m -> psi_m exp(1j m a)`` under a global rotation of the configuration
    by ``a`` at fixed loading, and ``psi_m -> psi_m exp(-1j m a)`` under a
    rotation of the loading at fixed configuration.  ``abs`` of this array is
    exactly :func:`bond_orientational_order`.
    """

    config = DescriptorConfig(
        m_values=tuple(m_values), loading_angle=float(loading_angle)
    )
    values = compute_descriptors(pos, diam, L, config, gamma)
    block = _psi_block(config, values)
    return block[:, :, 0] + 1j * block[:, :, 1]


__all__ = [
    "DEFAULT_LOADING_ANGLE",
    "PSI_COLUMNS_PER_ORDER",
    "DescriptorConfig",
    "DescriptorResult",
    "bond_orientational_order",
    "bond_orientational_phasors",
    "compute_descriptors",
    "describe",
    "descriptor_names",
    "descriptors",
    "minimum_image_displacements",
    "mixing_diameters",
    "radial_shell_features",
]
