"""Harmonic caging / directional-softness tensor of an undeformed glass.

WHAT THIS MODULE COMPUTES
=========================
For an inherent structure ``(pos, diam, L)`` of the 2D Ninarello--Berthier--
Coslovich model, it builds the exact ``2N x 2N`` Hessian of the pair potential
at zero strain and returns, per particle, the ``2 x 2`` diagonal block of the
Moore--Penrose pseudo-inverse with the two uniform-translation zero modes
projected out::

    Pi_i^{ab} = k_B T [H^+]_{(ia)(ib)},    H = d2U/dr dr at the inherent
                                           structure, gamma = 0

``Pi_i`` is the harmonic (beta-plateau, Debye--Waller) cage tensor: in the
harmonic approximation the thermal cage fluctuation of particle ``i`` obeys
``<u_i^a u_i^b> = k_B T [H^+]_{(ia)(ib)}`` exactly, by equipartition, for
Newtonian, Langevin or Monte Carlo dynamics alike. The Hessian route is
therefore the *noise-free limit* of the plateau-time isoconfigurational
propensity, not an analogy to it.

Three derived labels come out of the one computation:

* ``propensity_trace``      -- ``tr Pi_i``: the orientation-blind scalar
  caging softness (Richard et al., Phys Rev Materials 4, 113609 (2020) is the
  scalar precedent).
* ``propensity_extension`` / ``propensity_compression`` -- ``n . Pi_i . n``
  along the two principal axes of simple shear (``+45 deg`` and ``-45 deg``).
* ``propensity_xy``         -- ``Pi_i^{xy}``: the only component that
  distinguishes ``+xy`` from ``-xy`` loading, since the two extension axes are
  orthogonal and the projections differ by exactly ``2 Pi_i^{xy}``.
  The anisotropic precedent is Schwartzman-Nowik, Lerner & Bouchbinder,
  Phys Rev E 99, 060601(R) (2019).

NAMING (deliberate, and not negotiable)
---------------------------------------
This is **not** isoconfigurational propensity and must never be reported as
such. Measured against true alpha-regime propensity in the only preparation
arm where ``tau_alpha`` is reachable, the rank correlation is 0.34 at
``tau_alpha`` (0.39 disattenuated), below the project's declared 0.6
substitution threshold. It is a *harmonic caging / directional-softness
tensor*: a beta-plateau object.

WHY IT IS LEAKAGE-SAFE
======================
The label is a function of the undeformed configuration and the frozen pair
potential, and of nothing else. Structurally:

1. The label API accepts exactly ``(pos, diam, L)`` plus a configuration
   dataclass of *definition* parameters. There is no argument through which a
   strain, a stress, a modulus, a yield quantity, a trajectory, a failure
   phenotype or any fitted target could enter, and no such argument can be
   added later: :func:`assert_leakage_safe` audits the signatures of every
   label entry point and is executed at import time, so introducing a
   ``gamma=``/``stress=``/``target=`` parameter breaks the import.
2. The strain is not a parameter at all. It is the module constant
   :data:`UNDEFORMED_GAMMA` ``= 0.0``, asserted at import. The Hessian is
   always assembled on the undeformed torus.
3. The only repository modules imported are the frozen potential
   (:mod:`codimension.engine.model`), its pair kernels (:mod:`codimension.engine.kernels`) and the
   thermal Monte Carlo sampler used *solely* by the signal-to-noise
   diagnostic (:mod:`codimension.engine.swapmc`). Nothing from ``shear``, ``mechanical``,
   ``phenotype``, ``composite``, ``placement`` or ``fatigue`` is reachable
   from here.
4. Internal use of the potential's own gradient (:func:`codimension.engine.kernels.forces`)
   is a *validation* of being at a minimum, not an input: it is recorded in
   the metadata and never enters the label value.

The honest caveat a referee will raise -- "the Hessian is linear elasticity,
therefore mechanical information" -- is answered by what is absent rather than
by argument: no deformation, no trajectory, no yield event and no failure
outcome is used. It nevertheless *is* the microscopic origin of the shear
modulus, which is a frozen baseline covariate, so any use of this label must
report its increment over ``G`` explicitly.

SIGNAL TO NOISE
===============
The label itself is deterministic: no seeds, no ensemble, no convergence
parameter, so a split-half over repeated evaluations is 1 by construction and
says nothing. The meaningful diagnostic, provided by
:func:`split_half_reliability`, is the split-half reliability of the
*empirical* quantity this label is the noise-free limit of: independent
translation-only Monte Carlo probes launched from the same inherent structure,
split into two disjoint seed batches, per-particle rank correlation between
the halves. That number, together with the correlation between the label and
the full Monte Carlo ensemble, must be reported alongside any use of the
label. When the second exceeds the first, the deterministic label agrees with
the thermal ensemble better than two independent thermal ensembles agree with
each other, and estimating it by sampling is strictly worse than computing it.

VALIDATION
==========
:func:`validate_hessian` checks the assembled Hessian against results known
independently of this implementation:

* central finite differences of :func:`codimension.engine.kernels.forces`, an independently
  written force kernel: ``H u == -(F(x + eps u) - F(x - eps u)) / (2 eps)``;
* the acoustic / Goldstone sum rule ``H t = 0`` for both uniform translations,
  hence exactly two null modes and no negative eigenvalues at a minimum;
* the trace sum rule ``sum_i tr Pi_i == k_B T sum_{k not null} 1 / w_k``.

The test-suite adds the closed-form two-particle Hessian of this potential and
the equipartition check against an independent Monte Carlo realization.

SIZE INTENSIVITY
================
``tr Pi`` is *not* size-intensive in 2D: its mean grows like the Mermin--Wagner
logarithm of the Debye--Waller factor (measured 0.0535 -> 0.0830 -> 0.1501 for
N = 256 -> 1024 -> 4096). Within a fixed-N campaign this is harmless; across a
finite-size or dimensional transfer it is not, and any renormalisation is a
definition change that must be declared before the transfer test.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any, Callable, Iterable

import numpy as np
from scipy.stats import spearmanr

from codimension.engine.kernels import forces, minimum_image, neighbor_pairs
from codimension.engine.model import C0, C2, C4, NONADDITIVITY, XC
from codimension.engine.swapmc import swap_mc_run

__all__ = [
    "EXTENSION_AXIS_RADIANS",
    "COMPRESSION_AXIS_RADIANS",
    "LABEL_COMPONENTS",
    "LABEL_DEFINITION",
    "UNDEFORMED_GAMMA",
    "LeakageError",
    "NotAnInherentStructure",
    "ProbeConfig",
    "PropensityConfig",
    "assert_leakage_safe",
    "build_hessian",
    "disattenuate",
    "harmonic_propensity_tensor",
    "label_definition_hash",
    "project_propensity",
    "propensity_anisotropy",
    "propensity_director",
    "propensity_trace",
    "spearman_brown",
    "split_half_reliability",
    "split_half_spearman",
    "thermal_labels",
    "validate_hessian",
]


# ---------------------------------------------------------------------------
# Frozen definition constants
# ---------------------------------------------------------------------------

LABEL_DEFINITION = "harmonic_propensity_tensor.v1"

#: The strain at which the label is defined. It is a constant, not an
#: argument: the label is a property of the UNDEFORMED inherent structure.
UNDEFORMED_GAMMA = 0.0

#: Principal axes of simple shear ``gamma`` in the xy plane. The symmetric
#: part of the deformation gradient is ``[[0, g/2], [g/2, 0]]``, whose
#: eigenvectors are at +-45 degrees; ``+45 deg`` extends for ``gamma > 0``.
EXTENSION_AXIS_RADIANS = 0.25 * math.pi
COMPRESSION_AXIS_RADIANS = -0.25 * math.pi

LABEL_COMPONENTS = (
    "propensity_trace",
    "propensity_extension",
    "propensity_compression",
    "propensity_xy",
    "propensity_anisotropy",
    "propensity_director",
)

REFERENCES = (
    "Schwartzman-Nowik, Lerner & Bouchbinder, Phys Rev E 99, 060601(R) (2019)",
    "Richard et al., Phys Rev Materials 4, 113609 (2020)",
)


class LeakageError(AssertionError):
    """Raised when a label entry point could accept a non-structural input."""


class NotAnInherentStructure(ValueError):
    """Raised when the supplied configuration is not a mechanical minimum."""


# ---------------------------------------------------------------------------
# Structural leakage guard
# ---------------------------------------------------------------------------

#: The complete vocabulary a label entry point is permitted to accept. Any
#: other parameter name is refused, so the guard is a whitelist and cannot be
#: defeated by a synonym the blacklist below happens not to list.
ALLOWED_LABEL_PARAMETERS = frozenset({"pos", "diam", "L", "config"})

#: Kept in addition to the whitelist so that failure messages name the reason,
#: and so the blacklist is itself testable.
FORBIDDEN_PARAMETER_TOKENS = (
    "gamma",
    "strain",
    "shear",
    "stress",
    "sigma_xy",
    "modulus",
    "elastic",
    "yield",
    "plastic",
    "d2min",
    "nonaffine",
    "aqs",
    "band",
    "drop",
    "loc_frac",
    "brittle",
    "ductile",
    "failure",
    "phenotype",
    "outcome",
    "target",
    "response",
    "trajectory",
    "deform",
    "load",
)


def _audit_signature(func: Callable[..., Any]) -> dict:
    """Return the leakage audit of one callable, raising on any violation."""
    signature = inspect.signature(func)
    names = tuple(signature.parameters)
    for name in names:
        lowered = name.lower()
        offending = [token for token in FORBIDDEN_PARAMETER_TOKENS if token in lowered]
        if offending:
            raise LeakageError(
                f"{func.__qualname__} accepts parameter {name!r}, which names a "
                f"mechanical / failure quantity ({', '.join(offending)}). The "
                "harmonic caging label is defined on the undeformed structure "
                "alone and must not be able to receive one."
            )
        if name not in ALLOWED_LABEL_PARAMETERS:
            raise LeakageError(
                f"{func.__qualname__} accepts parameter {name!r}, which is not "
                f"one of the permitted structural inputs "
                f"{sorted(ALLOWED_LABEL_PARAMETERS)}. Widening the label's "
                "input surface requires re-freezing the label definition."
            )
        parameter = signature.parameters[name]
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            raise LeakageError(
                f"{func.__qualname__} accepts {parameter} -- a variadic "
                "parameter defeats the structural guarantee because anything "
                "at all can be passed through it."
            )
    return {"function": func.__qualname__, "parameters": names}


def assert_leakage_safe(functions: Iterable[Callable[..., Any]] | None = None) -> dict:
    """Audit that no label entry point can receive a non-structural input.

    Raises :class:`LeakageError` on the first violation. Executed at import
    time over :data:`LABEL_ENTRY_POINTS`, so a future edit that adds a strain,
    stress, modulus or target argument to the label path fails the import
    rather than silently producing a contaminated field.
    """
    audited = tuple(functions) if functions is not None else LABEL_ENTRY_POINTS
    report = [_audit_signature(func) for func in audited]
    if UNDEFORMED_GAMMA != 0.0:
        raise LeakageError("UNDEFORMED_GAMMA must be exactly 0.0")
    return {
        "leakage_safe": True,
        "undeformed_gamma": float(UNDEFORMED_GAMMA),
        "allowed_parameters": sorted(ALLOWED_LABEL_PARAMETERS),
        "audited": tuple(report),
    }


# ---------------------------------------------------------------------------
# Definition parameters
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PropensityConfig:
    """Every parameter that defines the label value. Frozen once adopted.

    ``kT``
        Temperature prefactor. The label is ``k_B T [H^+]_ii``; the default
        ``1.0`` reports it per ``k_B T``, i.e. as the pure inverse-stiffness
        tensor. It rescales the label uniformly and changes no rank.
    ``n_translation_modes``
        Dimension of the uniform-translation null space, ``2`` in 2D. Those
        modes are exact zero modes of ``H`` and carry no cage information;
        leaving them in makes the pseudo-inverse divergent.
    ``null_rel_tol``
        Relative tolerance, in units of the largest eigenvalue, for calling an
        eigenvalue null or negative.
    ``translation_capture_min``
        The two identified null modes must span the uniform translations to at
        least this fraction. It guards against silently deleting a genuinely
        soft physical mode instead of a Goldstone mode.
    ``max_residual_force``
        Largest permitted ``|F|_inf`` at the supplied configuration. ``None``
        disables the check. The label is only defined at an inherent
        structure; at a saddle the pseudo-inverse is meaningless.
    """

    kT: float = 1.0
    n_translation_modes: int = 2
    null_rel_tol: float = 1e-9
    translation_capture_min: float = 0.999
    max_residual_force: float | None = 1e-6

    def __post_init__(self) -> None:
        if not math.isfinite(self.kT) or self.kT <= 0.0:
            raise ValueError("kT must be positive and finite")
        if self.n_translation_modes != 2:
            raise ValueError("n_translation_modes is 2 in two dimensions")
        if not 0.0 < self.null_rel_tol < 1e-3:
            raise ValueError("null_rel_tol must lie in (0, 1e-3)")
        if not 0.0 < self.translation_capture_min <= 1.0:
            raise ValueError("translation_capture_min must lie in (0, 1]")
        if self.max_residual_force is not None and (
            not math.isfinite(self.max_residual_force) or self.max_residual_force <= 0.0
        ):
            raise ValueError("max_residual_force must be positive, finite or None")


@dataclass(frozen=True)
class ProbeConfig:
    """Parameters of the Monte Carlo probe used by the S/N diagnostic only.

    The probe never touches the label value. ``swap_prob`` is not a field: it
    is pinned to zero, because a diameter swap would change the structure the
    label is a property of.

    ``kT_probe`` defaults to half the deepest preparation temperature on the
    project's annealing ladder, so that a single fixed probe temperature is
    used at every anneal depth. Letting the probe temperature track the
    preparation temperature reintroduces exactly the confound the label exists
    to avoid.
    """

    kT_probe: float = 0.035
    n_replicas: int = 32
    n_sweeps: int = 4000
    sample_every: int = 50
    disp_max: float = 0.115
    seed: int = 0

    def __post_init__(self) -> None:
        if not math.isfinite(self.kT_probe) or self.kT_probe <= 0.0:
            raise ValueError("kT_probe must be positive and finite")
        if self.n_replicas < 4 or self.n_replicas % 2 != 0:
            raise ValueError("n_replicas must be an even integer >= 4")
        if self.n_sweeps < 1:
            raise ValueError("n_sweeps must be >= 1")
        if self.sample_every < 1 or self.sample_every > self.n_sweeps:
            raise ValueError("sample_every must lie in [1, n_sweeps]")
        if not math.isfinite(self.disp_max) or self.disp_max <= 0.0:
            raise ValueError("disp_max must be positive and finite")
        if int(self.seed) != self.seed or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")


def label_definition_hash(config: PropensityConfig | None = None) -> str:
    """SHA-256 over everything that fixes the label, excluding the glass.

    Stable across configurations, so it identifies the frozen *definition*.
    """
    config = config or PropensityConfig()
    payload = {
        "definition": LABEL_DEFINITION,
        "gamma": float(UNDEFORMED_GAMMA),
        "components": list(LABEL_COMPONENTS),
        "extension_axis_radians": EXTENSION_AXIS_RADIANS,
        "compression_axis_radians": COMPRESSION_AXIS_RADIANS,
        "potential": {
            "xc": XC,
            "nonadditivity": NONADDITIVITY,
            "c0": C0,
            "c2": C2,
            "c4": C4,
        },
        "config": asdict(config),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _config_hash(pos: np.ndarray, diam: np.ndarray, L: float) -> str:
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(pos, dtype=np.float64).tobytes())
    digest.update(np.ascontiguousarray(diam, dtype=np.float64).tobytes())
    digest.update(np.float64(L).tobytes())
    return digest.hexdigest()


def _validate_configuration(
    pos: Any, diam: Any, L: Any
) -> tuple[np.ndarray, np.ndarray, float]:
    positions = np.ascontiguousarray(pos, dtype=np.float64)
    diameters = np.ascontiguousarray(diam, dtype=np.float64).reshape(-1)
    length = float(L)
    if positions.ndim != 2 or positions.shape[1] != 2 or positions.shape[0] == 0:
        raise ValueError("pos must have shape (N, 2) with N > 0")
    if diameters.shape != (positions.shape[0],):
        raise ValueError("diam must have shape (N,) matching pos")
    if not np.all(np.isfinite(positions)) or not np.all(np.isfinite(diameters)):
        raise ValueError("pos and diam must be finite")
    if np.any(diameters <= 0.0):
        raise ValueError("diam must be strictly positive")
    if not math.isfinite(length) or length <= 0.0:
        raise ValueError("L must be positive and finite")
    return positions, diameters, length


# ---------------------------------------------------------------------------
# Hessian
# ---------------------------------------------------------------------------


def _pair_sigma(si: np.ndarray, sj: np.ndarray) -> np.ndarray:
    return 0.5 * (si + sj) * (1.0 - NONADDITIVITY * np.abs(si - sj))


def build_hessian(pos, diam, L) -> np.ndarray:
    """Dense ``2N x 2N`` Hessian ``d2U / dr_ia dr_jb`` at zero strain.

    Degrees of freedom are ordered ``(x_0, y_0, x_1, y_1, ...)``.

    For a central pair potential the per-pair stiffness is

        k_ab = v''(r) n_a n_b + (v'(r) / r) (delta_ab - n_a n_b)

    with ``n = r_ij / r``, entering as ``H_ii += k``, ``H_jj += k``,
    ``H_ij -= k``, ``H_ji -= k``. Only the undeformed torus is ever used; the
    strain is the module constant :data:`UNDEFORMED_GAMMA`.
    """
    positions, diameters, length = _validate_configuration(pos, diam, L)
    n = len(positions)
    pairs = neighbor_pairs(positions, diameters, length, UNDEFORMED_GAMMA)
    hessian = np.zeros((2 * n, 2 * n), dtype=np.float64)
    if len(pairs) == 0:
        return hessian

    i, j = pairs[:, 0], pairs[:, 1]
    dx, dy = minimum_image(
        positions[i, 0] - positions[j, 0],
        positions[i, 1] - positions[j, 1],
        length,
        UNDEFORMED_GAMMA,
    )
    r = np.hypot(dx, dy)
    sigma = _pair_sigma(diameters[i], diameters[j])
    x = r / sigma
    dv_dx = -12.0 * x**-13 + 2.0 * C2 * x + 4.0 * C4 * x**3
    d2v_dx2 = 156.0 * x**-14 + 2.0 * C2 + 12.0 * C4 * x**2
    v_prime = dv_dx / sigma
    v_second = d2v_dx2 / (sigma * sigma)

    nx, ny = dx / r, dy / r
    transverse = v_prime / r
    kxx = v_second * nx * nx + transverse * (1.0 - nx * nx)
    kyy = v_second * ny * ny + transverse * (1.0 - ny * ny)
    kxy = (v_second - transverse) * nx * ny

    for a, b, value in ((0, 0, kxx), (1, 1, kyy), (0, 1, kxy), (1, 0, kxy)):
        np.add.at(hessian, (2 * i + a, 2 * j + b), -value)
        np.add.at(hessian, (2 * j + a, 2 * i + b), -value)
        np.add.at(hessian, (2 * i + a, 2 * i + b), value)
        np.add.at(hessian, (2 * j + a, 2 * j + b), value)
    return 0.5 * (hessian + hessian.T)


def _translation_basis(n: int) -> np.ndarray:
    """Orthonormal basis of the two uniform-translation zero modes."""
    basis = np.zeros((2 * n, 2), dtype=np.float64)
    basis[0::2, 0] = 1.0
    basis[1::2, 1] = 1.0
    return basis / math.sqrt(n)


def _spectral_decomposition(
    hessian: np.ndarray, config: PropensityConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Eigendecompose ``H`` and identify the translational null space exactly.

    The null modes are found by their overlap with the *known* uniform
    translations, not by taking the two smallest eigenvalues. In a deeply
    annealed glass a quasilocalized mode can sit close to zero, and an
    eigenvalue-ordering rule would silently delete it.
    """
    eigenvalues, eigenvectors = np.linalg.eigh(hessian)
    n = hessian.shape[0] // 2
    translations = _translation_basis(n)
    overlap = (translations.T @ eigenvectors) ** 2
    capture = overlap.sum(axis=0)

    k = config.n_translation_modes
    null_index = np.sort(np.argsort(capture)[-k:])
    captured = float(capture[null_index].sum() / k)
    if captured < config.translation_capture_min:
        raise NotAnInherentStructure(
            "the two uniform translations are not cleanly spanned by the "
            f"identified null modes (capture {captured:.6f} < "
            f"{config.translation_capture_min}); the configuration is probably "
            "not a mechanical equilibrium"
        )

    scale = float(np.max(np.abs(eigenvalues)))
    tolerance = config.null_rel_tol * scale
    keep = np.ones(len(eigenvalues), dtype=bool)
    keep[null_index] = False

    null_eigenvalues = eigenvalues[null_index]
    if np.max(np.abs(null_eigenvalues)) > tolerance:
        raise NotAnInherentStructure(
            f"translational modes have eigenvalues {null_eigenvalues} above the "
            f"null tolerance {tolerance:.3e}; the Hessian is inconsistent"
        )
    n_negative = int(np.count_nonzero(eigenvalues[keep] < -tolerance))
    if n_negative:
        raise NotAnInherentStructure(
            f"{n_negative} negative eigenvalues beyond {-tolerance:.3e}: the "
            "configuration is a saddle, not an inherent structure, and its "
            "pseudo-inverse has no cage interpretation"
        )

    positive = eigenvalues[keep]
    diagnostics = {
        "n_modes": int(len(eigenvalues)),
        "n_null_modes": int(k),
        "null_eigenvalues": [float(value) for value in null_eigenvalues],
        "translation_capture": captured,
        "n_negative_eigenvalues": n_negative,
        "min_positive_eigenvalue": float(positive.min()),
        "max_eigenvalue": float(eigenvalues.max()),
        "null_rel_tol": float(config.null_rel_tol),
    }
    return eigenvalues, eigenvectors, keep, diagnostics


def harmonic_propensity_tensor(
    pos, diam, L, config: PropensityConfig | None = None
) -> tuple[np.ndarray, dict]:
    """Per-particle harmonic caging tensor of an undeformed inherent structure.

    Parameters
    ----------
    pos, diam, L
        The undeformed configuration: positions ``(N, 2)``, diameters ``(N,)``
        and square-torus side length. These are the *only* physical inputs;
        see the module docstring for why that is what makes the label
        leakage-safe.
    config
        :class:`PropensityConfig` of definition parameters.

    Returns
    -------
    propensity : ndarray, shape ``(N, 2, 2)``
        ``Pi_i^{ab} = k_B T [H^+]_{(ia)(ib)}``, symmetric and positive
        semi-definite per particle.
    meta : dict
        Every parameter that defines the label, the spectral diagnostics that
        establish the configuration really is an inherent structure, and the
        hashes needed to prove later that a stored field came from this
        definition.

    Raises
    ------
    NotAnInherentStructure
        If the configuration is not a mechanical minimum, in which case the
        pseudo-inverse has no cage interpretation.
    """
    config = config or PropensityConfig()
    positions, diameters, length = _validate_configuration(pos, diam, L)
    n = len(positions)

    started = time.perf_counter()
    residual = float(np.abs(forces(positions, diameters, length, UNDEFORMED_GAMMA)).max())
    if config.max_residual_force is not None and residual > config.max_residual_force:
        raise NotAnInherentStructure(
            f"residual force |F|_inf = {residual:.3e} exceeds "
            f"{config.max_residual_force:.3e}; minimize to the inherent "
            "structure before computing the label"
        )

    assembly_started = time.perf_counter()
    hessian = build_hessian(positions, diameters, length)
    assembly_seconds = time.perf_counter() - assembly_started

    eig_started = time.perf_counter()
    eigenvalues, eigenvectors, keep, diagnostics = _spectral_decomposition(
        hessian, config
    )
    eig_seconds = time.perf_counter() - eig_started

    inverse = np.zeros_like(eigenvalues)
    inverse[keep] = 1.0 / eigenvalues[keep]
    ex = eigenvectors[0::2, :]
    ey = eigenvectors[1::2, :]
    propensity = np.empty((n, 2, 2), dtype=np.float64)
    propensity[:, 0, 0] = (ex * ex) @ inverse
    propensity[:, 1, 1] = (ey * ey) @ inverse
    propensity[:, 0, 1] = propensity[:, 1, 0] = (ex * ey) @ inverse
    propensity *= config.kT

    trace = propensity[:, 0, 0] + propensity[:, 1, 1]
    meta = {
        "label_definition": LABEL_DEFINITION,
        "definition_sha256": label_definition_hash(config),
        "config_sha256": _config_hash(positions, diameters, length),
        "leakage_safe": True,
        "leakage_audit": assert_leakage_safe(),
        "gamma": float(UNDEFORMED_GAMMA),
        "is_deterministic": True,
        "size_intensive": False,
        "components": LABEL_COMPONENTS,
        "extension_axis_radians": EXTENSION_AXIS_RADIANS,
        "compression_axis_radians": COMPRESSION_AXIS_RADIANS,
        "propensity_config": asdict(config),
        "potential": {
            "model": "ninarello_berthier_coslovich_2d",
            "xc": XC,
            "nonadditivity": NONADDITIVITY,
            "c0": C0,
            "c2": C2,
            "c4": C4,
        },
        "n_particles": int(n),
        "box_length": float(length),
        "number_density": float(n / (length * length)),
        "residual_force_inf": residual,
        "spectrum": diagnostics,
        "trace_summary": {
            "mean": float(trace.mean()),
            "median": float(np.median(trace)),
            "sd_over_mean": float(trace.std() / trace.mean()),
            "p99_over_p50": float(np.quantile(trace, 0.99) / np.median(trace)),
        },
        "trace_sum_rule_rel_error": float(
            abs(trace.sum() - config.kT * inverse.sum())
            / max(abs(config.kT * inverse.sum()), 1e-300)
        ),
        "seconds": {
            "hessian_assembly": assembly_seconds,
            "eigendecomposition": eig_seconds,
            "total": time.perf_counter() - started,
        },
        "references": REFERENCES,
        "naming_note": (
            "harmonic caging / directional-softness tensor -- a beta-plateau "
            "object. NOT isoconfigurational propensity: measured Spearman "
            "0.34 against alpha-regime propensity at tau_alpha, below the "
            "declared 0.6 substitution threshold."
        ),
    }
    return propensity, meta


# ---------------------------------------------------------------------------
# Derived labels (pure functions of the tensor -- no configuration is seen)
# ---------------------------------------------------------------------------


def _as_tensor_field(propensity: Any) -> np.ndarray:
    tensor = np.asarray(propensity, dtype=np.float64)
    if tensor.ndim != 3 or tensor.shape[1:] != (2, 2):
        raise ValueError("propensity must have shape (N, 2, 2)")
    return tensor


def propensity_trace(propensity) -> np.ndarray:
    """``tr Pi_i``: the orientation-blind caging softness scalar."""
    tensor = _as_tensor_field(propensity)
    return tensor[:, 0, 0] + tensor[:, 1, 1]


def project_propensity(propensity, axis_radians: float) -> np.ndarray:
    """``n . Pi_i . n`` for the unit direction at ``axis_radians``.

    The angle is a geometric direction, not a mechanical measurement: it
    carries no strain, stress or outcome. It is supplied here rather than to
    the label computation so that the tensor is computed once and every
    projection is free.
    """
    tensor = _as_tensor_field(propensity)
    angle = float(axis_radians)
    if not math.isfinite(angle):
        raise ValueError("axis_radians must be finite")
    c, s = math.cos(angle), math.sin(angle)
    return (
        tensor[:, 0, 0] * c * c
        + 2.0 * tensor[:, 0, 1] * c * s
        + tensor[:, 1, 1] * s * s
    )


def propensity_anisotropy(propensity) -> np.ndarray:
    """``(l1 - l2) / (l1 + l2)`` of the per-particle tensor, in ``[0, 1]``."""
    tensor = _as_tensor_field(propensity)
    half_trace = 0.5 * (tensor[:, 0, 0] + tensor[:, 1, 1])
    radius = np.sqrt(
        0.25 * (tensor[:, 0, 0] - tensor[:, 1, 1]) ** 2 + tensor[:, 0, 1] ** 2
    )
    return np.divide(
        radius,
        half_trace,
        out=np.zeros_like(radius),
        where=half_trace > 0.0,
    )


def propensity_director(propensity) -> np.ndarray:
    """Angle of the softest direction, in ``[-pi/2, pi/2)``.

    A director, not a vector: ``phi`` and ``phi + pi`` are the same state, so
    spatial correlations of this field must be taken through ``cos 2 dphi``.
    """
    tensor = _as_tensor_field(propensity)
    angle = 0.5 * np.arctan2(
        2.0 * tensor[:, 0, 1], tensor[:, 0, 0] - tensor[:, 1, 1]
    )
    return (angle + 0.5 * math.pi) % math.pi - 0.5 * math.pi


def thermal_labels(
    pos, diam, L, config: PropensityConfig | None = None
) -> tuple[dict[str, np.ndarray], dict]:
    """Compute the tensor once and return every derived per-particle label.

    Returns ``(labels, meta)`` where ``labels`` maps each name in
    :data:`LABEL_COMPONENTS` to an ``(N,)`` float64 array, plus the raw
    ``"propensity_tensor"`` of shape ``(N, 2, 2)``.

    ``propensity_extension - propensity_compression == 2 * propensity_xy``
    identically: that difference is the entire orientation-carrying content of
    the label, and it is the only part that can distinguish ``+xy`` from
    ``-xy`` loading.
    """
    propensity, meta = harmonic_propensity_tensor(pos, diam, L, config)
    labels = {
        "propensity_tensor": propensity,
        "propensity_trace": propensity_trace(propensity),
        "propensity_extension": project_propensity(propensity, EXTENSION_AXIS_RADIANS),
        "propensity_compression": project_propensity(
            propensity, COMPRESSION_AXIS_RADIANS
        ),
        "propensity_xy": propensity[:, 0, 1].copy(),
        "propensity_anisotropy": propensity_anisotropy(propensity),
        "propensity_director": propensity_director(propensity),
    }
    return labels, meta


# ---------------------------------------------------------------------------
# Signal-to-noise diagnostic
# ---------------------------------------------------------------------------


def split_half_spearman(first, second) -> float:
    """Per-particle Spearman rank correlation between two ensemble halves."""
    a = np.asarray(first, dtype=np.float64).reshape(-1)
    b = np.asarray(second, dtype=np.float64).reshape(-1)
    if a.shape != b.shape:
        raise ValueError("the two halves must have the same length")
    if a.size < 3:
        raise ValueError("need at least three particles for a rank correlation")
    if np.ptp(a) == 0.0 or np.ptp(b) == 0.0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def spearman_brown(half_correlation: float, k: float = 2.0) -> float:
    """Reliability of an ensemble ``k`` times the size of each split half."""
    r = float(half_correlation)
    if not math.isfinite(r):
        return float("nan")
    denominator = 1.0 + (k - 1.0) * r
    if denominator == 0.0:
        return float("nan")
    return float(k * r / denominator)


def disattenuate(
    correlation: float, reliability_a: float, reliability_b: float = 1.0
) -> float:
    """Correct an observed correlation for the unreliability of its inputs."""
    denominator = math.sqrt(max(reliability_a, 0.0) * max(reliability_b, 0.0))
    if denominator <= 0.0:
        return float("nan")
    return float(correlation / denominator)


def _probe_worker(payload):
    """Module-level, picklable worker: one independent thermal probe.

    Spawn-safe by construction -- it takes only arrays and scalars, closes
    over nothing, and re-derives everything it needs from its argument.
    """
    (pos, diam, length, kT_probe, n_sweeps, sample_every, disp_max, seed) = payload
    result = swap_mc_run(
        pos,
        diam,
        length,
        kT_probe,
        n_sweeps=int(n_sweeps),
        swap_prob=0.0,  # translation-only: a swap would change the structure
        disp_max=float(disp_max),
        seed=int(seed),
        sample_every=int(sample_every),
    )
    displacement = result["sampled_configs"] - pos[None]
    displacement -= np.round(displacement / length) * length
    # The centre of mass random-walks under Monte Carlo translation; removing
    # it is the sampling counterpart of projecting out the two translational
    # zero modes of H, and both labels must have it removed to be comparable.
    displacement -= displacement.mean(axis=1, keepdims=True)
    squared = (displacement**2).sum(-1)
    return (
        squared.mean(axis=0),
        squared[-1].copy(),
        float(result["accept_trans"]),
    )


def _probe_seeds(seed: int, n_replicas: int) -> np.ndarray:
    """Independent, reproducible integer seeds derived from one master seed."""
    state = np.random.SeedSequence(int(seed)).generate_state(
        int(n_replicas), dtype=np.uint32
    )
    return (state % np.uint32(2_000_000_000)).astype(np.int64) + 1


def split_half_reliability(
    pos,
    diam,
    L,
    *,
    config: PropensityConfig | None = None,
    probe: ProbeConfig | None = None,
    max_workers: int | None = None,
) -> dict:
    """Split-half signal-to-noise of the empirical cage-fluctuation label.

    The harmonic label is deterministic, so a split-half over repeated
    evaluations of it is 1 by construction and measures nothing. What this
    reports instead is the reliability of the *thermal ensemble* the label is
    the noise-free limit of: ``n_replicas`` independent translation-only Monte
    Carlo probes launched from the same inherent structure at a fixed probe
    temperature, split into two disjoint seed batches, per-particle rank
    correlation between the halves.

    Read it as follows.

    ``split_half_spearman``
        Reliability of one half-ensemble. Low means the empirical label is
        seed noise at that ensemble size.
    ``spearman_label_vs_ensemble``
        Agreement of the deterministic harmonic label with the full Monte
        Carlo ensemble.
    ``reliability_ratio``
        The second over the first. Above 1 means the deterministic label
        agrees with the thermal ensemble better than two independent thermal
        ensembles agree with each other -- i.e. sampling the label is strictly
        worse than computing it.
    ``cage_escape_fraction``
        Fraction of particles that left their cage. If it is ~0 the probe is
        in the beta plateau, which is the regime the label is defined in; if
        it is large the probe has entered the alpha regime and the comparison
        is no longer a plateau comparison.

    This diagnostic uses thermal dynamics of the undeformed structure only. It
    involves no strain, no shear and no failure observable, so running it does
    not contaminate the label.
    """
    config = config or PropensityConfig()
    probe = probe or ProbeConfig()
    positions, diameters, length = _validate_configuration(pos, diam, L)

    propensity, meta = harmonic_propensity_tensor(positions, diameters, length, config)
    harmonic = propensity_trace(propensity)

    seeds = _probe_seeds(probe.seed, probe.n_replicas)
    payloads = [
        (
            positions,
            diameters,
            length,
            probe.kT_probe,
            probe.n_sweeps,
            probe.sample_every,
            probe.disp_max,
            int(seed),
        )
        for seed in seeds
    ]

    workers = (
        min(os.cpu_count() or 1, probe.n_replicas)
        if max_workers is None
        else int(max_workers)
    )
    if workers < 1:
        raise ValueError("max_workers must be >= 1")

    started = time.perf_counter()
    if workers == 1:
        results = [_probe_worker(payload) for payload in payloads]
    else:
        # Created inside the function, never at module scope, and forced onto
        # the spawn start method so the behaviour is identical on macOS and
        # Linux. The worker is module-level and its arguments are plain arrays,
        # so nothing here depends on fork-inherited state.
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            results = list(pool.map(_probe_worker, payloads))
    probe_seconds = time.perf_counter() - started

    time_averaged = np.stack([item[0] for item in results])
    final_slice = np.stack([item[1] for item in results])
    accept = float(np.mean([item[2] for item in results]))

    half = probe.n_replicas // 2
    first = time_averaged[:half].mean(axis=0)
    second = time_averaged[half:].mean(axis=0)
    r_half = split_half_spearman(first, second)
    ensemble = time_averaged.mean(axis=0)

    rho_label = split_half_spearman(harmonic, ensemble)
    reliability_full = spearman_brown(r_half, 2.0)
    escape = float((np.sqrt(final_slice) > 0.3).mean())

    if not math.isfinite(r_half):
        verdict = "undefined"
    elif r_half >= 0.8:
        verdict = "structure"
    elif r_half >= 0.5:
        verdict = "mixed"
    else:
        verdict = "noise"

    return {
        "label_definition": LABEL_DEFINITION,
        "definition_sha256": meta["definition_sha256"],
        "config_sha256": meta["config_sha256"],
        "probe_config": asdict(probe),
        "probe_swap_prob": 0.0,
        "probe_seeds": [int(value) for value in seeds],
        "n_particles": int(len(positions)),
        "split_half_spearman": r_half,
        "spearman_brown_full_ensemble": reliability_full,
        "spearman_label_vs_ensemble": rho_label,
        "spearman_label_vs_ensemble_disattenuated": disattenuate(
            rho_label, reliability_full
        ),
        "reliability_ratio": (
            float(rho_label / r_half) if math.isfinite(r_half) and r_half != 0.0
            else float("nan")
        ),
        "cage_escape_fraction": escape,
        "mean_msd_final": float(final_slice.mean()),
        "mean_msd_time_averaged": float(time_averaged.mean()),
        "mean_accept_translation": accept,
        "half_ensemble_verdict": verdict,
        "max_workers": workers,
        "seconds": probe_seconds,
        "interpretation": (
            "split_half_spearman is the reliability of one half of the thermal "
            "ensemble; reliability_ratio > 1 means the deterministic harmonic "
            "label tracks the thermal ensemble better than two independent "
            "thermal ensembles track each other."
        ),
    }


# ---------------------------------------------------------------------------
# Physics validation
# ---------------------------------------------------------------------------


def validate_hessian(pos, diam, L, config: PropensityConfig | None = None) -> dict:
    """Validate the assembled Hessian against independently known results.

    1. **Finite differences of an independent force kernel.** ``H`` is the
       negative Jacobian of the force, so ``H u`` must equal
       ``-(F(x + eps u) - F(x - eps u)) / (2 eps)`` for any direction ``u``.
       :func:`codimension.engine.kernels.forces` is a separately written numba kernel, so
       this compares two independent implementations of the same physics.
    2. **Acoustic / Goldstone sum rule.** A uniform translation costs no
       energy on a torus, so ``H t_x = H t_y = 0`` exactly and the null space
       is exactly two-dimensional at a stable minimum.
    3. **Trace sum rule.** ``sum_i tr Pi_i == k_B T sum_{k not null} 1 / w_k``.

    Returns a report; ``report["ok"]`` is ``True`` when every check passes.
    """
    config = config or PropensityConfig()
    positions, diameters, length = _validate_configuration(pos, diam, L)
    n = len(positions)
    hessian = build_hessian(positions, diameters, length)

    symmetry_error = float(np.abs(hessian - hessian.T).max())

    rng = np.random.default_rng(0)
    fd_errors = []
    for eps in (1e-5, 1e-6):
        direction = rng.standard_normal((n, 2))
        direction /= np.linalg.norm(direction)
        plus = forces(positions + eps * direction, diameters, length, UNDEFORMED_GAMMA)
        minus = forces(positions - eps * direction, diameters, length, UNDEFORMED_GAMMA)
        numeric = -(plus - minus).ravel() / (2.0 * eps)
        analytic = hessian @ direction.ravel()
        scale = np.linalg.norm(analytic)
        fd_errors.append(
            float(np.linalg.norm(numeric - analytic) / scale) if scale > 0 else 0.0
        )

    translations = _translation_basis(n)
    acoustic = float(np.abs(hessian @ translations).max())
    stiffness_scale = float(np.abs(hessian).max())

    eigenvalues, _, keep, diagnostics = _spectral_decomposition(hessian, config)
    propensity, meta = harmonic_propensity_tensor(
        positions, diameters, length, config
    )
    trace_sum_rule = meta["trace_sum_rule_rel_error"]

    checks = {
        "hessian_symmetric": symmetry_error <= 1e-12 * max(stiffness_scale, 1.0),
        "finite_difference_agrees": max(fd_errors) < 1e-6,
        "acoustic_sum_rule": acoustic <= 1e-9 * max(stiffness_scale, 1.0),
        "exactly_two_null_modes": diagnostics["n_null_modes"] == 2,
        "no_negative_eigenvalues": diagnostics["n_negative_eigenvalues"] == 0,
        "trace_sum_rule": trace_sum_rule < 1e-10,
        "propensity_positive_semidefinite": bool(
            np.all(propensity[:, 0, 0] >= 0.0)
            and np.all(propensity[:, 1, 1] >= 0.0)
            and np.all(
                propensity[:, 0, 0] * propensity[:, 1, 1]
                - propensity[:, 0, 1] ** 2
                >= -1e-12
            )
        ),
    }
    return {
        "ok": all(checks.values()),
        "checks": checks,
        "n_particles": int(n),
        "hessian_symmetry_error": symmetry_error,
        "finite_difference_relative_errors": fd_errors,
        "acoustic_residual_inf": acoustic,
        "stiffness_scale": stiffness_scale,
        "trace_sum_rule_rel_error": trace_sum_rule,
        "spectrum": diagnostics,
        "validated_against": (
            "central finite differences of codimension.engine.kernels.forces (independent "
            "numba implementation); the Goldstone/acoustic sum rule H t = 0 "
            "for both uniform translations; the trace sum rule of the "
            "pseudo-inverse",
        ),
    }


#: Every callable that turns a configuration into a label. Audited at import.
LABEL_ENTRY_POINTS: tuple[Callable[..., Any], ...] = (
    build_hessian,
    harmonic_propensity_tensor,
    thermal_labels,
)

assert UNDEFORMED_GAMMA == 0.0, "the label is defined on the undeformed structure"
assert_leakage_safe()
