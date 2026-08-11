"""Corrected M02 EVT and finite-M calibration.

This module re-analyses the banked plane-score data using the corrected
Gumbel spacing identity E[D_{(k)}] = s/k (the Renyi representation of the
top-order spacings of a Gumbel point process), the descriptive direct
effective number of choices g_eff = 1/sum(p^2) formed from softmax(beta*z)
on the ddof0-standardised profile, the conditional-logit softmax MLE for
beta promoted from the REALISED reference-family band offset (the outcome
the glass actually elected, not the plane-score argmax), and an honestly
named finite-M parent bootstrap of the corrected-identity scale.

The EVT statistic is computed in SCORE space, not positional space: for each
profile the circular cluster maxima are picked on the ddof0-standardised
scores, their marks are sorted descending Z_{(1)} >= ... >= Z_{(N)}, and the
top-order spacings D_{(k)} = Z_{(k)} - Z_{(k+1)} carry E[D_{(k)}] = s/k. A
minimum of four cluster maxima is required so the top-k = (1, 2, 3) ladder is
identifiable, and at least 90% of parents per condition must clear that gate.

It NEVER imports the CANON rough-surface artifact. The ``conditional_logit_beta``
implementation is promoted and reimplemented here, not borrowed.
"""
from __future__ import annotations

import hashlib as _hashlib
import math as _math
from dataclasses import dataclass as _dataclass
from dataclasses import field as _field

import numpy as _np

__all__ = [
    "EVTConfig",
    "CONDITIONS",
    "CONDITION_ORDER",
    "standardize_profile",
    "circular_nearest_offset",
    "circular_cluster_maxima",
    "extreme_gaps",
    "extract_score_gaps",
    "extreme_gap_identity",
    "direct_geff",
    "conditional_logit_beta",
    "gumbel_ppp_manufactured",
    "recover_scale",
    "recover_scale_old_formula",
    "finite_m_calibration",
    "matched_spectrum_control",
    "parent_bootstrap",
    "lopo_model_comparison",
    "content_digest",
    "assert_zero_new_runs",
]

# Frozen banked plane-score SHA-256 values for the seven M02 conditions. The
# seven plane-score files and the seven outcome-row files are pinned by raw
# bytes (sha256_file); the endpoint_grid entry is the canonical (semantic)
# hash of the payload.
_SOURCE_SHA256 = {
    "base_n1024_t007": (
        "b80f137bf2a7fdb6d99fc4d10b4318495c7b8ff5da0cb9b3b401a5d164f0f42d"
    ),
    "depth_t005": (
        "e7fdfd638bca5edacd3e3dd9378a7b66bc111e14590e188a0b133eba017605d5"
    ),
    "depth_t011": (
        "1a4734c2a8eb34bfb39c4155627112faae17c270f995ca1ac840fad90a9c9622"
    ),
    "depth_t035": (
        "7b565e9f69b94d2eb20d99f040802c25a94823f8b381352323d49491d4583418"
    ),
    "depth_t0035": (
        "3253d8481ca5064df1f99bb49d71d478fab160acec7dc734b20244a3c1bb32a3"
    ),
    "size_n256": (
        "9ab062bd6f8a6d979a50857ba92715e1635052accd9568c11d5c2857b808e751"
    ),
    "size_n4096": (
        "a86b06083c3da4f38372b1db287543c7443923273ff0563549430fae6032f8b0"
    ),
    "base_n1024_t007_outcome": (
        "6e8ca341389d8b84ee5e5ce5f612e63c78bccbdec75e539bf9be3ccbf7206a59"
    ),
    "depth_t005_outcome": (
        "c1fe245c30972803b055eb7cc289735e4840d115648b5565b9a82f4a1247349b"
    ),
    "depth_t011_outcome": (
        "7d665b66ea724fb93ea891880675dbf7b811b50f9324b655ed65613f9ee208ea"
    ),
    "depth_t035_outcome": (
        "2c3ab3dc9c757144dce7bf0603b84ba1350d7c731a6fad15f6b6c0a4d9405005"
    ),
    "depth_t0035_outcome": (
        "2e4fde8ff0f79296ae19019a8cceaa2b12f0b26dafc96e3267d5e5880bc4b316"
    ),
    "size_n256_outcome": (
        "53cea879a33b101d553b54204d2266876d53b238b4b0c627739aca9f32c3fd31"
    ),
    "size_n4096_outcome": (
        "efdd0c6d904e7f965e61eb8dda8badc8182ee0a6fab3b96cb47b3a59f554bee8"
    ),
    "endpoint_grid": (
        "c9fae1ee4d5a2fa9b98d66bf17d3877a247ccdba19110a421480831cb8cd34e9"
    ),
}

CONDITION_ORDER = (
    "base_n1024_t007",
    "depth_t005",
    "depth_t011",
    "depth_t035",
    "depth_t0035",
    "size_n256",
    "size_n4096",
)
CONDITIONS = CONDITION_ORDER  # public alias kept for the test public-API check


@_dataclass(frozen=True)
class _EVTConfig:
    """Frozen configuration for the corrected M02 EVT analysis."""

    conditions: tuple = CONDITION_ORDER
    n_conditions: int = 7
    n_parents_per_condition: int = 60
    n_families: int = 2
    n_offsets: int = 32
    min_separation: int = 2
    min_clusters: int = 4
    top_k: tuple = (1, 2, 3)
    parent_coverage_threshold: float = 0.90
    n_threads: int = 1
    holm_boundary: float = 0.0167
    source_sha256: dict = _field(default_factory=lambda: dict(_SOURCE_SHA256))


EVTConfig = _EVTConfig()


# ---------------------------------------------------------------------- helpers


def _harmonic(n: int) -> float:
    """H_n = 1 + 1/2 + ... + 1/n. H_0 = 0."""
    if n < 0:
        raise ValueError("harmonic number requires n >= 0")
    if n == 0:
        return 0.0
    return float(_np.sum(1.0 / _np.arange(1, n + 1, dtype=float)))


def _check_top_k(top_k):
    if not isinstance(top_k, (tuple, list)) or len(top_k) == 0:
        raise ValueError("top_k must be a non-empty tuple of positive integers")
    if any((not isinstance(k, int)) or isinstance(k, bool) or k < 1 for k in top_k):
        raise ValueError("top_k entries must be positive integers")
    return tuple(int(k) for k in top_k)


def standardize_profile(values):
    """ddof0 standardisation z = (values - mean) / std(ddof=0).

    Affine and order preserving, so the circular cluster-maxima indices are
    unchanged but the score-space top-order spacings are placed on a common
    dimensionless scale across conditions of differing magnitude. Raises
    ValueError when the profile has zero variance (a flat profile carries no
    EVT information).
    """
    array = _np.asarray(values, dtype=float).reshape(-1)
    if array.size < 2:
        raise ValueError("standardisation requires at least two values")
    if not _np.isfinite(array).all():
        raise ValueError("values must be finite")
    mean = float(array.mean())
    sigma = float(array.std(ddof=0))
    if not _math.isfinite(sigma) or sigma <= 0.0:
        raise ValueError("profile has zero variance; cannot standardise")
    return (array - mean) / sigma


def circular_nearest_offset(offsets, target, *, period):
    """Index of the offset cell circularly nearest to ``target`` on a circle.

    The band offset lives on a circle of length ``period`` (the reference-
    family band period), so the distance between a candidate offset and the
    realised ``target`` is min(|offset - target|, period - |offset - target|),
    not the linear distance. This is the principled mapping from a realised
    band offset to the nearest offset cell; for the banked data it agrees with
    the linear nearest in 420/420 cases but is robust to targets that wrap
    across the period boundary (11/420 banked targets fall outside the offset
    span by up to 0.58). Returns the integer index into ``offsets``.
    """
    array = _np.asarray(offsets, dtype=float).reshape(-1)
    if array.size < 2:
        raise ValueError("offsets must contain at least two values")
    if not _np.isfinite(array).all():
        raise ValueError("offsets must be finite")
    if (not isinstance(period, (int, float))) or isinstance(period, bool):
        raise ValueError("period must be a number")
    if not _math.isfinite(period) or period <= 0.0:
        raise ValueError("period must be positive and finite")
    if not _math.isfinite(float(target)):
        raise ValueError("target must be finite")
    diff = _np.abs(array - float(target))
    circular = _np.minimum(diff, float(period) - diff)
    return int(_np.argmin(circular))


def content_digest(frame):
    """Commit-invariant content digest over ordered values + schema.

    The raw parquet byte SHA is volatile: ``registry.write_table`` embeds the
    current git HEAD and a created timestamp in the parquet schema metadata,
    so two files with identical values but written at different commits have
    different byte SHAs. This digest excludes that volatile metadata and
    depends only on the column names (schema) and the cell values, placed in a
    canonical order (columns sorted by name, rows sorted by all columns) so it
    is invariant to row order, column order, and parquet re-encoding. It is the
    durable final identifier for an output; the raw byte SHA is advisory and
    must be stamped with the HEAD at which it was computed.
    """
    if frame is None:
        raise ValueError("frame must not be None")
    columns = sorted(map(str, frame.columns))
    work = frame.copy()
    for col in work.columns:
        if work[col].dtype == object:
            work[col] = work[col].astype(str)
    work = work[sorted(work.columns)].sort_values(by=sorted(work.columns))
    work = work.reset_index(drop=True)
    digest = _hashlib.sha256()
    digest.update("|".join(columns).encode("utf-8"))
    digest.update(b"\x1e")
    for col in sorted(work.columns):
        arr = work[col].to_numpy()
        if arr.dtype.kind in "iuf":
            digest.update(_np.ascontiguousarray(arr).tobytes())
        elif arr.dtype.kind == "b":
            digest.update(arr.astype(_np.uint8).tobytes())
        else:
            for cell in arr:
                digest.update(str(cell).encode("utf-8"))
                digest.update(b"\x00")
        digest.update(b"\x1f")
    return digest.hexdigest()


# ------------------------------------------------------ circular cluster maxima


def circular_cluster_maxima(values, *, min_separation=2, min_clusters=4):
    """Return the indices of the circular local maxima of ``values``.

    A candidate maximum is the leftmost index of a plateau that is strictly
    greater than both circular neighbours (with the plateau collapsed to a
    single point). Candidates are then accepted greedily in descending value
    order, rejecting any candidate that lies within ``min_separation`` (on the
    circle of length ``len(values)``) of an already-accepted maximum. The seam
    between the last and first index is treated identically to any other
    boundary.

    Raises ValueError when fewer than ``min_clusters`` maxima survive.
    """
    array = _np.asarray(values, dtype=float).reshape(-1)
    size = array.size
    if size < 2:
        raise ValueError("values must have at least two elements")
    if not _np.isfinite(array).all():
        raise ValueError("values must be finite")
    if (not isinstance(min_separation, int)) or isinstance(min_separation, bool):
        raise ValueError("min_separation must be an integer")
    if min_separation < 1:
        raise ValueError("min_separation must be at least one")
    if (not isinstance(min_clusters, int)) or isinstance(min_clusters, bool):
        raise ValueError("min_clusters must be an integer")
    if min_clusters < 1:
        raise ValueError("min_clusters must be at least one")

    # Find leftmost-plateau strict local maxima. A plateau is a maximal run of
    # equal values; the leftmost index represents it. It is a local maximum if
    # the values immediately before and after the plateau (circularly) are
    # strictly smaller.
    candidates = []  # list of (index, value)
    visited = _np.zeros(size, dtype=bool)
    for start in range(size):
        if visited[start]:
            continue
        # extend plateau to the right within the array (no circular wrap)
        end = start
        while end + 1 < size and array[end + 1] == array[start]:
            end += 1
        visited[start : end + 1] = True
        left = (start - 1) % size
        right = (end + 1) % size
        # if the plateau wraps around the seam (covers the whole circle) we
        # cannot have a strict local maximum
        if end - start + 1 >= size:
            continue
        if array[start] > array[left] and array[start] > array[right]:
            candidates.append((start, float(array[start])))

    # Sort by descending value, then ascending index for deterministic tie
    # breaking. Greedy-accept candidates that respect min_separation on the
    # circle.
    candidates.sort(key=lambda item: (-item[1], item[0]))
    accepted = []
    for index, _value in candidates:
        ok = True
        for accepted_index in accepted:
            forward = (index - accepted_index) % size
            backward = (accepted_index - index) % size
            if min(forward, backward) < min_separation:
                ok = False
                break
        if ok:
            accepted.append(index)
    if len(accepted) < min_clusters:
        raise ValueError(
            f"circular cluster maxima found {len(accepted)} which is below "
            f"min clusters {min_clusters}"
        )
    return _np.array(sorted(accepted), dtype=int)


# ----------------------------------------------------------- extreme gaps


def extreme_gaps(marks, *, top_k=(1, 2, 3)):
    """Top-order SCORE-space spacings D_{(k)} = Z_{(k)} - Z_{(k+1)}.

    ``marks`` are the values carried by the cluster maxima of a profile (or
    any finite 1D sample). They are sorted descending Z_{(1)} >= Z_{(2)} >=
    ... >= Z_{(N)} and the k-th top-order spacing is the gap between the k-th
    and (k+1)-th largest mark. Under the Gumbel-PPP / Renyi representation
    these spacings satisfy E[D_{(k)}] = s/k, so the corrected identity
    estimator s_hat = mean(k * D_{(k)}) is unbiased for s. The retired
    positional-circle gap formula is intentionally NOT used here: the EVT
    statistic lives in score space, not in offset-position space.

    The returned mapping carries the descending spacings accessible by integer
    rank (1-based), the full ordered list, and the number of marks. A rank k
    that exceeds the number of available spacings (N - 1) maps to NaN.
    """
    array = _np.asarray(marks, dtype=float).reshape(-1)
    if array.size == 0:
        raise ValueError("marks must be non-empty")
    if not _np.isfinite(array).all():
        raise ValueError("marks must be finite")
    top_k_checked = _check_top_k(top_k)
    descending = _np.sort(array)[::-1]
    n = int(descending.size)
    # N marks yield N-1 top-order spacings; there is no closing "tail" gap in
    # score space because there is no fixed circumference. np.diff computes
    # a[1:]-a[:-1] which is non-positive on a descending array, so the spacing
    # Z_{(k)} - Z_{(k+1)} is the negated diff (non-negative).
    if n >= 2:
        spacings = -_np.diff(descending)  # length n-1, non-negative, descending
    else:
        spacings = _np.array([], dtype=float)
    result = {
        "n_maxima": n,
        "n_spacings": int(spacings.size),
        "all": [float(g) for g in spacings],
    }
    for k in top_k_checked:
        if k > spacings.size:
            result[k] = float("nan")
        else:
            result[k] = float(spacings[k - 1])
    return result


def extract_score_gaps(
    values,
    *,
    standardize=True,
    min_separation=2,
    min_clusters=4,
    top_k=(1, 2, 3),
):
    """Production EVT extraction: standardise, pick cluster maxima, form gaps.

    This is the single path traversed by both the banked re-analysis and the
    manufactured Gumbel-PPP sanity tests (F6: no shortcut around extraction).

    * ``standardize=True`` (real profiles): ddof0 standardise so cross-
      condition spacings share a dimensionless scale.
    * ``standardize=False`` (manufactured Gumbel marks): the marks are already
      on the EVT scale and standardising would rescale s by 1/std.

    Raises ValueError when fewer than ``min_clusters`` cluster maxima survive
    (the top-k ladder needs at least four maxima for k = 1, 2, 3).
    """
    array = _np.asarray(values, dtype=float).reshape(-1)
    if array.size < 2:
        raise ValueError("values must have at least two elements")
    if not _np.isfinite(array).all():
        raise ValueError("values must be finite")
    top_k_checked = _check_top_k(top_k)
    z = standardize_profile(array) if standardize else array.copy()
    cells = circular_cluster_maxima(
        z, min_separation=min_separation, min_clusters=min_clusters
    )
    marks = z[cells]
    gaps = extreme_gaps(marks, top_k=top_k_checked)
    return {
        "n_maxima": int(gaps["n_maxima"]),
        "n_spacings": int(gaps["n_spacings"]),
        "cells": _np.array(sorted(cells.tolist()), dtype=int),
        "marks": marks,
        "gaps": gaps,
        "top_k": list(top_k_checked),
        "standardized": bool(standardize),
    }


def extreme_gap_identity(gaps, *, top_k=(1, 2, 3)):
    """Recover the Gumbel-PPP scale s using E[D_{(k)}] = s/k.

    The corrected estimator is s_hat = mean(k * D_{(k)}) over the requested
    top-k ranks. The retired old formula used s_old = mean(D_{(k)}) which
    assumes E[D_{(k)}] = s (constant in k) and underestimates s by the factor
    mean(1/k) over the top-k ladder.
    """
    if not isinstance(gaps, dict):
        raise ValueError("gaps must be the dict returned by extreme_gaps")
    top_k_checked = _check_top_k(top_k)
    per_k = {}
    estimates = []
    for k in top_k_checked:
        d_k = gaps.get(k)
        if d_k is None or not _math.isfinite(d_k):
            raise ValueError(f"gap rank {k} is missing or not finite")
        s_k = float(k) * float(d_k)
        per_k[k] = s_k
        estimates.append(s_k)
    scale = float(_np.mean(estimates))
    return {
        "scale_estimate": scale,
        "per_k": per_k,
        "identity": "E[D_k]=s/k",
        "top_k": list(top_k_checked),
    }


def recover_scale(gaps, *, top_k=(1, 2, 3)):
    """Alias for :func:`extreme_gap_identity` returning only the scale."""
    return extreme_gap_identity(gaps, top_k=top_k)["scale_estimate"]


def recover_scale_old_formula(gaps, *, top_k=(1, 2, 3)):
    """Retired raw-gap / exact-finite32 estimator.

    The old formula used s_old = mean(D_{(k)}) which assumes E[D_{(k)}] = s
    (constant in k). Under the corrected identity E[D_{(k)}] = s/k this
    underestimates s by the factor mean(1/k) over the top-k ladder. The
    estimator is retained for regression evidence only and MUST fail
    calibration recovery on manufactured Gumbel-PPP data.
    """
    if not isinstance(gaps, dict):
        raise ValueError("gaps must be the dict returned by extreme_gaps")
    top_k_checked = _check_top_k(top_k)
    estimates = []
    for k in top_k_checked:
        d_k = gaps.get(k)
        if d_k is None or not _math.isfinite(d_k):
            raise ValueError(f"gap rank {k} is missing or not finite")
        estimates.append(float(d_k))
    return float(_np.mean(estimates))


# ----------------------------------------------------------- direct g_eff


def direct_geff(probabilities):
    """Descriptive effective number of choices g_eff = 1 / sum(p^2).

    This is the reciprocal of the Herfindahl index of the softmax
    probabilities. It lies in [1, M] for a length-M probability vector,
    equals M for the uniform distribution and 1 for a delta. The retired
    exponential-over-scale g_eff formula is intentionally NOT implemented
    here; only the direct Herfindahl form is offered.
    """
    array = _np.asarray(probabilities, dtype=float)
    one_dimensional = array.ndim == 1
    if one_dimensional:
        array = array[_np.newaxis, :]
    if array.ndim != 2 or array.shape[1] < 2:
        raise ValueError("probabilities must be a 1D or 2D array with >= 2 columns")
    if not _np.isfinite(array).all() or (array < 0.0).any():
        raise ValueError("probabilities must be finite and non-negative")
    row_sums = array.sum(axis=1)
    if not _np.allclose(row_sums, 1.0, rtol=1.0e-12, atol=1.0e-12):
        raise ValueError("each probability row must sum to one")
    herfindahl = _np.sum(array ** 2, axis=1)
    geff = 1.0 / herfindahl
    return float(geff[0]) if one_dimensional else geff


# ------------------------------------------------------- conditional logit


def conditional_logit_beta(items, *, initial=0.0, max_iter=100, tolerance=1e-10):
    """Newton-Raphson MLE of beta for the conditional logit (softmax) model.

    Reimplements the canonical rough-surface diagnostic from scratch; never
    imports the CANON artifact. Each item is a mapping ``{"scores": array,
    "chosen": int}`` where ``chosen`` is the index of the observed alternative.
    Returns a dict with ``beta``, ``se`` (1/sqrt(Fisher information)),
    ``log_likelihood``, ``n_choices``, ``mean_candidates``, ``converged`` and
    ``iterations``.
    """
    items = list(items)
    if len(items) < 2:
        raise ValueError("conditional logit requires at least two choices")
    prepared = []
    for item in items:
        scores = _np.asarray(item["scores"], dtype=float).reshape(-1)
        chosen = int(item["chosen"])
        if scores.size < 2:
            raise ValueError("each choice item must offer at least two scores")
        if chosen < 0 or chosen >= scores.size:
            raise ValueError("chosen index is out of range")
        if not _np.isfinite(scores).all():
            raise ValueError("scores must be finite")
        prepared.append((scores, chosen))
    if (not isinstance(max_iter, int)) or isinstance(max_iter, bool) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    if not _math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be positive")

    beta = float(initial)
    information = float("nan")
    converged = False
    iterations = 0
    for iteration in range(int(max_iter)):
        iterations = iteration + 1
        gradient = 0.0
        information = 0.0
        for scores, chosen in prepared:
            logits = beta * scores
            maximum = float(_np.max(logits))
            weights = _np.exp(logits - maximum)
            weights /= weights.sum()
            mean = float(weights @ scores)
            gradient += float(scores[chosen] - mean)
            information += float(weights @ ((scores - mean) ** 2))
        if not _math.isfinite(information) or information <= 1.0e-14:
            raise RuntimeError("conditional-logit information vanished")
        step = float(_np.clip(gradient / information, -2.0, 2.0))
        beta += step
        if abs(step) < float(tolerance):
            converged = True
            break
    log_likelihood = 0.0
    for scores, chosen in prepared:
        logits = beta * scores
        maximum = float(_np.max(logits))
        log_likelihood += float(
            logits[chosen] - maximum - _math.log(_np.exp(logits - maximum).sum())
        )
    return {
        "beta": float(beta),
        "se": float(1.0 / _math.sqrt(information)),
        "log_likelihood": float(log_likelihood),
        "n_choices": int(len(prepared)),
        "mean_candidates": float(_np.mean([s.size for s, _ in prepared])),
        "converged": bool(converged),
        "iterations": int(iterations),
    }


# ----------------------------------------------- manufactured Gumbel-PPP


def _spread_cells(raw_cells, grid_size):
    """Greedy spread of ``raw_cells`` to unique cells with min separation
    2 on the circle, preserving the sorted order as far as possible. Always
    feasible for n <= 16."""
    order = _np.argsort(raw_cells, kind="stable")
    assigned = []
    for idx in order:
        cell = int(raw_cells[idx]) % grid_size
        tries = 0
        while any(
            min((cell - a) % grid_size, (a - cell) % grid_size) < 2
            for a in assigned
        ):
            cell = (cell + 1) % grid_size
            tries += 1
            if tries > grid_size:
                break
        assigned.append(cell)
    return sorted(assigned)


def gumbel_ppp_manufactured(n_maxima, scale, *, seed=None, grid_size=32):
    """Manufacture a Gumbel-PPP score profile for sanity tests.

    The descending top-order spacings D_{(k)} of a homogeneous Poisson point
    process on the line (the Renyi representation that underlies the Gumbel
    maximum) are exactly D_{(k)} ~ Exp(rate k/s) with E[D_{(k)}] = s/k for ANY
    finite number of points, so the corrected identity s_hat = mean(k * D_{(k)})
    is exactly unbiased for s. We draw those spacings directly, build the
    descending marks Z_{(k)} = Z_{(k+1)} + D_{(k)} (with a Gumbel anchor for the
    top mark), and place them at min-separated cells of a length-``grid_size``
    profile, filling the remaining cells with a constant strictly below every
    mark so the mark cells are exactly the strict circular local maxima.

    Routing the returned ``values`` through :func:`extract_score_gaps` with
    ``standardize=False`` and then :func:`extreme_gap_identity` recovers
    ``scale`` unbiasedly through the full production extraction path (F6: no
    shortcut). ``circular_cluster_maxima`` on ``values`` with
    ``min_separation=2`` reproduces ``grid_cells`` exactly.

    The retired positional-circle / fixed-circumference Dirichlet regime is
    intentionally removed: the EVT statistic lives in score space.
    """
    if (not isinstance(n_maxima, int)) or isinstance(n_maxima, bool) or n_maxima < 2:
        raise ValueError("n_maxima must be an integer >= 2")
    if (not isinstance(scale, (int, float))) or isinstance(scale, bool):
        raise ValueError("scale must be a number")
    if not _math.isfinite(scale) or scale <= 0.0:
        raise ValueError("scale must be positive and finite")
    if (not isinstance(grid_size, int)) or isinstance(grid_size, bool) or grid_size < 4:
        raise ValueError("grid_size must be an integer >= 4")
    if n_maxima > grid_size // 2:
        raise ValueError("n_maxima must not exceed grid_size // 2 for min_separation=2")
    if seed is not None and (
        (not isinstance(seed, int)) or isinstance(seed, bool) or seed < 0
    ):
        raise ValueError("seed must be a non-negative integer or None")
    rng = _np.random.default_rng(seed)
    n = int(n_maxima)
    s = float(scale)
    # Renyi spacings: D_{(k)} ~ Exp(scale s/k) for k = 1 .. n-1. The top mark is
    # anchored by a Gumbel(loc=s*log(n), scale=s) draw (the max of n iid
    # Exp(s)); only the spacings matter for the identity, the anchor just fixes
    # the absolute level so the low fill sits below every mark.
    ks = _np.arange(1, n, dtype=float)
    spacings = rng.exponential(scale=s / ks)  # D_{(1)} .. D_{(n-1)}
    top = float(rng.gumbel(loc=s * _math.log(n), scale=s))
    descending = _np.empty(n, dtype=float)
    descending[0] = top
    descending[1:] = top - _np.cumsum(spacings)
    marks = descending.copy()
    # Spread the marks across min-separated cells from a random permutation so
    # the cluster-maxima pick reproduces them.
    perm = rng.permutation(grid_size)
    cells = sorted(int(c) for c in perm[:n])
    cells = _spread_cells(_np.array(cells, dtype=float), grid_size)
    fill = float(descending.min()) - 10.0
    values = _np.full(grid_size, fill, dtype=float)
    # cells are sorted ascending; assign marks (any order works, the extractor
    # re-sorts) but keep marks aligned to the sorted cell list for determinism.
    values[cells] = marks
    return {
        "values": values,
        "marks": marks,
        "spacings": spacings,
        "grid_cells": _np.array(cells, dtype=int),
        "n_maxima": n,
        "scale": s,
        "grid_size": int(grid_size),
    }


# ----------------------------------------------- finite-M calibration


def finite_m_calibration(
    parent_scales,
    *,
    n_maxima_counts=None,
    top_k=(1, 2, 3),
    n_resamples=5000,
    seed=20260804,
):
    """Honestly named finite-M parent bootstrap of the corrected-identity scale.

    The corrected Gumbel-PPP identity E[D_{(k)}] = s/k is unbiased for s on the
    line, so there is no finite-M *bias* to remove in score space; the only
    finite-M effect is the *variance* of the per-parent scale estimate, which
    this calibration quantifies with a parent-level nonparametric bootstrap
    percentile interval for the mean scale. No Dirichlet-on-circle "bias
    removal" is claimed: that argument applied to the retired positional-circle
    gaps and does not transfer to score-space spacings.

    A provisional, clearly labelled ``interim_finite_m_rank_adjustment`` is
    reported as a heuristic rank-based divisor built from the mean cluster-maxima
    count. It is NOT a calibrated bias correction; it is retained only as a
    transparent diagnostic and must not be over-interpreted as removing bias.

    ``parent_scales`` are the per-parent corrected-identity scale estimates
    (the parents that cleared the min_clusters gate). ``n_maxima_counts`` is the
    matching per-parent cluster-maxima count used for the interim diagnostic.
    """
    scales = _np.asarray(parent_scales, dtype=float).reshape(-1)
    if scales.size == 0:
        raise ValueError("parent_scales must be non-empty")
    if not _np.isfinite(scales).all():
        raise ValueError("parent_scales must be finite")
    top_k_checked = _check_top_k(top_k)
    boot = parent_bootstrap(scales, n_resamples=n_resamples, seed=seed)
    if n_maxima_counts is not None:
        counts = _np.asarray(n_maxima_counts, dtype=float).reshape(-1)
        if counts.size != scales.size:
            raise ValueError("n_maxima_counts must align with parent_scales")
        mean_n = float(counts.mean())
    else:
        mean_n = float("nan")
    # Interim rank diagnostic: the harmonic rank factor mean over top-k of
    # (H_N - H_{k-1})/k would be the positional-circle correction; it is
    # reported ONLY as a labelled interim heuristic, not applied to the scale.
    interim = {}
    if _math.isfinite(mean_n) and mean_n >= 1.0:
        h_n = _harmonic(int(round(mean_n)))
        for k in top_k_checked:
            interim[k] = float((h_n - _harmonic(k - 1)) / float(k))
    else:
        for k in top_k_checked:
            interim[k] = float("nan")
    return {
        "naive_scale_estimate": float(scales.mean()),
        "bootstrap_ci_low": float(boot["ci_low"]),
        "bootstrap_ci_high": float(boot["ci_high"]),
        "n_parents": int(scales.size),
        "mean_n_maxima": mean_n,
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "interim_finite_m_rank_adjustment": interim,
        "interim_is_calibrated_bias_correction": False,
        "identity": "E[D_k]=s/k (parent bootstrap, no bias removal claimed)",
    }


# ----------------------------------------------- matched-spectrum control


def matched_spectrum_control(profiles, *, seed=20260804):
    """Phase-randomised surrogate with the same circular power spectrum.

    The control is constructed by replacing the circular Fourier phases of
    each profile with independent uniform draws while keeping the amplitudes
    intact, so the mean circular power spectrum is preserved exactly. This is
    a standard matched-spectrum control used to verify that EVT statistics
    are not driven by the spectrum alone.
    """
    array = _np.asarray(profiles, dtype=float)
    if array.ndim != 2:
        raise ValueError("profiles must be a 2D array (parents x offsets)")
    n_parents, n_offsets = array.shape
    if n_offsets < 2:
        raise ValueError("profiles must have at least two offsets")
    if not _np.isfinite(array).all():
        raise ValueError("profiles must be finite")
    if (not isinstance(seed, int)) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    rng = _np.random.default_rng(int(seed))
    control = _np.empty_like(array)
    for i in range(n_parents):
        row = array[i]
        spectrum = _np.fft.rfft(row)
        amplitudes = _np.abs(spectrum)
        n_phases = spectrum.size
        phases = _np.exp(
            1j * rng.uniform(0.0, 2.0 * _math.pi, size=n_phases)
        )
        # The DC and (for even-length) Nyquist components must remain real so
        # the inverse rfft produces a real signal.
        phases[0] = 1.0
        if n_offsets % 2 == 0 and n_phases > 1:
            phases[-1] = 1.0
        control[i] = _np.fft.irfft(amplitudes * phases, n=n_offsets)
    return control


# ----------------------------------------------- parent-only bootstrap


def parent_bootstrap(values, *, n_resamples=10000, seed=20260804):
    """Parent-only nonparametric bootstrap percentile interval for the mean."""
    array = _np.asarray(values, dtype=float).reshape(-1)
    if array.size == 0:
        raise ValueError("values must be non-empty")
    if not _np.isfinite(array).all():
        raise ValueError("values must be finite")
    if (not isinstance(n_resamples, int)) or isinstance(
        n_resamples, bool
    ) or n_resamples <= 0:
        raise ValueError("n_resamples must be a positive integer")
    if (not isinstance(seed, int)) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    generator = _np.random.default_rng(int(seed))
    indices = generator.integers(0, array.size, size=(int(n_resamples), array.size))
    estimates = array[indices].mean(axis=1)
    low, high = _np.percentile(estimates, [2.5, 97.5])
    return {
        "estimate": float(array.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "n_parents": int(array.size),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
    }


# ----------------------------------------------- LOPO model comparison


def lopo_model_comparison(profiles, *, scale_true=None):
    """Leave-one-parent-out model comparison: corrected identity vs old formula.

    Each row of ``profiles`` is ``(D_{(1)}, D_{(2)}, D_{(3)}, n_maxima)``. For
    every parent we fit the scale s on the remaining parents using both the
    corrected identity (s = mean(k * D_{(k)})) and the retired raw-gap formula
    (s_old = mean(D_{(k)})), then predict the held-out parent's scale and
    report the mean absolute error against ``scale_true``.
    """
    array = _np.asarray(profiles, dtype=float)
    if array.ndim != 2 or array.shape[1] != 4:
        raise ValueError("profiles must be a 2D array with columns D1, D2, D3, n_maxima")
    if not _np.isfinite(array).all():
        raise ValueError("profiles must be finite")
    if scale_true is not None:
        scale_true = float(scale_true)
        if not _math.isfinite(scale_true) or scale_true <= 0.0:
            raise ValueError("scale_true must be positive and finite")
    n_parents = array.shape[0]
    if n_parents < 2:
        raise ValueError("lopo requires at least two parents")
    top_k = (1, 2, 3)
    corrected_errors = []
    old_errors = []
    for held in range(n_parents):
        mask = _np.ones(n_parents, dtype=bool)
        mask[held] = False
        train = array[mask]
        d_train = train[:, :3]
        # corrected: s = mean over k of k * D_{(k)} averaged across train parents
        s_corrected = float(
            _np.mean([k * d_train[:, k - 1].mean() for k in top_k])
        )
        s_old = float(_np.mean([d_train[:, k - 1].mean() for k in top_k]))
        if scale_true is not None:
            corrected_errors.append(abs(s_corrected - scale_true))
            old_errors.append(abs(s_old - scale_true))
    if scale_true is None:
        return {
            "n_parents": int(n_parents),
            "corrected": {"lopo_mean_abs_error": float("nan")},
            "old_formula": {"lopo_mean_abs_error": float("nan")},
        }
    return {
        "n_parents": int(n_parents),
        "corrected": {
            "lopo_mean_abs_error": float(_np.mean(corrected_errors)),
            "per_parent_abs_error": [float(e) for e in corrected_errors],
        },
        "old_formula": {
            "lopo_mean_abs_error": float(_np.mean(old_errors)),
            "per_parent_abs_error": [float(e) for e in old_errors],
        },
    }


# ----------------------------------------------- zero-run guard


def assert_zero_new_runs(n_new_proposals, aqs_rows_written):
    """Reject any non-zero or non-integer new-proposal / AQS-row count."""
    def _ok(value):
        if isinstance(value, bool):
            return False
        if isinstance(value, _np.integer):
            return int(value) == 0
        if isinstance(value, int):
            return value == 0
        return False  # reject floats and any other type
    if not _ok(n_new_proposals) or not _ok(aqs_rows_written):
        raise ValueError(
            "n_new_proposals and aqs_rows_written must both be integer zero"
        )
    return None
