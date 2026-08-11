"""Selector-quality and dose campaign for the confirmed plane edit.

Only the score and edit dose vary here.  Candidate geometry, arm centres, the
matched-shell edit, shear phenotype, placement error, capture tolerance, and
band-family bookkeeping are delegated to :mod:`codimension.selectors.planesel`.
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
from statistics import NormalDist
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from codimension.audit.geomplane import (
    analyze_read,
    bootstrap_parent_mean,
    geometric_particle_fields,
    partial_spearman,
    plane_read_for_map,
    propensity_validation,
)
from codimension.engine.prepare import prepare_parent
from codimension.instruments.thermal import (
    PropensityConfig,
    _spectral_decomposition,
    build_hessian,
)
from codimension.perturb.controllability import _reference_worker, local_mean_at_centres
from codimension.perturb.placement import FLOW_WINDOW, edit_target_norm
from codimension.selectors import planesel

SOFT_MODE_K = (10, 25, 50, 100, 250)
DOSE_GRID = (0.35, 0.70, 1.40, 2.80)
FRESH_SEED0 = 1_100_000
MIN_GLASSES = 30
DEFAULT_MAX_WORKERS = 6

BASE_SELECTOR = "propensity"
COMBINATION_COMPONENTS = (
    "propensity",
    "soft50",
    "voronoi_free_area",
    "coordination_number",
)
COMBINATION_RULE = (
    "unweighted sum of within-glass population z scores (ddof=0) over candidate "
    "planes for full propensity, soft50, Voronoi free area, and negative "
    "coordination; every component has weight +1"
)
SELECTOR_ORDER = (
    BASE_SELECTOR,
    *(f"soft{k}" for k in SOFT_MODE_K),
    "voronoi_free_area",
    "coordination_number",
    "combined",
)
SELECTOR_PROVENANCE = {
    BASE_SELECTOR: planesel.SOFTNESS_FIELD,
    **{f"soft{k}": f"soft_mode_trace_k{k}" for k in SOFT_MODE_K},
    "voronoi_free_area": "voronoi_free_area",
    "coordination_number": "negative_coordination_number",
    "combined": "declared_combined_plane_score",
}

# The requested 26.7/13.3/13.3 baseline is the confirmed incumbent-family-only
# artifact.  Both canonical families are still scored by rank_planes.
ELIGIBLE_FAMILIES = ("reference",)
HITRATE_ARMS = (planesel.TREATMENT_ARM, planesel.ANTI_ARM)
PRIMARY_ENDPOINT = "captured"
CI_CONFIDENCE = 0.95
BASELINE_HIT_RATE = 0.267
BASELINE_RHO = 0.242
BASELINE_RHO_TOL = 0.02

__all__ = [
    "ARM_BINDING_COLUMNS",
    "BASELINE_HIT_RATE",
    "BASELINE_RHO",
    "BASELINE_RHO_TOL",
    "BASE_SELECTOR",
    "CI_CONFIDENCE",
    "COMBINATION_COMPONENTS",
    "COMBINATION_RULE",
    "DEFAULT_MAX_WORKERS",
    "DOSE_GRID",
    "ELIGIBLE_FAMILIES",
    "FRESH_SEED0",
    "HITRATE_ARMS",
    "MIN_GLASSES",
    "PRIMARY_ENDPOINT",
    "SELECTOR_ORDER",
    "SELECTOR_PROVENANCE",
    "SOFT_MODE_K",
    "_hitrate_arm",
    "hitrate_arm_batch",
    "baseline_gate",
    "build_fresh_payload",
    "build_selector_rankings",
    "choose_best_selector",
    "expected_arm_binding",
    "hit_rate_summary",
    "make_reference_job",
    "payload_provenance_digest",
    "regenerate_retrospective_parent",
    "retrospective_summary",
    "selector_particle_fields",
    "soft_mode_traces_from_eigensystem",
    "spectral_softness_fields",
    "validate_arm_binding",
    "validate_selector_provenance",
    "validate_stored_propensity",
    "wilson_interval",
    "zscore_plane_components",
]


def _validate_k_values(k_values: Iterable[int], n_available: int) -> tuple[int, ...]:
    values = tuple(int(k) for k in k_values)
    if not values or len(set(values)) != len(values):
        raise ValueError("k_values must be a non-empty sequence of unique integers")
    if any(k < 1 or k > int(n_available) for k in values):
        raise ValueError(
            f"each k must lie in [1, {int(n_available)}], got {values}"
        )
    return values


def soft_mode_traces_from_eigensystem(
    eigenvalues,
    eigenvectors,
    k_values: Sequence[int] = SOFT_MODE_K,
    *,
    keep=None,
    kT: float = 1.0,
) -> dict[int, np.ndarray]:
    """Per-particle traces from exactly the softest ``k`` retained modes.

    Modes are ordered by ascending eigenvalue after applying ``keep``.  The
    trace is ``kT * sum_m (v_x^2 + v_y^2) / lambda_m``.  This pure function is
    also the unit-test seam that makes the exact number of used modes auditable
    on a synthetic known spectrum.
    """

    values = np.asarray(eigenvalues, dtype=np.float64).reshape(-1)
    vectors = np.asarray(eigenvectors, dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape != (len(values), len(values)):
        raise ValueError("eigenvectors must be square and match eigenvalues")
    if len(values) % 2:
        raise ValueError("a 2D particle eigensystem must have an even dimension")
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(vectors)):
        raise ValueError("eigensystem must be finite")
    if not math.isfinite(float(kT)) or float(kT) <= 0.0:
        raise ValueError("kT must be positive and finite")

    retained = np.ones(len(values), dtype=bool) if keep is None else np.asarray(keep, dtype=bool)
    if retained.shape != values.shape:
        raise ValueError("keep must match eigenvalues")
    indices = np.flatnonzero(retained)
    indices = indices[np.argsort(values[indices], kind="mergesort")]
    if len(indices) == 0 or np.any(values[indices] <= 0.0):
        raise ValueError("every retained eigenvalue must be strictly positive")
    ks = _validate_k_values(k_values, len(indices))

    vx2_plus_vy2 = vectors[0::2, :] ** 2 + vectors[1::2, :] ** 2
    weighted = vx2_plus_vy2[:, indices] / values[indices][None, :]
    cumulative = np.cumsum(weighted, axis=1) * float(kT)
    return {
        k: np.ascontiguousarray(cumulative[:, k - 1], dtype=np.float64)
        for k in ks
    }


def spectral_softness_fields(
    pos,
    diam,
    L: float,
    k_values: Sequence[int] = SOFT_MODE_K,
    *,
    config: PropensityConfig | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Full propensity trace and declared soft-mode truncations from one Hessian."""

    cfg = config or PropensityConfig()
    hessian = build_hessian(pos, diam, float(L))
    values, vectors, keep, diagnostics = _spectral_decomposition(hessian, cfg)
    traces = soft_mode_traces_from_eigensystem(
        values, vectors, k_values, keep=keep, kT=cfg.kT
    )
    all_k = int(np.count_nonzero(keep))
    full = soft_mode_traces_from_eigensystem(
        values, vectors, (all_k,), keep=keep, kT=cfg.kT
    )[all_k]
    fields = {BASE_SELECTOR: full}
    fields.update({f"soft{k}": traces[int(k)] for k in k_values})
    meta = {
        "n_modes_total": int(len(values)),
        "n_modes_retained": all_k,
        "k_values": [int(k) for k in k_values],
        "spectrum": diagnostics,
    }
    return fields, meta


def selector_particle_fields(
    pos,
    diam,
    L: float,
    k_values: Sequence[int] = SOFT_MODE_K,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """All declared particle fields, with every score oriented higher=softer."""

    spectral, meta = spectral_softness_fields(pos, diam, L, k_values)
    geometric = geometric_particle_fields(pos, diam, float(L))
    spectral["voronoi_free_area"] = np.ascontiguousarray(
        geometric["voronoi_free_area"], dtype=np.float64
    )
    # Coordination was prospectively validated with a negative rho.  Negating
    # before integration makes every selector obey one high=soft convention.
    spectral["coordination_number"] = np.ascontiguousarray(
        -geometric["coordination_number"], dtype=np.float64
    )
    expected = set(SELECTOR_ORDER) - {"combined"}
    if set(spectral) != expected:
        raise RuntimeError(
            f"selector field inventory drifted: {sorted(spectral)} != {sorted(expected)}"
        )
    for name, field in spectral.items():
        values = np.asarray(field, dtype=np.float64).reshape(-1)
        if values.shape != (len(pos),) or not np.all(np.isfinite(values)):
            raise RuntimeError(f"selector {name!r} did not produce one finite value per particle")
    return spectral, meta


def _rerank(frame: pd.DataFrame, score) -> pd.DataFrame:
    out = frame.copy()
    out["plane_score"] = np.asarray(score, dtype=np.float64)
    finite = np.isfinite(out["plane_score"].to_numpy(dtype=float))
    out = pd.concat(
        [
            out[finite].sort_values(
                ["plane_score", "family", "offset_index"],
                ascending=[False, True, True],
                kind="mergesort",
            ),
            out[~finite],
        ],
        ignore_index=True,
    )
    ranks = np.full(len(out), -1, dtype=int)
    ranks[: int(finite.sum())] = np.arange(1, int(finite.sum()) + 1)
    out["rank"] = ranks
    out["n_candidate_planes"] = int(finite.sum())
    return out


def zscore_plane_components(
    components: Mapping[str, Sequence[float]],
    *,
    component_order: Sequence[str] = COMBINATION_COMPONENTS,
) -> np.ndarray:
    """Declared deterministic combination: equal-weight population z-score sum."""

    if tuple(component_order) != COMBINATION_COMPONENTS:
        raise ValueError(
            "component_order is frozen at the declared COMBINATION_COMPONENTS"
        )
    if set(components) != set(component_order):
        raise ValueError("components must contain exactly the declared component names")
    arrays = [np.asarray(components[name], dtype=np.float64).reshape(-1) for name in component_order]
    if len({len(a) for a in arrays}) != 1 or not arrays or not np.all(
        [np.all(np.isfinite(a)) for a in arrays]
    ):
        raise ValueError("components must be finite vectors of one shared length")
    z = []
    for name, values in zip(component_order, arrays, strict=True):
        scale = float(values.std(ddof=0))
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"component {name!r} has zero or non-finite spread")
        z.append((values - float(values.mean())) / scale)
    return np.sum(np.vstack(z), axis=0)


def build_selector_rankings(
    payload: Mapping[str, Any],
    particle_fields: Mapping[str, np.ndarray],
) -> dict[str, pd.DataFrame]:
    """Rank the frozen candidate planes for every declared selector."""

    required = set(SELECTOR_ORDER) - {"combined"}
    if set(particle_fields) != required:
        raise ValueError(
            f"particle_fields must contain exactly {sorted(required)}"
        )
    rankings: dict[str, pd.DataFrame] = {}
    for name in SELECTOR_ORDER:
        if name == "combined":
            continue
        ranked = planesel.rank_planes(
            payload["pos"],
            payload["diam"],
            float(payload["L"]),
            particle_fields[name],
            nhat_ref=payload["nhat_ref"],
            period_ref=float(payload["period_ref"]),
            gamma=float(payload["gamma_field"]),
            halfwidth=planesel.DEFAULT_HALFWIDTH,
            n_offsets=planesel.N_OFFSETS,
        )
        ranked["selector"] = name
        ranked["selector_field"] = SELECTOR_PROVENANCE[name]
        rankings[name] = ranked

    key = ["family", "offset_index"]
    base = rankings[BASE_SELECTOR].sort_values(key).reset_index(drop=True)
    parts: dict[str, np.ndarray] = {}
    combined_frame = base.copy()
    for name in COMBINATION_COMPONENTS:
        block = rankings[name].sort_values(key).reset_index(drop=True)
        if not block[key].equals(base[key]):
            raise RuntimeError(f"candidate geometry drifted for selector {name}")
        values = block["plane_score"].to_numpy(dtype=np.float64)
        parts[name] = values
        combined_frame[f"component_{name}"] = values
    combined = zscore_plane_components(parts)
    combined_frame = _rerank(combined_frame, combined)
    combined_frame["selector"] = "combined"
    combined_frame["selector_field"] = SELECTOR_PROVENANCE["combined"]
    combined_frame["combination_rule"] = COMBINATION_RULE
    rankings["combined"] = combined_frame

    if tuple(rankings) != SELECTOR_ORDER:
        raise RuntimeError("selector ranking order drifted from declaration")
    return rankings


def make_reference_job(
    index: int,
    *,
    seed0: int = FRESH_SEED0,
    n: int = 1024,
    T_prep: float = 0.07,
    n_sweeps: int = 100_000,
    n_tiles: int = 36,
    dose: float = 0.70,
    gamma_max: float = 0.20,
    dgamma: float = 1e-4,
    ftol: float = 1e-10,
    flow_window=FLOW_WINDOW,
    r_pert: float = planesel.CAMPAIGN_R_PERT,
    n_score_sites: int = 256,
    stepper: str = "fire",
) -> tuple:
    """The exact `_reference_worker` job used by the confirmed campaign.

    ``stepper`` is the AQS minimizer for the unedited reference shear and
    defaults to ``"fire"``, so the job this returns is unchanged unless a caller
    asks otherwise.
    """

    i = int(index)
    seed = int(seed0 + 1013 * i)
    return (
        i,
        int(n),
        float(T_prep),
        seed,
        int(n_sweeps),
        max(int(n_sweeps) // 5, 200),
        float(gamma_max),
        float(dgamma),
        float(ftol),
        tuple(float(x) for x in flow_window),
        float(dose),
        float(r_pert),
        int(n_tiles),
        int(seed + 500_000),
        planesel.SOFTNESS_FIELD,
        int(n_score_sites),
        str(stepper),
    )


#: The plane fields that define WHICH plane an arm was edited on.  A swap or a
#: relabel changes at least one of them, so they are what the digest hashes.
_PLANE_DIGEST_FIELDS = (
    "family",
    "is_reference_family",
    "normal_x",
    "normal_y",
    "period",
    "offset",
    "plane_score",
    "rank",
    "n_in_slab",
    "n_candidate_planes",
    "angle_to_ref_deg",
)
_RANKING_DIGEST_FIELDS = (
    "family",
    "offset_index",
    "normal_x",
    "normal_y",
    "period",
    "offset",
    "plane_score",
    "rank",
)


def _digest_scalar(value: Any) -> Any:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return repr(float(value))
    return str(value)


def _plane_digest_record(plane: Mapping[str, Any]) -> dict[str, Any]:
    missing = sorted(set(_PLANE_DIGEST_FIELDS) - set(plane))
    if missing:
        raise ValueError(f"selected plane is missing digest fields: {missing}")
    return {name: _digest_scalar(plane[name]) for name in _PLANE_DIGEST_FIELDS}


def _ranking_digest_records(ranked: Any) -> list[dict[str, Any]]:
    frame = pd.DataFrame(ranked)
    missing = sorted(set(_RANKING_DIGEST_FIELDS) - set(frame))
    if missing:
        raise ValueError(f"selector ranking is missing digest columns: {missing}")
    ordered = frame.sort_values(
        ["family", "offset_index"], kind="mergesort"
    ).reset_index(drop=True)
    return [
        {name: _digest_scalar(record[name]) for name in _RANKING_DIGEST_FIELDS}
        for record in ordered[list(_RANKING_DIGEST_FIELDS)].to_dict("records")
    ]


def payload_provenance_digest(payload: Mapping[str, Any]) -> str:
    """Deterministic content digest binding one payload to its arm rows.

    Covers parent and configuration identity, both seeds, the frozen geometry,
    every selector's candidate ranking, and the selected high/low planes with
    their centres and per-arm plane records.  Swapping or relabelling any of
    those changes the digest, so a row can never be reused under a payload it
    was not produced from.
    """

    try:
        identity = {
            "parent_index": int(payload["parent_index"]),
            "parent_id": str(payload["parent_id"]),
            "parent_seed": int(payload["parent_seed"]),
            "edit_seed": int(payload["edit_seed"]),
            "n": int(payload["n"]),
            "T_prep": repr(float(payload["T_prep"])),
            "L": repr(float(payload["L"])),
            "gamma_field": repr(float(payload["gamma_field"])),
            "nhat_ref": [
                repr(float(x))
                for x in np.asarray(payload["nhat_ref"], dtype=np.float64).reshape(-1)
            ],
            "period_ref": repr(float(payload["period_ref"])),
            "offset_ref": repr(float(payload["offset_ref"])),
        }
        frozen = {
            "halfwidth": repr(float(payload["halfwidth"])),
            "n_offsets": int(payload["n_offsets"]),
            "eligible_families": list(ELIGIBLE_FAMILIES),
            "selector_order": list(SELECTOR_ORDER),
            "selector_provenance": dict(SELECTOR_PROVENANCE),
            "arms": list(HITRATE_ARMS),
            "combination_components": list(COMBINATION_COMPONENTS),
            "combination_rule": COMBINATION_RULE,
        }
        conditions: dict[str, Any] = {}
        for selector in SELECTOR_ORDER:
            condition = payload["hitrate_conditions"][selector]
            selection = condition["selection"]
            conditions[selector] = {
                "ranking": _ranking_digest_records(
                    payload["hitrate_rankings"][selector]
                ),
                "selection": {
                    end: _plane_digest_record(selection[end])
                    for end in ("high", "low")
                },
                "centers": {
                    arm: [
                        repr(float(x))
                        for x in np.asarray(
                            condition["centers"][arm], dtype=np.float64
                        ).reshape(-1)
                    ]
                    for arm in HITRATE_ARMS
                },
                "arm_plane": {
                    arm: _plane_digest_record(condition["arm_plane"][arm])
                    for arm in HITRATE_ARMS
                },
            }
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"payload cannot be digested for provenance: {exc}") from exc

    body = {
        "schema_version": 1,
        "identity": identity,
        "frozen": frozen,
        "conditions": conditions,
    }
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


#: Every column a fresh arm row carries so it can be re-checked against the
#: payload and the request it claims to come from.
ARM_BINDING_COLUMNS = (
    "payload_digest",
    "parent_index",
    "parent_seed",
    "selected_plane_normal_x",
    "selected_plane_normal_y",
    "selected_plane_period",
    "selected_plane_offset",
    "ref_gamma_requested",
    "condition_id",
    "expected_target_norm",
)


def expected_arm_binding(
    payload: Mapping[str, Any],
    selector: str,
    arm: str,
    dose: float,
    *,
    ref_gamma: float,
    r_pert: float,
    digest: str | None = None,
) -> dict[str, Any]:
    """The binding receipts a row for this payload and request must carry."""

    if str(selector) not in SELECTOR_ORDER:
        raise ValueError(f"unknown selector {selector!r}")
    if str(arm) not in HITRATE_ARMS:
        raise ValueError(f"unknown hit-rate arm {arm!r}")
    plane = payload["hitrate_conditions"][str(selector)]["arm_plane"][str(arm)]
    return {
        "payload_digest": (
            str(digest) if digest is not None else payload_provenance_digest(payload)
        ),
        "parent_index": int(payload["parent_index"]),
        "parent_seed": int(payload["parent_seed"]),
        "selected_plane_normal_x": float(plane["normal_x"]),
        "selected_plane_normal_y": float(plane["normal_y"]),
        "selected_plane_period": float(plane["period"]),
        "selected_plane_offset": float(plane["offset"]),
        "ref_gamma_requested": float(ref_gamma),
        "condition_id": f"{selector}_dose_{float(dose):.2f}",
        "expected_target_norm": float(edit_target_norm(float(dose), float(r_pert))),
    }


def validate_arm_binding(
    rows: pd.DataFrame,
    payloads: Sequence[Mapping[str, Any]],
    selector_doses: Sequence[tuple[str, float]],
    *,
    ref_gamma: float,
    r_pert: float,
) -> None:
    """Fail closed unless every row still matches its payload and request."""

    missing = sorted((set(ARM_BINDING_COLUMNS) | {"target_norm"}) - set(rows))
    if missing:
        raise ValueError(f"arm rows are missing payload binding columns: {missing}")
    by_parent = {str(payload["parent_id"]): payload for payload in payloads}
    digests = {
        parent: payload_provenance_digest(payload)
        for parent, payload in by_parent.items()
    }
    requested = {(str(selector), float(dose)) for selector, dose in selector_doses}
    for record in rows.to_dict("records"):
        parent = str(record["parent_id"])
        payload = by_parent.get(parent)
        if payload is None:
            raise ValueError(
                f"arm row payload binding names unknown parent {parent!r}"
            )
        condition = (str(record["selector"]), float(record["dose"]))
        if condition not in requested:
            raise ValueError(
                "arm row payload binding names an unrequested selector/dose"
            )
        expected = expected_arm_binding(
            payload,
            str(record["selector"]),
            str(record["arm"]),
            float(record["dose"]),
            ref_gamma=ref_gamma,
            r_pert=r_pert,
            digest=digests[parent],
        )
        for name, value in expected.items():
            observed = record[name]
            same = (
                float(observed) == value
                if isinstance(value, float)
                else (
                    int(observed) == value
                    if isinstance(value, int)
                    else str(observed) == value
                )
            )
            if not same:
                raise ValueError(
                    f"arm row payload binding disagrees on {name!r} for parent {parent}"
                )
        if float(record["target_norm"]) != expected["expected_target_norm"]:
            raise ValueError(
                f"arm row payload binding disagrees on 'target_norm' for parent {parent}"
            )


def build_fresh_payload(base_job: tuple) -> dict[str, Any]:
    """Prepare one fresh glass and precompute every selector without extra shears."""

    payload = _reference_worker(base_job)
    fields, spectral_meta = selector_particle_fields(
        payload["pos"], payload["diam"], float(payload["L"])
    )
    rankings = build_selector_rankings(payload, fields)
    conditions: dict[str, dict[str, Any]] = {}
    for name in SELECTOR_ORDER:
        selection = planesel.select_planes(
            rankings[name], eligible_families=ELIGIBLE_FAMILIES
        )
        centers, arm_planes = planesel.arm_centers(payload, selection)
        conditions[name] = {
            "selection": selection,
            "centers": centers,
            "arm_plane": arm_planes,
        }
    payload["hitrate_conditions"] = conditions
    payload["hitrate_rankings"] = rankings
    payload["hitrate_spectral_meta"] = spectral_meta
    payload["halfwidth"] = float(planesel.DEFAULT_HALFWIDTH)
    payload["n_offsets"] = int(planesel.N_OFFSETS)
    return payload


def _hitrate_arm(job: tuple) -> dict[str, Any]:
    """One chosen/low arm with explicit, fail-closed ``ref_gamma`` threading."""

    (
        payload,
        selector,
        arm,
        dose,
        gamma_max,
        dgamma,
        ftol,
        flow_window,
        ref_gamma,
        r_pert,
        stepper,
    ) = job
    selector = str(selector)
    arm = str(arm)
    fw = tuple(float(x) for x in flow_window)
    requested_ref = float(ref_gamma)
    if len(fw) != 2 or requested_ref != fw[0]:
        raise ValueError(
            "ref_gamma must be passed explicitly and equal flow_window[0]"
        )
    if selector not in SELECTOR_ORDER:
        raise ValueError(f"unknown selector {selector!r}")
    if arm not in HITRATE_ARMS:
        raise ValueError(f"unknown hit-rate arm {arm!r}")

    condition = payload["hitrate_conditions"][selector]
    local = dict(payload)
    local["centers"] = condition["centers"]
    local["arm_plane"] = condition["arm_plane"]
    local["selector_variant"] = "incumbent_family_only"
    local["eligible_families"] = ",".join(ELIGIBLE_FAMILIES)
    selected_plane = condition["arm_plane"][arm]
    target_norm = edit_target_norm(float(dose), float(r_pert))
    row = planesel._planesel_arm(
        (
            local,
            arm,
            float(gamma_max),
            float(dgamma),
            float(ftol),
            fw,
            float(dose),
            float(r_pert),
            float(target_norm),
            str(stepper),
        )
    )
    if float(row["ref_gamma"]) != requested_ref:
        raise RuntimeError("inherited shear did not preserve the explicit ref_gamma")
    row.update(
        expected_arm_binding(
            payload,
            selector,
            arm,
            float(dose),
            ref_gamma=requested_ref,
            r_pert=float(r_pert),
        )
    )
    row.update(
        {
            "selector": selector,
            "selector_field": SELECTOR_PROVENANCE[selector],
            "softness_field": SELECTOR_PROVENANCE[selector],
            "ref_gamma_explicit": True,
            "combination_rule": COMBINATION_RULE if selector == "combined" else "",
            "soft_mode_k": (
                int(selector.removeprefix("soft"))
                if selector.startswith("soft")
                else (50 if selector == "combined" else 0)
            ),
        }
    )
    for component in COMBINATION_COMPONENTS:
        row[f"selected_component_{component}"] = float(
            selected_plane.get(f"component_{component}", np.nan)
        )
    return row


def hitrate_arm_batch(job: tuple) -> list[dict[str, Any]]:
    """Run several conditions for one payload, amortising spawn serialization."""

    (
        payload,
        selector_doses,
        gamma_max,
        dgamma,
        ftol,
        flow_window,
        ref_gamma,
        r_pert,
        stepper,
    ) = job
    rows: list[dict[str, Any]] = []
    for selector, dose in selector_doses:
        for arm in HITRATE_ARMS:
            rows.append(
                _hitrate_arm(
                    (
                        payload,
                        str(selector),
                        arm,
                        float(dose),
                        float(gamma_max),
                        float(dgamma),
                        float(ftol),
                        tuple(flow_window),
                        float(ref_gamma),
                        float(r_pert),
                        str(stepper),
                    )
                )
            )
    return rows


def wilson_interval(
    successes: int,
    n: int,
    *,
    confidence: float = CI_CONFIDENCE,
) -> tuple[float, float]:
    """Two-sided Wilson score interval for a binomial proportion."""

    x, total = int(successes), int(n)
    if total < 1 or x < 0 or x > total:
        raise ValueError("require 0 <= successes <= n and n >= 1")
    conf = float(confidence)
    if not 0.0 < conf < 1.0:
        raise ValueError("confidence must lie in (0, 1)")
    z = NormalDist().inv_cdf(0.5 + 0.5 * conf)
    p = x / total
    z2_over_n = z * z / total
    centre = (p + 0.5 * z2_over_n) / (1.0 + z2_over_n)
    radius = (
        z
        * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total))
        / (1.0 + z2_over_n)
    )
    return max(0.0, centre - radius), min(1.0, centre + radius)


def validate_selector_provenance(rows: pd.DataFrame, *, context: str) -> None:
    required = {"selector", "selector_field", "softness_field"}
    missing = sorted(required - set(rows))
    if missing:
        raise ValueError(f"{context} are missing selector provenance columns: {missing}")
    selectors = rows["selector"].astype(str)
    expected = selectors.map(SELECTOR_PROVENANCE)
    if expected.isna().any() or not np.array_equal(
        rows["selector_field"].to_numpy(dtype=object),
        expected.to_numpy(dtype=object),
    ) or not np.array_equal(
        rows["softness_field"].to_numpy(dtype=object),
        expected.to_numpy(dtype=object),
    ):
        raise ValueError(f"{context} contain invalid selector provenance")


def hit_rate_summary(rows: pd.DataFrame) -> pd.DataFrame:
    """One primary-endpoint row per selector/dose condition."""

    required = {
        "selector",
        "selector_field",
        "softness_field",
        "dose",
        "arm",
        "parent_id",
        "captured",
        "capture_chance",
        "abs_placement_error",
        "plane_switched",
        "ref_gamma",
        "flow_window_lo",
        "loc_frac",
        "band_normal_own_x",
        "band_normal_own_y",
        "band_normal_ref_x",
        "band_normal_ref_y",
    }
    missing = sorted(required - set(rows))
    if missing:
        raise ValueError(f"campaign rows are missing columns: {missing}")
    validate_selector_provenance(rows, context="campaign rows")

    output: list[dict[str, Any]] = []
    for (selector, dose), group in rows.groupby(["selector", "dose"], sort=False):
        high = group[group["arm"] == planesel.TREATMENT_ARM].copy()
        low = group[group["arm"] == planesel.ANTI_ARM].copy()
        if high["parent_id"].duplicated().any() or low["parent_id"].duplicated().any():
            raise ValueError("a condition has duplicate arm rows for one glass")
        paired = high[["parent_id", "abs_placement_error"]].merge(
            low[["parent_id", "abs_placement_error"]],
            on="parent_id",
            suffixes=("_high", "_low"),
            validate="one_to_one",
        )
        n_glasses = int(high["parent_id"].nunique())
        if n_glasses != len(high) or len(paired) != n_glasses:
            raise ValueError("each condition must contain one paired row per glass")
        hits = int(high["captured"].astype(bool).sum())
        ci_low, ci_high = wilson_interval(hits, n_glasses)
        normal_cols = [
            "band_normal_own_x",
            "band_normal_own_y",
            "band_normal_ref_x",
            "band_normal_ref_y",
        ]
        output.append(
            {
                "selector": str(selector),
                "selector_field": str(group["selector_field"].iloc[0]),
                "softness_field": str(group["softness_field"].iloc[0]),
                "dose": float(dose),
                "n_glasses": n_glasses,
                "hits": hits,
                "hit_rate": float(hits / n_glasses),
                "ci_low": ci_low,
                "ci_high": ci_high,
                "ci_method": "Wilson score, two-sided 95%",
                "mean_chance": float(high["capture_chance"].mean()),
                "median_abs_error_high": float(
                    paired["abs_placement_error_high"].median()
                ),
                "median_abs_error_low": float(
                    paired["abs_placement_error_low"].median()
                ),
                "paired_median_error_high_minus_low": float(
                    (
                        paired["abs_placement_error_high"]
                        - paired["abs_placement_error_low"]
                    ).median()
                ),
                "n_favouring_high": int(
                    (
                        paired["abs_placement_error_high"]
                        < paired["abs_placement_error_low"]
                    ).sum()
                ),
                "high_plane_switch_rate": float(
                    high["plane_switched"].astype(float).mean()
                ),
                "low_plane_switch_rate": float(
                    low["plane_switched"].astype(float).mean()
                ),
                "localisation_finite_fraction": float(
                    np.isfinite(group["loc_frac"].to_numpy(dtype=float)).mean()
                ),
                "normal_finite_fraction": float(
                    np.isfinite(group[normal_cols].to_numpy(dtype=float)).all(axis=1).mean()
                ),
                "ref_gamma_explicit_fraction": float(
                    group.get(
                        "ref_gamma_explicit",
                        pd.Series(False, index=group.index),
                    )
                    .astype(float)
                    .mean()
                ),
                "ref_gamma_matches_flow_window": bool(
                    np.array_equal(
                        group["ref_gamma"].to_numpy(dtype=float),
                        group["flow_window_lo"].to_numpy(dtype=float),
                    )
                ),
                "mean_total_disp_norm": (
                    float(high["total_disp_norm"].mean())
                    if "total_disp_norm" in high
                    else float("nan")
                ),
                "max_paired_total_disp_norm_difference": (
                    float(
                        np.abs(
                            high.set_index("parent_id")["total_disp_norm"]
                            - low.set_index("parent_id")["total_disp_norm"]
                        ).max()
                    )
                    if "total_disp_norm" in high and "total_disp_norm" in low
                    else float("nan")
                ),
            }
        )
    return pd.DataFrame(output)


def baseline_gate(summary_row: Mapping[str, Any], validation: Mapping[str, Any]) -> dict:
    """Fail-closed gate that must pass before selector or dose exploration."""

    plane = validation["plane"]["raw"]
    rho = float(plane["rho"])
    n = int(summary_row["n_glasses"])
    hits = int(summary_row["hits"])
    exact_p = float(binomtest(hits, n, BASELINE_HIT_RATE).pvalue)
    checks = {
        "stored_validation_passed": bool(validation["passed"]),
        "stored_plane_rho_near_0.242": bool(abs(rho - BASELINE_RHO) <= BASELINE_RHO_TOL),
        "stored_plane_rho_ci_above_zero": bool(float(plane["ci_low"]) > 0.0),
        "fresh_hit_rate_consistent_with_0.267": bool(exact_p >= 0.05),
        "at_least_30_glasses": bool(n >= MIN_GLASSES),
        "localisation_all_finite": bool(
            float(summary_row["localisation_finite_fraction"]) == 1.0
        ),
        "normals_all_finite": bool(float(summary_row["normal_finite_fraction"]) == 1.0),
        "ref_gamma_explicit_on_every_row": bool(
            float(summary_row["ref_gamma_explicit_fraction"]) == 1.0
        ),
        "ref_gamma_matches_flow_window": bool(
            summary_row["ref_gamma_matches_flow_window"]
        ),
    }
    return {
        "passed": bool(all(checks.values())),
        "checks": checks,
        "baseline_exact_binomial_p_vs_0.267": exact_p,
        "baseline_hit_rate": float(summary_row["hit_rate"]),
        "stored_plane_rho": rho,
    }


def choose_best_selector(selector_summary: pd.DataFrame) -> str:
    """Apply the declared hit-count/error/declaration-order rule."""

    dose_rows = selector_summary[
        np.isclose(selector_summary["dose"].to_numpy(dtype=float), 0.70)
    ].copy()
    if set(dose_rows["selector"].astype(str)) != set(SELECTOR_ORDER):
        raise ValueError("selector summary does not contain the complete dose-0.70 axis")
    if len(dose_rows) != len(SELECTOR_ORDER) or dose_rows["selector"].duplicated().any():
        raise ValueError("selector summary must contain exactly one dose-0.70 row per selector")
    order = {name: i for i, name in enumerate(SELECTOR_ORDER)}
    dose_rows["_order"] = dose_rows["selector"].map(order)
    dose_rows = dose_rows.sort_values(
        ["hits", "median_abs_error_high", "_order"],
        ascending=[False, True, True],
        kind="mergesort",
    )
    return str(dose_rows.iloc[0]["selector"])


def validate_stored_propensity(root) -> dict[str, Any]:
    """Official +0.242 validation using the existing stored map estimator."""

    root = pathlib.Path(root)
    result = propensity_validation(
        pd.read_parquet(root / "results" / "controllability_map.parquet"),
        pd.read_parquet(root / "results" / "controllability_incumbent_scores.parquet"),
    )
    result = dict(result)
    result.pop("frame", None)
    return result


def regenerate_retrospective_parent(job: tuple) -> pd.DataFrame:
    """Rebuild one map parent and score its 36 interventions with every field."""

    map_block, grid_block, n_sweeps = job
    first = map_block.iloc[0]
    record = prepare_parent(
        n=int(first["n"]),
        T_prep=float(first["T_prep"]),
        seed=int(first["parent_seed"]),
        n_sweeps_equil=int(n_sweeps),
        n_sweeps_prod=max(int(n_sweeps) // 5, 200),
    )
    if str(record["parent_id"]) != str(first["parent_id"]):
        raise RuntimeError("regenerated parent identity does not match the map")
    fields, _ = selector_particle_fields(record["pos"], record["diam"], record["L"])
    sites = grid_block[["site_x", "site_y"]].to_numpy(dtype=np.float64)
    out = map_block.copy()
    for name, field in fields.items():
        local = local_mean_at_centres(
            field,
            record["pos"],
            float(record["L"]),
            sites,
            float(first["r_pert"]),
        )
        out[f"retro_{name}"] = plane_read_for_map(
            map_block,
            grid_block,
            local,
            halfwidth=planesel.DEFAULT_HALFWIDTH,
        )
    combined_parts = {
        name: out[f"retro_{name}"].to_numpy(dtype=np.float64)
        for name in COMBINATION_COMPONENTS
    }
    out["retro_combined"] = zscore_plane_components(combined_parts)
    return out


def _partial_parent_summary(
    frame: pd.DataFrame,
    score: str,
    outcome: str,
    covariate: str,
) -> dict[str, Any]:
    values: list[float] = []
    dropped = 0
    for _, group in frame.groupby("parent_index", sort=True):
        rho = partial_spearman(
            group[score].to_numpy(dtype=float),
            group[outcome].to_numpy(dtype=float),
            group[covariate].to_numpy(dtype=float),
        )
        if math.isfinite(rho):
            values.append(float(rho))
        else:
            dropped += 1
    summary = bootstrap_parent_mean(np.asarray(values, dtype=float))
    summary["n_parents_dropped_degenerate"] = int(dropped)
    return summary


def retrospective_summary(frame: pd.DataFrame) -> dict[str, Any]:
    """Whole selector rho curve and the declared soft50 dominance test."""

    curve: dict[str, Any] = {}
    for selector in SELECTOR_ORDER:
        curve[selector] = analyze_read(frame, f"retro_{selector}")
    soft_given_full = _partial_parent_summary(
        frame, "retro_soft50", "chi", "retro_propensity"
    )
    full_given_soft = _partial_parent_summary(
        frame, "retro_propensity", "chi", "retro_soft50"
    )
    reproduced = bool(
        0.161 <= float(curve["soft50"]["raw"]["rho"]) <= 0.338
        and 0.029 <= float(soft_given_full["rho"]) <= 0.205
        and -0.092 <= float(full_given_soft["rho"]) <= 0.097
    )
    return {
        "curve": curve,
        "dominance": {
            "soft50_given_full": soft_given_full,
            "full_given_soft50": full_given_soft,
            "prior_claim_reproduced": reproduced,
            "reproduction_rule": (
                "all three point estimates lie within the previously reported 95% "
                "intervals: soft50 raw [0.161,0.338], soft50|full [0.029,0.205], "
                "and full|soft50 [-0.092,0.097]"
            ),
        },
    }
