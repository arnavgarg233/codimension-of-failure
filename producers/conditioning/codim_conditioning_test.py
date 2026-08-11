#!/usr/bin/env python3
"""Does the codimension advantage survive conditioning on incumbent-band proximity?

Deterministic, read-only. Writes one JSON receipt and prints a fixed summary.

WHAT THIS ASKS
--------------
Figure 1 of the letter reads a structural field three ways at the same place in
the same 30 parent glasses: at a point, over a matched-count compact blob, and
integrated along a plane. Each read is a within-parent Spearman correlation over
36 planted-edit tiles against

    chi = 1 - |placement error| / (P/4)

measured on the edited, re-sheared configuration. chi splits exactly into a
passive term and a causal term (controllability.py lines 1143-1147):

    chi = [1 - dist_to_incumbent_band / (P/4)]  +  chi_causal ,
    chi_causal = (dist_to_incumbent_band - |placement error|) / (P/4) .

The passive term is a strictly decreasing affine function of the tile's distance
d to the incumbent (unedited) band, and the period P is constant inside a parent,
so within a parent rank(passive) = n + 1 - rank(d) EXACTLY. Conditioning on d in
rank space is therefore identical to conditioning on the passive term, and the
question "is the plane read just proximity to the band that was already there?"
is exactly the question this script answers.

SPECIFICATIONS (all declared before any result is read)
-------------------------------------------------------
S0  raw            Spearman(score, chi).                     PRE-SPECIFIED by
                   producers/panels/recompute_matched_volume_blob.py.
S1  partial on d   partial Spearman(score, chi | d).         PRE-SPECIFIED by
                   src/codimension/audit/geomplane.py::analyze_read, and banked
                   in data/analyses/blind_orient_result.json under
                   ladder_partial_given_incumbent_distance.
S2  causal only    Spearman(score, chi_causal).              PRE-SPECIFIED by the
                   chi_causal column of the shipped controllability map, which
                   controllability.py defines as the proximity-subtracted score.
S3  both at once   partial Spearman(score, chi_causal | d).  NOT pre-specified.
                   Reported for completeness only; it is never used as a
                   headline and it is the strictest of the four.

Every read, contrast and conditional uses the parent glass as the only
independent unit: one coefficient per glass, mean over the 30 glasses, and a
percentile bootstrap over glasses with 5000 resamples at seed 20260728 drawn
ONCE and shared by every quantity, so all contrasts are paired.

REUSED, NOT REIMPLEMENTED
-------------------------
plane read            geomplane.plane_read_for_map -> planesel.grid_plane_score
blob geometry         recompute_matched_volume_blob.compact_blob_indices
slab mask / advection recompute_matched_volume_blob.plane_mask, .affine_offset
partial Spearman      geomplane.partial_spearman (k = 1 covariate)
per-parent loop       geomplane.within_parent_correlations
bootstrap             geomplane.bootstrap_parent_mean
420-glass law         a071_evt.standardize_profile, .circular_nearest_offset,
                      .conditional_logit_beta

Three helpers are new because no shipped function covers them, and each is
verified against the shipped function it generalises:
  partial_spearman_multi  reduces to geomplane.partial_spearman at k = 1
                          (max deviation asserted to be 0);
  summarize               reduces to geomplane.bootstrap_parent_mean
                          (max deviation asserted to be 0);
  proximity_split         an algebraic identity, residual asserted < 1e-12.

Usage: codim_conditioning_test.py --output PATH
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow
import scipy
from scipy.stats import rankdata, spearmanr

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from codimension.audit import geomplane  # noqa: E402
from codimension.stats import a071_evt as evt  # noqa: E402

MVB_PATH = REPO / "producers" / "panels" / "recompute_matched_volume_blob.py"
_spec = importlib.util.spec_from_file_location("_a071_mvb", MVB_PATH)
mvb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mvb)

MAP_PATH = REPO / "data" / "results" / "controllability" / "controllability_map.parquet"
SCORES_PATH = (
    REPO / "data" / "results" / "controllability" / "controllability_incumbent_scores.parquet"
)
BANK = REPO / "data" / "m02_bank"
BLIND = REPO / "data" / "analyses" / "blind_orient_result.json"

CODE_INPUTS = (
    SRC / "codimension" / "audit" / "geomplane.py",
    SRC / "codimension" / "selectors" / "planesel.py",
    SRC / "codimension" / "perturb" / "controllability.py",
    SRC / "codimension" / "stats" / "a071_evt.py",
    MVB_PATH,
)

CONDITION_ORDER = (
    "base_n1024_t007",
    "depth_t005",
    "depth_t011",
    "depth_t035",
    "depth_t0035",
    "size_n256",
    "size_n4096",
)

BOOTSTRAP_SEED = geomplane.BOOTSTRAP_SEED
BOOTSTRAP_RESAMPLES = geomplane.BOOTSTRAP_RESAMPLES
READS = ("point", "plane", "blob")
SCORE_COL = {"point": "propensity_point", "plane": "propensity_plane", "blob": "propensity_blob"}
COVARIATE = "dist_to_incumbent_band"

# Banked values this script must reproduce before it is allowed to answer.
BANKED = {
    "plane_raw_chi": (0.23850900697951832, 0.1484248857055201, 0.3227465261732364),
    "point_raw_chi": (0.032827112827112835, -0.02382797082797083, 0.08814328614328612),
    "blob_raw_chi": (0.10526812526812529, 0.030758687258687255, 0.1753781638781637),
    "plane_minus_blob_raw_chi": (0.1332408817113931, 0.05924626109718448, 0.21017900929977332),
    "blob_given_plane_raw_chi": (0.002528175005843028, -0.06620743834572118, 0.06792885934147898),
    "plane_given_blob_raw_chi": (0.21694271653572247, 0.1350670458380865, 0.29509355189574954),
    "plane_partial_d_chi": (0.09843975838956283, 0.025249594497550657, 0.17163556820035433),
    "point_partial_d_chi": (-0.03351135868115752, -0.08476245114532867, 0.019657934323570415),
    "plane_raw_chi_causal": (0.014508863006631536, -0.09133538023293351, 0.1281346583119833),
    "blob_raw_chi_causal": (-0.052157872157872154, -0.12387987987987989, 0.018523595023594904),
    "point_raw_chi_causal": (-0.07562419562419562, -0.1280750750750751, -0.022110038610038626),
}
BANKED_LAW = {"beta": 0.5178690936893297, "se": 0.04672921883405847, "lr": 121.37138775684889}

# One further banked quantity exists only as a rounded quotation, so it is
# checked at the precision at which it was banked.
BANKED_ROUNDED = {
    "plane_minus_point_partial_d_chi": {
        "source": (
            "BrittleDuct/LOG.md, 2026-08-05 08:38 UTC quality-review block: 'the "
            "incumbent-distance-partialled contrasts +0.132 [0.0456,0.2173] sighted'"
        ),
        "rho": 0.132,
        "rho_decimals": 3,
        "ci_low": 0.0456,
        "ci_high": 0.2173,
        "ci_decimals": 4,
    }
}


# --------------------------------------------------------------------------- #
# small deterministic utilities
# --------------------------------------------------------------------------- #


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_bytes(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def partial_spearman_multi(x, y, covariates) -> float:
    """geomplane.partial_spearman generalised to k >= 1 rank covariates.

    Identical construction: average ranks, ordinary least squares against an
    intercept plus the ranked covariates, Pearson correlation of the residuals.
    At k = 1 it is the shipped function; this is asserted, not assumed.
    """
    arrays = [np.asarray(v, dtype=np.float64).reshape(-1) for v in (x, y, *covariates)]
    lengths = {len(v) for v in arrays}
    if len(lengths) != 1 or arrays[0].size < 3:
        raise ValueError("x, y and covariates must share one length >= 3")
    if not all(np.all(np.isfinite(v)) for v in arrays):
        raise ValueError("x, y and covariates must be finite")
    ranked = [rankdata(v, method="average") for v in arrays]
    design = np.column_stack([np.ones(len(ranked[0]))] + ranked[2:])
    residuals = [v - design @ np.linalg.lstsq(design, v, rcond=None)[0] for v in ranked[:2]]
    if np.std(residuals[0]) == 0.0 or np.std(residuals[1]) == 0.0:
        return float("nan")
    return float(np.corrcoef(residuals[0], residuals[1])[0, 1])


def summarize(parent_values, boot_index) -> dict:
    """geomplane.bootstrap_parent_mean with an externally supplied shared matrix."""
    values = np.asarray(parent_values, dtype=np.float64).reshape(-1)
    if values.size != boot_index.shape[1] or not np.all(np.isfinite(values)):
        raise ValueError("parent_values must be finite and match the resample matrix")
    draws = values[boot_index].mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return {
        "n_parents": int(values.size),
        "rho": float(values.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "resolved": bool(low > 0.0 or high < 0.0),
        "n_parents_positive": int(np.count_nonzero(values > 0.0)),
        "n_resamples": int(boot_index.shape[0]),
        "seed": int(BOOTSTRAP_SEED),
    }


def proximity_split(score, outcome, covariate) -> dict:
    """Exact algebraic split of one within-parent rank correlation.

    With a = Spearman(score, outcome), b = Spearman(score, covariate),
    c = Spearman(outcome, covariate) and p the partial of a given the covariate,
    the definition of the partial correlation gives the identity

        a = b*c + p*sqrt((1 - b^2)(1 - c^2)) ,

    so PROX := b*c is the part of the raw association carried by the covariate
    and RESID := a - PROX is the part orthogonal to it in rank space. Because
    rank(chi_passive) = n + 1 - rank(d) exactly, PROX is precisely the passive
    half of the chi identity expressed as a rank correlation.
    """
    a = float(spearmanr(score, outcome).statistic)
    b = float(spearmanr(score, covariate).statistic)
    c = float(spearmanr(outcome, covariate).statistic)
    p = geomplane.partial_spearman(score, outcome, covariate)
    prox = b * c
    resid = p * math.sqrt((1.0 - b * b) * (1.0 - c * c))
    return {"raw": a, "prox": prox, "resid": resid, "partial": p, "residual_of_identity": a - (prox + resid)}


# --------------------------------------------------------------------------- #
# stage 1: build the 30-parent analysis frame from the shipped bytes
# --------------------------------------------------------------------------- #


def build_frame(map_frame: pd.DataFrame, scores_frame: pd.DataFrame):
    validation = geomplane.propensity_validation(map_frame, scores_frame)
    if not validation["passed"]:
        raise RuntimeError("geomplane.propensity_validation did not pass")
    frame = validation["frame"]

    blob_values: list[float] = []
    plane_cross: list[float] = []
    matched_counts: list[int] = []
    for parent, group in frame.groupby("parent_index", sort=True):
        grid = scores_frame.loc[
            (scores_frame["parent_index"] == parent)
            & (scores_frame["site_kind"].astype(str) == "score_grid")
        ].sort_values("site_index", kind="mergesort")
        if len(group) != 36 or len(grid) != 256:
            raise RuntimeError(f"parent {parent}: expected 36 map rows and 256 score sites")
        sites = grid[["site_x", "site_y"]].to_numpy(dtype=np.float64)
        site_indices = grid["site_index"].to_numpy(dtype=np.int64)
        field = grid["local_propensity_mean"].to_numpy(dtype=np.float64)
        for row in group.itertuples(index=False):
            centre = np.asarray([row.tile_center_x, row.tile_center_y], dtype=np.float64)
            normal = np.asarray([row.band_normal_ref_x, row.band_normal_ref_y], dtype=np.float64)
            length = float(row.L)
            period = float(row.band_period_ref)
            gamma = float(row.gamma_field)
            offset = mvb.affine_offset(centre, normal, period, gamma)
            slab = mvb.plane_mask(sites, normal, offset, period, gamma)
            k = int(np.count_nonzero(slab))
            if k < 3:
                raise RuntimeError(f"parent {parent}: slab has only {k} sites")
            nearest = mvb.compact_blob_indices(sites, site_indices, centre, length, gamma, k)
            if len(nearest) != k:
                raise RuntimeError("blob and slab counts differ")
            blob_values.append(float(field[nearest].mean()))
            plane_cross.append(float(field[slab].mean()))
            matched_counts.append(k)

    frame = frame.copy()
    frame["propensity_blob"] = np.asarray(blob_values, dtype=np.float64)
    plane_estimator_max_abs_diff = float(
        np.max(np.abs(frame["propensity_plane"].to_numpy(np.float64) - np.asarray(plane_cross)))
    )
    counts, freq = np.unique(np.asarray(matched_counts, dtype=np.int64), return_counts=True)
    census = {str(int(v)): int(f) for v, f in zip(counts, freq)}
    return frame, plane_estimator_max_abs_diff, census


def per_parent_tables(frame: pd.DataFrame):
    """One coefficient per parent for every read under every specification."""
    parents = np.sort(frame["parent_index"].unique())
    out: dict[str, dict[str, np.ndarray]] = {}

    for spec, outcome, covariates in (
        ("S0_raw_chi", "chi", ()),
        ("S1_partial_d_chi", "chi", (COVARIATE,)),
        ("S2_raw_chi_causal", "chi_causal", ()),
        ("S3_partial_d_chi_causal", "chi_causal", (COVARIATE,)),
    ):
        block: dict[str, np.ndarray] = {}
        for read in READS:
            column = SCORE_COL[read]
            if len(covariates) == 0:
                series = geomplane.within_parent_correlations(frame, column, outcome_col=outcome)
            else:
                series = geomplane.within_parent_correlations(
                    frame, column, outcome_col=outcome, covariate_col=covariates[0]
                )
            block[read] = series.reindex(parents).to_numpy(dtype=np.float64)
        out[spec] = block

    # conditionals: one read given the other read, and given the other read plus d
    for spec, outcome, extra in (
        ("S0_raw_chi", "chi", ()),
        ("S1_partial_d_chi", "chi", (COVARIATE,)),
        ("S2_raw_chi_causal", "chi_causal", ()),
        ("S3_partial_d_chi_causal", "chi_causal", (COVARIATE,)),
    ):
        for target, given in (("blob", "plane"), ("plane", "blob"), ("plane", "point"), ("point", "plane")):
            key = f"{target}_given_{given}"
            values = np.empty(len(parents), dtype=np.float64)
            for i, parent in enumerate(parents):
                group = frame.loc[frame["parent_index"] == parent]
                covariates = [group[SCORE_COL[given]].to_numpy(np.float64)]
                covariates += [group[name].to_numpy(np.float64) for name in extra]
                values[i] = partial_spearman_multi(
                    group[SCORE_COL[target]].to_numpy(np.float64),
                    group[outcome].to_numpy(np.float64),
                    covariates,
                )
            if not np.all(np.isfinite(values)):
                raise RuntimeError(f"non-finite conditional for {spec} {key}")
            out[spec][key] = values

    return parents, out


# --------------------------------------------------------------------------- #
# stage 2: the 420-glass, edit-free selection law
# --------------------------------------------------------------------------- #


def selection_law_block() -> dict:
    """Refit the pooled softmax law and test whether the conditioning is posable."""
    items: list[dict] = []
    proximity_items: list[dict] = []
    chosen_is_nearest = 0
    n_glasses = 0
    for condition in CONDITION_ORDER:
        frame = pd.read_parquet(BANK / f"{condition}_plane_scores.parquet")
        outcome = pd.read_parquet(BANK / f"{condition}_outcome_rows.parquet")
        if len(outcome) != 60:
            raise RuntimeError(f"{condition}: expected 60 outcome rows")
        reference = frame.loc[frame["is_reference_family"]]
        for _, row in outcome.sort_values("parent_id").iterrows():
            group = reference.loc[reference["parent_id"] == row["parent_id"]].sort_values(
                "offset_index"
            )
            if len(group) != 32:
                raise RuntimeError(f"{row['parent_id']}: expected 32 offset cells")
            offsets = group["offset"].to_numpy(dtype=np.float64)
            period = float(group["period"].iloc[0])
            target = float(row["band_offset_ref"])
            chosen = evt.circular_nearest_offset(offsets, target, period=period)
            gap = np.abs(offsets - target)
            distance = np.minimum(gap, period - gap)
            chosen_is_nearest += int(chosen == int(np.argmin(distance)))
            items.append(
                {
                    "scores": evt.standardize_profile(group["plane_score"].to_numpy(np.float64)),
                    "chosen": chosen,
                }
            )
            proximity_items.append(
                {"scores": evt.standardize_profile(-distance), "chosen": chosen}
            )
            n_glasses += 1
    if n_glasses != 420:
        raise RuntimeError(f"expected 420 glasses, built {n_glasses}")

    fit = evt.conditional_logit_beta(items)
    null_ll = -float(n_glasses) * math.log(32.0)
    lr = 2.0 * (float(fit["log_likelihood"]) - null_ll)

    try:
        proximity_fit = evt.conditional_logit_beta(proximity_items)
        proximity_report = {
            "fit_succeeded": True,
            "beta": float(proximity_fit["beta"]),
            "se": float(proximity_fit["se"]),
            "log_likelihood": float(proximity_fit["log_likelihood"]),
            "converged": bool(proximity_fit["converged"]),
            "iterations": int(proximity_fit["iterations"]),
        }
    except Exception as exc:  # noqa: BLE001 - the failure mode is the evidence
        proximity_report = {
            "fit_succeeded": False,
            "exception_type": type(exc).__name__,
            "exception_message": str(exc),
        }

    return {
        "instrument": "pooled conditional-logit (softmax) offset-selection law",
        "outcome": "band_offset_ref, the offset of the band the UNEDITED glass realised",
        "edit_free": True,
        "n_independent_units_parent_glasses": n_glasses,
        "candidates_per_unit": 32,
        "law_refit": {
            "beta": float(fit["beta"]),
            "se_model_information": float(fit["se"]),
            "log_likelihood": float(fit["log_likelihood"]),
            "null_log_likelihood": null_ll,
            "lr_statistic": float(lr),
            "converged": bool(fit["converged"]),
            "iterations": int(fit["iterations"]),
            "reproduces_banked_beta": bool(abs(float(fit["beta"]) - BANKED_LAW["beta"]) < 1e-12),
            "reproduces_banked_se": bool(
                abs(float(fit["se"]) - BANKED_LAW["se"]) < 1e-12
            ),
            "reproduces_banked_lr": bool(abs(lr - BANKED_LAW["lr"]) < 1e-9),
        },
        "can_the_conditioning_question_be_asked": {
            "answer": "no, it is conditioning on the response",
            "reason": (
                "in this instrument there is no band prior to the outcome: the incumbent band IS "
                "the outcome. The distance from candidate offset cell i to the incumbent band is "
                "d_i = circular|offset_i - band_offset_ref|, a deterministic function of the "
                "response, and the chosen cell is argmin_i d_i by construction."
            ),
            "chosen_cell_equals_argmin_distance": int(chosen_is_nearest),
            "n_glasses": n_glasses,
            "perfect_separation_demonstration": proximity_report,
            "interpretation": (
                "a conditional logit whose only regressor is standardised proximity to the "
                "incumbent band separates the data perfectly, so the proximity covariate cannot "
                "be partialled out of this law; any coefficient conditioned on it is unidentified."
            ),
        },
    }


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #


def run() -> dict:
    map_frame = pd.read_parquet(MAP_PATH)
    scores_frame = pd.read_parquet(SCORES_PATH)

    # ---- background facts, confirmed rather than assumed -------------------
    period = map_frame["band_period_ref"].to_numpy(np.float64)
    distance = map_frame[COVARIATE].to_numpy(np.float64)
    chi = map_frame["chi"].to_numpy(np.float64)
    chi_causal = map_frame["chi_causal"].to_numpy(np.float64)
    passive = 1.0 - distance / (period / 4.0)
    identity_max_abs_dev = float(np.max(np.abs(chi - (passive + chi_causal))))

    frame, plane_cross_dev, blob_census = build_frame(map_frame, scores_frame)

    rank_equivalence_dev = 0.0
    partial_on_passive_dev = 0.0
    for _parent, group in frame.groupby("parent_index", sort=True):
        d = group[COVARIATE].to_numpy(np.float64)
        p = 1.0 - d / (group["band_period_ref"].to_numpy(np.float64) / 4.0)
        rank_equivalence_dev = max(
            rank_equivalence_dev,
            float(np.max(np.abs(rankdata(p, method="average") - (len(d) + 1 - rankdata(d, method="average"))))),
        )
        partial_on_passive_dev = max(
            partial_on_passive_dev,
            abs(
                geomplane.partial_spearman(group["propensity_plane"], group["chi"], d)
                - geomplane.partial_spearman(group["propensity_plane"], group["chi"], p)
            ),
        )

    parents, tables = per_parent_tables(frame)
    n_parents = len(parents)
    if n_parents != 30:
        raise RuntimeError(f"expected 30 parents, found {n_parents}")

    # one shared resample matrix, identical to geomplane.bootstrap_parent_mean
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boot_index = rng.integers(0, n_parents, size=(BOOTSTRAP_RESAMPLES, n_parents))

    # ---- helper equivalence proofs ----------------------------------------
    probe = tables["S0_raw_chi"]["plane"]
    shipped = geomplane.bootstrap_parent_mean(probe)
    mine = summarize(probe, boot_index)
    summarize_max_dev = max(
        abs(shipped["rho"] - mine["rho"]),
        abs(shipped["ci_low"] - mine["ci_low"]),
        abs(shipped["ci_high"] - mine["ci_high"]),
    )
    multi_max_dev = 0.0
    for _parent, group in frame.groupby("parent_index", sort=True):
        multi_max_dev = max(
            multi_max_dev,
            abs(
                partial_spearman_multi(
                    group["propensity_plane"], group["chi"], [group[COVARIATE].to_numpy(np.float64)]
                )
                - geomplane.partial_spearman(group["propensity_plane"], group["chi"], group[COVARIATE])
            ),
        )

    # ---- every read and contrast under every specification -----------------
    results: dict[str, dict] = {}
    for spec, block in tables.items():
        entry: dict[str, dict] = {}
        for name, values in block.items():
            entry[name] = summarize(values, boot_index)
        entry["plane_minus_blob"] = summarize(block["plane"] - block["blob"], boot_index)
        entry["plane_minus_point"] = summarize(block["plane"] - block["point"], boot_index)
        entry["blob_minus_point"] = summarize(block["blob"] - block["point"], boot_index)
        results[spec] = entry

    # ---- Q4: the exact proximity split of the raw chi reads ----------------
    split_terms: dict[str, dict[str, np.ndarray]] = {}
    identity_residual = 0.0
    for read in READS:
        raw = np.empty(n_parents)
        prox = np.empty(n_parents)
        resid = np.empty(n_parents)
        for i, parent in enumerate(parents):
            group = frame.loc[frame["parent_index"] == parent]
            piece = proximity_split(
                group[SCORE_COL[read]].to_numpy(np.float64),
                group["chi"].to_numpy(np.float64),
                group[COVARIATE].to_numpy(np.float64),
            )
            raw[i] = piece["raw"]
            prox[i] = piece["prox"]
            resid[i] = piece["resid"]
            identity_residual = max(identity_residual, abs(piece["residual_of_identity"]))
        split_terms[read] = {"raw": raw, "prox": prox, "resid": resid}

    def split_block(raw, prox, resid) -> dict:
        raw_s = summarize(raw, boot_index)
        prox_s = summarize(prox, boot_index)
        resid_s = summarize(resid, boot_index)
        share = float(prox_s["rho"] / raw_s["rho"]) if raw_s["rho"] != 0.0 else float("nan")
        return {
            "raw_spearman_vs_chi": raw_s,
            "incumbent_proximity_component": prox_s,
            "proximity_free_component": resid_s,
            "proximity_share_of_raw": share,
            "additivity_check_mean_raw_minus_sum": float(
                raw_s["rho"] - (prox_s["rho"] + resid_s["rho"])
            ),
        }

    decomposition = {
        read: split_block(
            split_terms[read]["raw"], split_terms[read]["prox"], split_terms[read]["resid"]
        )
        for read in READS
    }
    for name, left, right in (
        ("plane_minus_blob", "plane", "blob"),
        ("plane_minus_point", "plane", "point"),
    ):
        decomposition[name] = split_block(
            split_terms[left]["raw"] - split_terms[right]["raw"],
            split_terms[left]["prox"] - split_terms[right]["prox"],
            split_terms[left]["resid"] - split_terms[right]["resid"],
        )
    decomposition["attenuation_plane_raw_minus_partial"] = float(
        results["S0_raw_chi"]["plane"]["rho"] - results["S1_partial_d_chi"]["plane"]["rho"]
    )
    decomposition["definition"] = (
        "Within each parent, with a = Spearman(score, chi), b = Spearman(score, d), "
        "c = Spearman(chi, d) and p = partial Spearman(score, chi | d), the definition of the "
        "partial correlation gives the exact identity a = b*c + p*sqrt((1-b^2)(1-c^2)). "
        "PROX := b*c is the incumbent-proximity component, RESID := a - PROX the proximity-free "
        "component. Both are linear in the per-parent coefficients, so the split carries over "
        "exactly to the paired contrasts. Because rank(1 - d/(P/4)) = n + 1 - rank(d) exactly "
        "inside a parent, PROX is precisely the passive half of the chi identity in rank space."
    )
    decomposition["identity_max_abs_residual_over_parents"] = identity_residual

    # ---- banked-value reproduction ----------------------------------------
    reproduced = {
        "plane_raw_chi": results["S0_raw_chi"]["plane"],
        "point_raw_chi": results["S0_raw_chi"]["point"],
        "blob_raw_chi": results["S0_raw_chi"]["blob"],
        "plane_minus_blob_raw_chi": results["S0_raw_chi"]["plane_minus_blob"],
        "blob_given_plane_raw_chi": results["S0_raw_chi"]["blob_given_plane"],
        "plane_given_blob_raw_chi": results["S0_raw_chi"]["plane_given_blob"],
        "plane_partial_d_chi": results["S1_partial_d_chi"]["plane"],
        "point_partial_d_chi": results["S1_partial_d_chi"]["point"],
        "plane_raw_chi_causal": results["S2_raw_chi_causal"]["plane"],
        "blob_raw_chi_causal": results["S2_raw_chi_causal"]["blob"],
        "point_raw_chi_causal": results["S2_raw_chi_causal"]["point"],
    }
    banked_check = {}
    for key, (rho, low, high) in BANKED.items():
        got = reproduced[key]
        banked_check[key] = {
            "banked": {"rho": rho, "ci_low": low, "ci_high": high},
            "recomputed": {k: got[k] for k in ("rho", "ci_low", "ci_high")},
            "max_abs_deviation": max(
                abs(got["rho"] - rho), abs(got["ci_low"] - low), abs(got["ci_high"] - high)
            ),
        }

    banked_rounded_check = {}
    for key, spec in BANKED_ROUNDED.items():
        got = results["S1_partial_d_chi"]["plane_minus_point"]
        banked_rounded_check[key] = {
            "source": spec["source"],
            "banked": {"rho": spec["rho"], "ci_low": spec["ci_low"], "ci_high": spec["ci_high"]},
            "recomputed": {k: got[k] for k in ("rho", "ci_low", "ci_high")},
            "matches_at_banked_precision": bool(
                round(got["rho"], spec["rho_decimals"]) == spec["rho"]
                and round(got["ci_low"], spec["ci_decimals"]) == spec["ci_low"]
                and round(got["ci_high"], spec["ci_decimals"]) == spec["ci_high"]
            ),
        }

    law = selection_law_block()

    checks = {
        "chi_identity_max_abs_deviation_below_1e_12": identity_max_abs_dev < 1e-12,
        "plane_estimator_cross_check_exact": plane_cross_dev == 0.0,
        "rank_equivalence_distance_and_passive_exact": rank_equivalence_dev == 0.0,
        "partial_on_distance_equals_partial_on_passive": partial_on_passive_dev < 1e-12,
        "partial_spearman_multi_matches_shipped_at_k1": multi_max_dev == 0.0,
        "summarize_matches_shipped_bootstrap": summarize_max_dev == 0.0,
        "decomposition_identity_exact": identity_residual < 1e-12,
        "thirty_parent_glasses": n_parents == 30,
        "thirty_six_tiles_per_parent": bool((frame.groupby("parent_index").size() == 36).all()),
        "matched_blob_counts_are_16_or_32": set(blob_census) == {"16", "32"},
        "all_banked_values_reproduced_below_1e_12": all(
            v["max_abs_deviation"] < 1e-12 for v in banked_check.values()
        ),
        "banked_rounded_quotations_reproduced": all(
            v["matches_at_banked_precision"] for v in banked_rounded_check.values()
        ),
        "selection_law_beta_reproduced": law["law_refit"]["reproduces_banked_beta"],
        "selection_law_se_reproduced": law["law_refit"]["reproduces_banked_se"],
        "selection_law_lr_reproduced": law["law_refit"]["reproduces_banked_lr"],
        "selection_law_choice_is_argmin_incumbent_distance_in_all_420": (
            law["can_the_conditioning_question_be_asked"]["chosen_cell_equals_argmin_distance"] == 420
        ),
    }
    failed = sorted(name for name, ok in checks.items() if not ok)

    def line(entry: dict) -> str:
        return (
            f"{entry['rho']:+.4f} [{entry['ci_low']:+.4f}, {entry['ci_high']:+.4f}] "
            f"{'RESOLVED' if entry['resolved'] else 'not resolved'} "
            f"{entry['n_parents_positive']}/{entry['n_parents']}"
        )

    answers = {
        "Q1_contrasts_against_chi_partialled_on_incumbent_distance": {
            "specification": "S1, pre-specified by geomplane.analyze_read",
            "plane_minus_blob": results["S1_partial_d_chi"]["plane_minus_blob"],
            "plane_minus_point": results["S1_partial_d_chi"]["plane_minus_point"],
            "component_reads": {
                "plane": results["S1_partial_d_chi"]["plane"],
                "blob": results["S1_partial_d_chi"]["blob"],
                "point": results["S1_partial_d_chi"]["point"],
            },
        },
        "Q2_contrasts_against_chi_causal_alone": {
            "specification": "S2, pre-specified by the chi_causal column of the shipped map",
            "plane_minus_blob": results["S2_raw_chi_causal"]["plane_minus_blob"],
            "plane_minus_point": results["S2_raw_chi_causal"]["plane_minus_point"],
            "component_reads": {
                "plane": results["S2_raw_chi_causal"]["plane"],
                "blob": results["S2_raw_chi_causal"]["blob"],
                "point": results["S2_raw_chi_causal"]["point"],
            },
        },
        "Q3_conditionals_under_both_conditionings": {
            "S1_chi_partialled_on_incumbent_distance": {
                "blob_given_plane_and_distance": results["S1_partial_d_chi"]["blob_given_plane"],
                "plane_given_blob_and_distance": results["S1_partial_d_chi"]["plane_given_blob"],
                "plane_given_point_and_distance": results["S1_partial_d_chi"]["plane_given_point"],
                "point_given_plane_and_distance": results["S1_partial_d_chi"]["point_given_plane"],
            },
            "S2_chi_causal_alone": {
                "blob_given_plane": results["S2_raw_chi_causal"]["blob_given_plane"],
                "plane_given_blob": results["S2_raw_chi_causal"]["plane_given_blob"],
                "plane_given_point": results["S2_raw_chi_causal"]["plane_given_point"],
                "point_given_plane": results["S2_raw_chi_causal"]["point_given_plane"],
            },
            "reference_S0_raw_chi": {
                "blob_given_plane": results["S0_raw_chi"]["blob_given_plane"],
                "plane_given_blob": results["S0_raw_chi"]["plane_given_blob"],
            },
        },
        "Q4_how_much_of_the_raw_plane_advantage_is_incumbent_proximity": decomposition,
        "Q5_does_the_codimension_claim_survive": None,  # filled below
        "Q6_can_the_same_question_be_asked_of_the_420_glass_law": law,
    }

    pmb1 = results["S1_partial_d_chi"]["plane_minus_blob"]
    pmp1 = results["S1_partial_d_chi"]["plane_minus_point"]
    pmb2 = results["S2_raw_chi_causal"]["plane_minus_blob"]
    pmp2 = results["S2_raw_chi_causal"]["plane_minus_point"]
    plane1 = results["S1_partial_d_chi"]["plane"]
    plane2 = results["S2_raw_chi_causal"]["plane"]
    answers["Q5_does_the_codimension_claim_survive"] = {
        "claim_under_test": (
            "the structural field is informative when integrated along a plane and not when read "
            "at a point or over a matched-volume compact region"
        ),
        "survives_conditioning_on_incumbent_distance_S1": bool(
            pmb1["resolved"] and pmb1["rho"] > 0.0 and pmp1["resolved"] and pmp1["rho"] > 0.0
            and plane1["resolved"] and plane1["rho"] > 0.0
        ),
        "survives_against_chi_causal_alone_S2": bool(
            pmb2["resolved"] and pmb2["rho"] > 0.0 and pmp2["resolved"] and pmp2["rho"] > 0.0
            and plane2["resolved"] and plane2["rho"] > 0.0
        ),
        "strength_S1_plane_read": line(plane1),
        "strength_S1_plane_minus_blob": line(pmb1),
        "strength_S1_plane_minus_point": line(pmp1),
        "strength_S2_plane_read": line(plane2),
        "strength_S2_plane_minus_blob": line(pmb2),
        "strength_S2_plane_minus_point": line(pmp2),
        "strength_S3_plane_read": line(results["S3_partial_d_chi_causal"]["plane"]),
        "strength_S3_plane_minus_blob": line(results["S3_partial_d_chi_causal"]["plane_minus_blob"]),
        "strength_S3_plane_minus_point": line(results["S3_partial_d_chi_causal"]["plane_minus_point"]),
    }

    answers["plain_statement_of_what_the_letter_may_and_may_not_claim"] = {
        "may_claim": [
            "The structural field carries information about where the band goes only when it is "
            "integrated along a plane. Holding the tile's distance to the incumbent band fixed, "
            "the plane read is "
            + line(plane1)
            + ", the matched-volume compact read is "
            + line(results["S1_partial_d_chi"]["blob"])
            + " and the point read is "
            + line(results["S1_partial_d_chi"]["point"])
            + ".",
            "The codimension contrasts survive that conditioning: plane minus matched-volume blob "
            + line(pmb1)
            + " and plane minus point "
            + line(pmp1)
            + ".",
            "The compact read adds nothing once the plane read is held: blob given plane and "
            "distance " + line(results["S1_partial_d_chi"]["blob_given_plane"]) + ", while plane "
            "given blob and distance " + line(results["S1_partial_d_chi"]["plane_given_blob"]) + ".",
            "The edit-free 420-glass selection law is the properly powered statement that a "
            "plane-integrated structural score predicts where an unedited glass puts its band: "
            f"beta {law['law_refit']['beta']:.4f}, model standard error "
            f"{law['law_refit']['se_model_information']:.4f}, likelihood ratio "
            f"{law['law_refit']['lr_statistic']:.2f} on 1 degree of freedom, 420 glasses.",
        ],
        "may_not_claim": [
            "It may not claim that the plane advantage in Figure 1 is control authority created "
            "by the edit. Against the edit-attributable term chi_causal alone the plane read is "
            + line(plane2)
            + ", plane minus blob is "
            + line(pmb2)
            + ", and only plane minus point resolves, at "
            + line(pmp2)
            + ".",
            "It may not claim that the Figure 1 plane read is proximity-free. An exact rank "
            "decomposition puts "
            f"{decomposition['plane']['incumbent_proximity_component']['rho']:+.4f} of the raw "
            f"{decomposition['plane']['raw_spearman_vs_chi']['rho']:+.4f} plane read, that is "
            f"{100.0 * decomposition['plane']['proximity_share_of_raw']:.0f} percent, in the "
            "incumbent-proximity channel.",
            "It may not use the 420-glass law as a conditioned control for incumbent proximity. "
            "In that instrument the incumbent band is the outcome, and the chosen offset cell is "
            "the cell nearest the realised band in 420 of 420 glasses, so partialling proximity "
            "there is partialling the response.",
            "It may not describe the surviving effect as large. The conditioned plane read is "
            f"{plane1['rho']:.4f}, about {plane1['rho'] / results['S0_raw_chi']['plane']['rho']:.2f} "
            "of the unconditioned +0.2385, and its interval reaches to within "
            f"{plane1['ci_low']:.4f} of zero.",
        ],
    }

    payload = {
        "schema_version": 1,
        "analysis": "codimension advantage under conditioning on incumbent-band proximity",
        "status": "VERIFIED" if not failed else "FAILED",
        "independent_unit": "parent glass",
        "nested_rows_treated_as_independent": False,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pyarrow": pyarrow.__version__,
            "scipy": scipy.__version__,
        },
        "estimator": {
            "reads": {
                "point": "local_propensity_mean at the intervention tile centre (shipped map column)",
                "plane": "geomplane.plane_read_for_map, slab mean of the score-grid propensity, halfwidth 1.5",
                "blob": "recompute_matched_volume_blob.compact_blob_indices, the same k nearest score-grid sites in the sheared frame, k = that row's slab count",
            },
            "statistic": "within-parent Spearman or partial Spearman, then the mean over the 30 parent glasses",
            "partial": "average ranks, ordinary least squares on an intercept plus the ranked covariates, Pearson correlation of the residuals",
            "bootstrap": {
                "unit": "parent glass",
                "seed": int(BOOTSTRAP_SEED),
                "n_resamples": int(BOOTSTRAP_RESAMPLES),
                "interval": "percentile, 2.5 to 97.5 percent",
                "shared_resample_matrix_for_all_reads_and_contrasts": True,
            },
            "specifications": {
                "S0_raw_chi": "PRE-SPECIFIED by producers/panels/recompute_matched_volume_blob.py",
                "S1_partial_d_chi": "PRE-SPECIFIED by src/codimension/audit/geomplane.py::analyze_read and banked in data/analyses/blind_orient_result.json",
                "S2_raw_chi_causal": "PRE-SPECIFIED by the chi_causal column defined in src/codimension/perturb/controllability.py lines 1143-1147",
                "S3_partial_d_chi_causal": "NOT pre-specified; completeness diagnostic only, never used as a headline",
            },
        },
        "input_files": {
            name: {
                "path": str(path),
                "sha256": sha256_file(path),
                "size_bytes": Path(path).stat().st_size,
            }
            for name, path in (
                ("controllability_map", MAP_PATH),
                ("controllability_incumbent_scores", SCORES_PATH),
                ("blind_orient_result", BLIND),
                *[
                    (f"m02_bank_{c}_plane_scores", BANK / f"{c}_plane_scores.parquet")
                    for c in CONDITION_ORDER
                ],
                *[
                    (f"m02_bank_{c}_outcome_rows", BANK / f"{c}_outcome_rows.parquet")
                    for c in CONDITION_ORDER
                ],
            )
        },
        "code_inputs": {
            str(path.relative_to(REPO)): sha256_file(path) for path in CODE_INPUTS
        },
        "producer": {
            "path": str(Path(__file__).resolve()),
            "sha256": sha256_file(Path(__file__).resolve()),
        },
        "background_confirmed_not_assumed": {
            "chi_equals_passive_plus_causal_max_abs_deviation": identity_max_abs_dev,
            "plane_estimator_cross_check_max_abs_difference": plane_cross_dev,
            "rank_of_passive_equals_reversed_rank_of_distance_max_abs_deviation": rank_equivalence_dev,
            "partial_on_distance_minus_partial_on_passive_max_abs": partial_on_passive_dev,
            "partial_spearman_multi_minus_shipped_at_k1_max_abs": multi_max_dev,
            "summarize_minus_shipped_bootstrap_max_abs": summarize_max_dev,
            "matched_blob_site_count_census": blob_census,
            "banked_value_reproduction": banked_check,
            "banked_rounded_quotation_reproduction": banked_rounded_check,
        },
        "full_results_by_specification": results,
        "answers": answers,
        "checks": checks,
        "discrepancies": failed,
    }
    payload["output_sha256"] = {
        "payload_sha256": hashlib.sha256(canonical_bytes(payload)).hexdigest(),
        "scope": "canonical JSON of this object with output_sha256 omitted",
    }
    return payload


def emit(payload: dict) -> None:
    def line(entry: dict) -> str:
        return (
            f"{entry['rho']:+.4f} [{entry['ci_low']:+.4f}, {entry['ci_high']:+.4f}]  "
            f"{'RESOLVED    ' if entry['resolved'] else 'not resolved'}  "
            f"{entry['n_parents_positive']:2d}/{entry['n_parents']}"
        )

    r = payload["full_results_by_specification"]
    print(f"status: {payload['status']}")
    print("")
    print("background (confirmed, not assumed)")
    b = payload["background_confirmed_not_assumed"]
    print(f"  chi = passive + chi_causal, max abs deviation      {b['chi_equals_passive_plus_causal_max_abs_deviation']:.3e}")
    print(f"  rank(passive) = n+1-rank(distance), max deviation  {b['rank_of_passive_equals_reversed_rank_of_distance_max_abs_deviation']:.3e}")
    print(f"  partial on distance == partial on passive          {b['partial_on_distance_minus_partial_on_passive_max_abs']:.3e}")
    print(f"  every banked value reproduced within               "
          f"{max(v['max_abs_deviation'] for v in b['banked_value_reproduction'].values()):.3e}")
    print("")
    for spec, title in (
        ("S0_raw_chi", "S0  raw, outcome chi (the shipped Figure 1 reads)"),
        ("S1_partial_d_chi", "S1  outcome chi, partialled on incumbent-band distance"),
        ("S2_raw_chi_causal", "S2  outcome chi_causal alone"),
        ("S3_partial_d_chi_causal", "S3  outcome chi_causal, partialled on distance (not pre-specified)"),
    ):
        print(title)
        for key in (
            "point",
            "blob",
            "plane",
            "plane_minus_blob",
            "plane_minus_point",
            "blob_minus_point",
            "blob_given_plane",
            "plane_given_blob",
        ):
            print(f"  {key:<22s} {line(r[spec][key])}")
        print("")

    print("Q4  exact split of the raw chi association into proximity and proximity-free parts")
    d = payload["answers"]["Q4_how_much_of_the_raw_plane_advantage_is_incumbent_proximity"]
    for key in ("point", "blob", "plane", "plane_minus_blob", "plane_minus_point"):
        block = d[key]
        print(
            f"  {key:<18s} raw {block['raw_spearman_vs_chi']['rho']:+.4f}"
            f"  proximity {block['incumbent_proximity_component']['rho']:+.4f}"
            f" [{block['incumbent_proximity_component']['ci_low']:+.4f},{block['incumbent_proximity_component']['ci_high']:+.4f}]"
            f"  free {block['proximity_free_component']['rho']:+.4f}"
            f" [{block['proximity_free_component']['ci_low']:+.4f},{block['proximity_free_component']['ci_high']:+.4f}]"
            f"  share {block['proximity_share_of_raw']:+.4f}"
        )
    print("")

    print("Q6  420-glass, edit-free selection law")
    law = payload["answers"]["Q6_can_the_same_question_be_asked_of_the_420_glass_law"]
    f = law["law_refit"]
    print(f"  beta {f['beta']:.16g}  se {f['se_model_information']:.16g}  LR {f['lr_statistic']:.14g}  n {law['n_independent_units_parent_glasses']}")
    c = law["can_the_conditioning_question_be_asked"]
    print(f"  conditioning posable: {c['answer']}")
    print(f"  chosen cell == argmin incumbent distance in {c['chosen_cell_equals_argmin_distance']}/{c['n_glasses']} glasses")
    p = c["perfect_separation_demonstration"]
    if p["fit_succeeded"]:
        print(f"  proximity-only logit: beta {p['beta']:.6g}, converged {p['converged']}, "
              f"log-likelihood {p['log_likelihood']:.6g} against a null of {f['null_log_likelihood']:.6g}")
    else:
        print(f"  proximity-only logit failed closed: {p['exception_type']}: {p['exception_message']}")
    print("")
    print("what the letter may claim about codimension")
    statement = payload["answers"]["plain_statement_of_what_the_letter_may_and_may_not_claim"]
    for item in statement["may_claim"]:
        print(f"  MAY     {item}")
    for item in statement["may_not_claim"]:
        print(f"  MAY NOT {item}")
    print("")
    print(f"payload_sha256 {payload['output_sha256']['payload_sha256']}")
    if payload["discrepancies"]:
        print("discrepancies: " + ", ".join(payload["discrepancies"]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    emit(payload)
    return 0 if payload["status"] == "VERIFIED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
