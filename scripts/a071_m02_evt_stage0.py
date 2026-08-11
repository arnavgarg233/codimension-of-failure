#!/usr/bin/env python3
"""M02 corrected-EVT and finite-M calibration stage-0 driver.

Re-analyses the frozen banked plane-score data for the seven M02 conditions
using the corrected Gumbel spacing identity E[D_{(k)}] = s/k applied to the
SCORE-space top-order spacings Z_{(k)} - Z_{(k+1)} of the ddof0-standardised
cluster maxima, the direct effective number of choices g_eff formed from
softmax(beta * z), the conditional-logit softmax MLE for beta promoted from the
REALISED reference-family band offset in the seven banked outcome tables, an
honestly named parent bootstrap of the corrected-identity scale, the matched-
spectrum phase-randomised control, and the leave-one-parent-out model
comparison. Zero new simulation runs are produced: every input is banked and
SHA-256 pinned (the seven plane-score files, the seven outcome-row files, and
the endpoint-grid chain).
"""
import argparse
import json
import os
import pathlib
import re
import tempfile

import numpy as np
import pandas as pd

from codimension.harness.hashing import canonical_hash, sha256_file
from codimension.harness import registry
from codimension.stats import a071_evt as evt

_EXPECTED_SHAS = dict(evt.EVTConfig.source_sha256)
_COHORT_PATTERN = {
    "base_n1024_t007": "N1024_T0.0700_",
    "depth_t005": "N1024_T0.0500_",
    "depth_t011": "N1024_T0.1100_",
    "depth_t035": "N1024_T0.3500_",
    "depth_t0035": "N1024_T0.0350_",
    "size_n256": "N256_T0.0700_",
    "size_n4096": "N4096_T0.0700_",
}
_SCORE_FLAG = {
    "base_n1024_t007": "base_n1024_t007_scores",
    "depth_t005": "depth_t005_scores",
    "depth_t011": "depth_t011_scores",
    "depth_t035": "depth_t035_scores",
    "depth_t0035": "depth_t0035_scores",
    "size_n256": "size_n256_scores",
    "size_n4096": "size_n4096_scores",
}
_ROWS_FLAG = {
    "base_n1024_t007": "base_n1024_t007_rows",
    "depth_t005": "depth_t005_rows",
    "depth_t011": "depth_t011_rows",
    "depth_t035": "depth_t035_rows",
    "depth_t0035": "depth_t0035_rows",
    "size_n256": "size_n256_rows",
    "size_n4096": "size_n4096_rows",
}
_REQUIRED_COLUMNS = (
    "parent_id",
    "parent_index",
    "family",
    "is_reference_family",
    "offset_index",
    "offset",
    "n_offsets",
    "plane_score",
)
_REQUIRED_OUTCOME_COLUMNS = ("parent_id", "arm", "band_offset_ref")
_EXPECTED_ROWS = 60 * 2 * 32
_EXPECTED_OUTCOME_ROWS = 60
_REQUIRED_OUTCOME_ARM = "displaced"
_TOP_K = (1, 2, 3)
_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


def _validate_created_utc(value):
    if not isinstance(value, str) or not _UTC_RE.match(value):
        raise ValueError("created_utc must be an ISO-8601 Zulu timestamp")


def _assert_inputs_not_quarantined(paths):
    for path in paths:
        resolved = str(pathlib.Path(path).resolve())
        lowered = resolved.lower()
        if "quarantine" in lowered or ".quarantine" in lowered:
            raise ValueError(f"input path is quarantined: {resolved}")


def _validate_output(output_dir):
    output = pathlib.Path(output_dir)
    if not output.is_dir():
        raise ValueError(f"output directory does not exist: {output}")
    targets = (
        output / "evt_freeze.json",
        output / "finite_m_calibration.json",
        output / "input_provenance.json",
        output / "parent_cluster_maxima.parquet",
        output / "per_condition_summary.parquet",
    )
    for target in targets:
        if os.path.lexists(target):
            raise ValueError(f"output already exists: {target}")
    return output, targets


def _validate_plane_scores(frame, condition):
    missing = [c for c in _REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(
            f"{condition} plane-scores schema mismatch: missing {missing}"
        )
    if len(frame) != _EXPECTED_ROWS:
        raise ValueError(
            f"{condition} plane-scores must contain exactly "
            f"{_EXPECTED_ROWS:,} rows"
        )
    pattern = _COHORT_PATTERN[condition]
    bad = frame.loc[~frame["parent_id"].str.startswith(pattern), "parent_id"]
    if not bad.empty:
        raise ValueError(
            f"{condition} cohort mismatch: parent_id {bad.iloc[0]!r} does not "
            f"match expected pattern {pattern!r}"
        )
    if frame["parent_id"].nunique() != 60:
        raise ValueError(f"{condition} cohort mismatch: expected 60 parents")
    return frame


def _validate_outcome_rows(frame, condition):
    missing = [c for c in _REQUIRED_OUTCOME_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(
            f"{condition} outcome-rows schema mismatch: missing {missing}"
        )
    if len(frame) != _EXPECTED_OUTCOME_ROWS:
        raise ValueError(
            f"{condition} outcome-rows must contain exactly "
            f"{_EXPECTED_OUTCOME_ROWS} rows"
        )
    arms = sorted(frame["arm"].unique().tolist())
    if arms != [_REQUIRED_OUTCOME_ARM]:
        raise ValueError(
            f"{condition} outcome-rows arm mismatch: expected "
            f"[{_REQUIRED_OUTCOME_ARM!r}], got {arms}"
        )
    if frame["parent_id"].nunique() != _EXPECTED_OUTCOME_ROWS:
        raise ValueError(
            f"{condition} outcome-rows must contain {_EXPECTED_OUTCOME_ROWS} "
            f"unique parents"
        )
    return frame


def _validate_endpoint_grid(payload):
    try:
        if payload.get("artifact") != "endpoint_grid" or len(payload.get("records", [])) != 1:
            raise ValueError
        endpoint = payload["records"][0]["payload"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("endpoint-grid chain schema mismatch") from exc
    digest = canonical_hash(endpoint)
    if digest != _EXPECTED_SHAS["endpoint_grid"]:
        raise ValueError(
            f"endpoint-grid semantic SHA-256 mismatch: {digest} != "
            f"{_EXPECTED_SHAS['endpoint_grid']}"
        )
    return endpoint


def _read_json(path, label):
    try:
        payload = json.loads(path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read {label} JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} JSON must contain an object")
    return payload


def _load_inputs(args):
    score_paths = {}
    row_paths = {}
    for condition, flag in _SCORE_FLAG.items():
        score_paths[condition] = pathlib.Path(getattr(args, flag))
    for condition, flag in _ROWS_FLAG.items():
        row_paths[condition] = pathlib.Path(getattr(args, flag))
    endpoint_path = pathlib.Path(args.endpoint_grid)
    _assert_inputs_not_quarantined(
        list(score_paths.values()) + list(row_paths.values()) + [endpoint_path]
    )
    for path in list(score_paths.values()) + list(row_paths.values()) + [endpoint_path]:
        if not path.is_file():
            raise ValueError(f"input file does not exist: {path}")
    # The seven plane-score files and the seven outcome-row files are pinned by
    # raw-byte SHA-256; the endpoint grid is pinned by the canonical (semantic)
    # hash of its payload.
    for condition in evt.CONDITION_ORDER:
        digest = sha256_file(score_paths[condition])
        if digest != _EXPECTED_SHAS[condition]:
            raise ValueError(
                f"{condition} plane-scores SHA-256 mismatch: {digest} != "
                f"{_EXPECTED_SHAS[condition]}"
            )
        outcome_digest = sha256_file(row_paths[condition])
        expected = _EXPECTED_SHAS[f"{condition}_outcome"]
        if outcome_digest != expected:
            raise ValueError(
                f"{condition} outcome-rows SHA-256 mismatch: {outcome_digest} "
                f"!= {expected}"
            )
    frames = {}
    outcomes = {}
    for condition in evt.CONDITION_ORDER:
        frames[condition] = _validate_plane_scores(
            pd.read_parquet(score_paths[condition]), condition
        )
        outcomes[condition] = _validate_outcome_rows(
            pd.read_parquet(row_paths[condition]), condition
        )
    # B4 guard: outcome parent set must align 1:1 with the plane-score cohort.
    for condition in evt.CONDITION_ORDER:
        ps_parents = sorted(frames[condition]["parent_id"].unique().tolist())
        out_parents = sorted(outcomes[condition]["parent_id"].unique().tolist())
        if ps_parents != out_parents:
            raise ValueError(
                f"{condition} outcome/parent alignment mismatch: plane-scores "
                f"and outcome-rows parent sets differ"
            )
    endpoint_chain = _read_json(endpoint_path, "endpoint-grid")
    endpoint = _validate_endpoint_grid(endpoint_chain)
    return frames, outcomes, endpoint, score_paths, row_paths, endpoint_path


def _reference_family_profile(frame, parent_id):
    grp = frame.loc[frame["parent_id"] == parent_id]
    ref = grp.loc[grp["is_reference_family"]].sort_values("offset_index")
    scores = ref["plane_score"].to_numpy(dtype=float)
    offsets = ref["offset"].to_numpy(dtype=float)
    period = float(ref["period"].iloc[0])
    return scores, offsets, period


def _realized_chosen_cell(offsets, band_offset_ref, period):
    """Map a realised reference-family band offset to the nearest offset cell
    using CIRCULAR distance on the band period (not linear)."""
    return evt.circular_nearest_offset(offsets, band_offset_ref, period=period)


def _conditional_logit_items(frame, outcome):
    """Build 60 conditional-logit items from the REALISED band offset.

    For each parent, the chosen cell is the offset whose value is circularly
    nearest the realised reference-family band offset recorded in the
    displaced control arm of the outcome table (F1). The 32 candidate scores
    are the ddof0-standardised reference-family plane scores.
    """
    items = []
    for _, row in outcome.sort_values("parent_id").iterrows():
        parent_id = row["parent_id"]
        scores, offsets, period = _reference_family_profile(frame, parent_id)
        z = evt.standardize_profile(scores)
        chosen = _realized_chosen_cell(offsets, row["band_offset_ref"], period)
        items.append({"scores": z, "chosen": chosen})
    return items


def _extract_profile(scores, *, standardize=True):
    """Score-space EVT extraction through the production path.

    Returns the gaps dict and the available top-k ranks (those with finite
    spacings). Parents that fail the min_clusters=4 gate return None.
    """
    try:
        extracted = evt.extract_score_gaps(
            scores,
            standardize=standardize,
            min_separation=evt.EVTConfig.min_separation,
            min_clusters=evt.EVTConfig.min_clusters,
            top_k=_TOP_K,
        )
    except ValueError:
        return None, None
    gaps = extracted["gaps"]
    available_k = tuple(k for k in _TOP_K if k <= gaps["n_spacings"])
    return gaps, available_k


def _analyze_condition(condition, frame, outcome, bootstrap_seed):
    beta_items = _conditional_logit_items(frame, outcome)
    logit = evt.conditional_logit_beta(beta_items)
    beta = float(logit["beta"])

    rows = []
    parent_scales = []
    parent_mean_counts = []
    family_geff = []
    ref_profiles = []
    ref_lopo_rows = []
    n_maxima_rows = 0
    for parent_id, parent_grp in frame.groupby("parent_id", sort=False):
        ref_scores, _, _ = _reference_family_profile(frame, parent_id)
        ref_profiles.append(ref_scores)
        parent_scales_p = []
        parent_counts_p = []
        for family, family_grp in parent_grp.groupby("family", sort=False):
            ordered = family_grp.sort_values("offset_index")
            scores = ordered["plane_score"].to_numpy(dtype=float)
            gaps, available_k = _extract_profile(scores, standardize=True)
            if gaps is None:
                continue
            n_maxima = int(gaps["n_maxima"])
            identity = evt.extreme_gap_identity(gaps, top_k=available_k)
            scale = float(identity["scale_estimate"])
            old_scale = float(evt.recover_scale_old_formula(gaps, top_k=available_k))
            # F9: direct_geff uses softmax(beta * z) on the ddof0-standardised
            # profile (the same z the conditional-logit beta was fit on).
            z = evt.standardize_profile(scores)
            logits = beta * z
            weights = np.exp(logits - logits.max())
            probabilities = weights / weights.sum()
            family_geff.append(float(evt.direct_geff(probabilities)))
            rows.append(
                {
                    "condition": condition,
                    "parent_id": parent_id,
                    "family": family,
                    "n_maxima": n_maxima,
                    "top_gap_1": float(gaps.get(1, np.nan)),
                    "top_gap_2": float(gaps.get(2, np.nan)),
                    "top_gap_3": float(gaps.get(3, np.nan)),
                    "scale_estimate": scale,
                    "old_formula_scale_estimate": old_scale,
                }
            )
            n_maxima_rows += 1
            parent_scales_p.append(scale)
            parent_counts_p.append(n_maxima)
        if parent_scales_p:
            parent_scales.append(float(np.mean(parent_scales_p)))
            parent_mean_counts.append(float(np.mean(parent_counts_p)))
            # LOPO ladder rows use the reference-family profile only.
            ref_gaps, ref_k = _extract_profile(ref_scores, standardize=True)
            if ref_gaps is not None and len(ref_k) == len(_TOP_K):
                ref_lopo_rows.append(
                    [ref_gaps[1], ref_gaps[2], ref_gaps[3], ref_gaps["n_maxima"]]
                )

    n_attempts = 60 * evt.EVTConfig.n_families
    parent_coverage = float(n_maxima_rows / n_attempts)
    if parent_coverage < evt.EVTConfig.parent_coverage_threshold:
        raise ValueError(
            f"{condition} parent coverage {parent_coverage:.3f} below threshold "
            f"{evt.EVTConfig.parent_coverage_threshold:.2f}"
        )

    parent_scales = np.asarray(parent_scales, dtype=float)
    parent_counts = np.asarray(parent_mean_counts, dtype=float)
    boot = evt.parent_bootstrap(
        parent_scales, n_resamples=5000, seed=bootstrap_seed
    )

    # F8: matched-spectrum phase-randomised control.
    control = evt.matched_spectrum_control(np.asarray(ref_profiles), seed=bootstrap_seed)
    control_scales = []
    for profile in control:
        cgaps, ck = _extract_profile(profile, standardize=True)
        if cgaps is not None and len(ck) == len(_TOP_K):
            control_scales.append(
                evt.extreme_gap_identity(cgaps, top_k=ck)["scale_estimate"]
            )
    control_scales = np.asarray(control_scales, dtype=float)

    # F8: leave-one-parent-out model comparison on the reference family.
    scale_true = float(parent_scales.mean()) if parent_scales.size else float("nan")
    lopo = evt.lopo_model_comparison(np.asarray(ref_lopo_rows), scale_true=scale_true)

    # F7: honestly named finite-M parent bootstrap of the corrected-identity
    # scale; no Dirichlet-on-circle bias-removal claim.
    finite_m = evt.finite_m_calibration(
        parent_scales,
        n_maxima_counts=parent_counts,
        n_resamples=5000,
        seed=bootstrap_seed,
    )

    condition_summary = {
        "n_parents": 60,
        "n_maxima_rows": int(n_maxima_rows),
        "parent_coverage": parent_coverage,
        "top_k": list(_TOP_K),
        "scale_estimate": float(parent_scales.mean()) if parent_scales.size else float("nan"),
        "scale_ci_low": float(boot["ci_low"]),
        "scale_ci_high": float(boot["ci_high"]),
        "old_formula_scale_estimate": float(
            np.mean([r["old_formula_scale_estimate"] for r in rows])
        ),
        "direct_geff_mean": float(np.mean(family_geff)) if family_geff else float("nan"),
        "conditional_logit_beta": {
            "beta": beta,
            "se": float(logit["se"]),
            "log_likelihood": float(logit["log_likelihood"]),
            "n_choices": int(logit["n_choices"]),
            "mean_candidates": float(logit["mean_candidates"]),
            "converged": bool(logit["converged"]),
            "iterations": int(logit["iterations"]),
        },
        "matched_spectrum_control": {
            "control_scale_estimate": float(control_scales.mean())
            if control_scales.size
            else float("nan"),
            "n_control_profiles": int(control_scales.size),
        },
        "lopo_model_comparison": {
            # B3: the banked LOPO truth is the mean of the very banked parent
            # scales being compared (self-referential), so NO comparative
            # scientific claim is made; both MAE values are descriptive
            # diagnostics only. The discriminating LOPO test is the
            # manufactured external-truth one in the unit suite.
            "scale_true_source": "self_referential_mean_of_banked_parent_scales",
            "comparative_scientific_claim": "none",
            "corrected": {
                "lopo_mean_abs_error": float(
                    lopo["corrected"]["lopo_mean_abs_error"]
                ),
            },
            "old_formula": {
                "lopo_mean_abs_error": float(
                    lopo["old_formula"]["lopo_mean_abs_error"]
                ),
            },
        },
    }
    calibration_entry = {
        "n_parents": int(parent_scales.size),
        "naive_scale_estimate": float(finite_m["naive_scale_estimate"]),
        "bootstrap_ci_low": float(finite_m["bootstrap_ci_low"]),
        "bootstrap_ci_high": float(finite_m["bootstrap_ci_high"]),
        "mean_n_maxima": float(finite_m["mean_n_maxima"]),
        "interim_finite_m_rank_adjustment": finite_m["interim_finite_m_rank_adjustment"],
        "interim_is_calibrated_bias_correction": bool(
            finite_m["interim_is_calibrated_bias_correction"]
        ),
    }
    return rows, condition_summary, calibration_entry


def _load_repair_manifest(manifest_path):
    path = pathlib.Path(manifest_path)
    payload = _read_json(path, "provenance-repair-manifest")
    records = payload.get("records") or []
    if not records:
        raise ValueError("provenance-repair manifest has no records")
    mappings = records[0]["payload"]["mappings"]
    by_dest = {m["destination_relative"]: m for m in mappings}
    import_commit = records[0]["payload"].get("import_git_commit", "unknown")
    endpoint_grid_sha = records[0]["payload"].get("endpoint_grid_sha256")
    return by_dest, import_commit, endpoint_grid_sha


def _glass_index(name):
    match = re.search(r"glass_0*(\d+)", name)
    return int(match.group(1)) if match else -1


def _repaired_source_record(mapping, root):
    dest = root / mapping["destination_relative"]
    src = mapping["source"]
    return {
        "repaired_path": str(dest.resolve()),
        "repaired_sha256": sha256_file(dest),
        "upstream_original_path": src["path"],
        "upstream_original_sha256": src["sha256"],
        "generation_git_commit": mapping["generation_git_commit"],
    }


def _frames_value_equal(derived, bank, sort_key):
    """True when the rederived frame is value-equal to the bank copy after a
    stable sort by ``sort_key``."""
    a = derived.sort_values(by=sort_key).reset_index(drop=True)
    b = bank.sort_values(by=sort_key).reset_index(drop=True)
    if set(a.columns) != set(b.columns):
        return False
    b = b[a.columns]
    return a.equals(b)


def _build_input_provenance(
    score_paths, row_paths, endpoint_path, frames, outcomes, created_utc,
    repair_manifest, repair_root,
):
    """B4: durable input_provenance.json mapping every bank copy to its REAL
    Stage-0 repaired source. For each of the 15 inputs the entry records the
    repaired path+SHA, the upstream original path+SHA+generation commit, an
    executable selection/re-encoding rule, and an ACTUALLY rederived value-
    equality check (raw bytes identical for the six direct score copies;
    rederived values equal for the 60-shard size_n4096 reconstruction and the
    seven outcome reconstructions). The endpoint grid records both its raw
    file SHA and its semantic SHA."""
    root = pathlib.Path(repair_root).resolve()
    by_dest, import_commit, endpoint_grid_sha = _load_repair_manifest(repair_manifest)
    inputs = []
    # ---- plane scores: six direct copies + one 60-shard reconstruction ----
    score_sort_key = ["parent_id", "family", "offset_index"]
    for condition in evt.CONDITION_ORDER:
        bank_path = pathlib.Path(score_paths[condition])
        bank_advisory = sha256_file(bank_path)
        bank_frame = pd.read_parquet(bank_path)
        if condition == "size_n4096":
            shard_maps = sorted(
                [m for d, m in by_dest.items()
                 if "size_n4096__glass_" in d and d.endswith("_plane_scores.parquet")],
                key=lambda m: _glass_index(m["destination_relative"]),
            )
            if len(shard_maps) != 60:
                raise ValueError(
                    f"expected 60 size_n4096 score shards, found {len(shard_maps)}"
                )
            sources = [_repaired_source_record(m, root) for m in shard_maps]
            rederived = pd.concat(
                [pd.read_parquet(root / m["destination_relative"]) for m in shard_maps],
                ignore_index=True,
            )
            equal = _frames_value_equal(rederived, bank_frame, score_sort_key)
            rule = (
                "concat 60 size_n4096 glass shards ordered by glass_index "
                "[0..59]; sort by parent_id/family/offset_index; values equal "
                "to the banked single-file copy (no single repaired n4096 file)"
            )
            check = {
                "status": "verified" if equal else "failed",
                "method": "rederived values equal",
                "row_count": int(len(bank_frame)),
                "n_shards": 60,
            }
        else:
            dest_rel = next(
                d for d in by_dest
                if d.endswith(f"{condition}_plane_scores.parquet")
            )
            mapping = by_dest[dest_rel]
            sources = [_repaired_source_record(mapping, root)]
            repaired = root / dest_rel
            equal = sha256_file(repaired) == bank_advisory
            rule = "direct copy of the repaired plane_scores parquet; raw bytes identical"
            check = {
                "status": "verified" if equal else "failed",
                "method": "raw bytes identical",
                "row_count": int(len(bank_frame)),
            }
        inputs.append({
            "condition": condition,
            "artifact_type": "plane_scores",
            "bank_copy_path": str(bank_path.resolve()),
            "bank_copy_advisory_sha256": bank_advisory,
            "bank_copy_content_digest": evt.content_digest(bank_frame),
            "repaired_sources": sources,
            "selection_reencoding_rule": rule,
            "value_equality_check": check,
            "validated": bool(equal),
        })
    # ---- outcome rows: seven reconstructions from repaired outcome tables ----
    outcome_cols = ["parent_id", "arm", "band_offset_ref"]
    for condition in evt.CONDITION_ORDER:
        bank_path = pathlib.Path(row_paths[condition])
        bank_advisory = sha256_file(bank_path)
        bank_outcome = pd.read_parquet(bank_path)
        if condition == "size_n4096":
            shard_maps = sorted(
                [m for d, m in by_dest.items()
                 if "size_n4096__glass_" in d and d.endswith("_rows.parquet")],
                key=lambda m: _glass_index(m["destination_relative"]),
            )
            if len(shard_maps) != 60:
                raise ValueError(
                    f"expected 60 size_n4096 row shards, found {len(shard_maps)}"
                )
            sources = [_repaired_source_record(m, root) for m in shard_maps]
            raw = pd.concat(
                [pd.read_parquet(root / m["destination_relative"]) for m in shard_maps],
                ignore_index=True,
            )
        else:
            dest_rel = next(
                d for d in by_dest
                if d.endswith(f"{condition}.parquet")
                and not d.endswith("_plane_scores.parquet")
            )
            mapping = by_dest[dest_rel]
            sources = [_repaired_source_record(mapping, root)]
            raw = pd.read_parquet(root / dest_rel)
        rederived = (
            raw[raw["arm"] == _REQUIRED_OUTCOME_ARM][outcome_cols]
            .sort_values("parent_id")
            .reset_index(drop=True)
        )
        equal = rederived.equals(
            bank_outcome.sort_values("parent_id").reset_index(drop=True)[outcome_cols]
        )
        rule = (
            f"select arm=={_REQUIRED_OUTCOME_ARM!r} from the repaired outcome "
            f"table; project {outcome_cols}; sort by parent_id"
            + ("; concat 60 glass row shards first" if condition == "size_n4096" else "")
        )
        check = {
            "status": "verified" if equal else "failed",
            "method": "rederived values equal",
            "row_count": int(len(bank_outcome)),
            "arm_values": [_REQUIRED_OUTCOME_ARM],
        }
        if condition == "size_n4096":
            check["n_shards"] = 60
        inputs.append({
            "condition": condition,
            "artifact_type": "outcome_rows",
            "bank_copy_path": str(bank_path.resolve()),
            "bank_copy_advisory_sha256": bank_advisory,
            "bank_copy_content_digest": evt.content_digest(bank_outcome),
            "repaired_sources": sources,
            "selection_reencoding_rule": rule,
            "value_equality_check": check,
            "validated": bool(equal),
        })
    # ---- endpoint grid: both raw file SHA and semantic SHA ----
    endpoint_bank = pathlib.Path(endpoint_path)
    endpoint_advisory = sha256_file(endpoint_bank)
    endpoint_payload = _read_json(endpoint_bank, "endpoint-grid")
    semantic = _validate_endpoint_grid(endpoint_payload)
    semantic_digest = canonical_hash(semantic)
    repaired_endpoint = root.parent / "endpoint_grid.json"
    inputs.append({
        "condition": "shared",
        "artifact_type": "endpoint_grid",
        "bank_copy_path": str(endpoint_bank.resolve()),
        "bank_copy_advisory_sha256": endpoint_advisory,
        "bank_copy_content_digest": semantic_digest,
        "semantic_sha256": semantic_digest,
        "repaired_sources": [{
            "repaired_path": str(repaired_endpoint.resolve()),
            "repaired_sha256": sha256_file(repaired_endpoint),
            "upstream_original_path": str(repaired_endpoint.resolve()),
            "upstream_original_sha256": endpoint_grid_sha or semantic_digest,
            "generation_git_commit": import_commit,
        }],
        "selection_reencoding_rule": (
            "endpoint_grid chain; payload canonical (semantic) SHA-256 pinned"
        ),
        "value_equality_check": {
            "status": "verified" if semantic_digest == _EXPECTED_SHAS["endpoint_grid"] else "failed",
            "method": "semantic SHA-256 match",
        },
        "validated": semantic_digest == _EXPECTED_SHAS["endpoint_grid"],
    })
    all_validated = all(entry["validated"] for entry in inputs)
    return {
        "created_utc": created_utc,
        "produced_by": "m02_evt_stage0",
        "n_inputs": int(len(inputs)),
        "validated": bool(all_validated),
        "inputs": inputs,
    }


def _write_outputs(output, targets, maxima_rows, summary_rows, freeze, calibration, provenance, created_utc):
    maxima_frame = pd.DataFrame(maxima_rows)
    summary_frame = pd.DataFrame(summary_rows)
    config = {
        "produced_by": "m02_evt_stage0",
        "created_utc": created_utc,
        "n_conditions": evt.EVTConfig.n_conditions,
        "top_k": list(_TOP_K),
        "min_separation": evt.EVTConfig.min_separation,
        "min_clusters": evt.EVTConfig.min_clusters,
    }
    extra = {
        "codimension_created_utc": created_utc,
        "n_new_proposals": "0",
        "aqs_rows_written": "0",
    }
    installed = []
    with tempfile.TemporaryDirectory(prefix=".m02-evt-", dir=output) as temp_dir:
        temporary = pathlib.Path(temp_dir)
        # targets order: [0] freeze, [1] calibration, [2] provenance,
        # [3] maxima parquet, [4] summary parquet.
        maxima_temp = temporary / targets[3].name
        summary_temp = temporary / targets[4].name
        registry.write_table(
            maxima_frame,
            maxima_temp,
            produced_by="m02_parent_cluster_maxima",
            config=config,
            extra=extra,
        )
        registry.write_table(
            summary_frame,
            summary_temp,
            produced_by="m02_per_condition_summary",
            config=config,
            extra=extra,
        )
        # B2: durable content digests (values+schema, metadata-excluded) plus
        # advisory raw-byte SHAs (metadata-dependent) stamped with the HEAD at
        # which they were computed. The content digest is the durable final
        # identifier; the advisory SHA is only valid at this HEAD.
        head_sha = registry._git_commit()
        freeze["advisory_head_sha"] = head_sha
        freeze["output_digests"] = {
            "parent_cluster_maxima.parquet": {
                "content_digest": evt.content_digest(maxima_frame),
                "advisory_sha256": sha256_file(maxima_temp),
            },
            "per_condition_summary.parquet": {
                "content_digest": evt.content_digest(summary_frame),
                "advisory_sha256": sha256_file(summary_temp),
            },
        }
        freeze_temp = temporary / targets[0].name
        calib_temp = temporary / targets[1].name
        provenance_temp = temporary / targets[2].name
        freeze_temp.write_text(
            json.dumps(freeze, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        calib_temp.write_text(
            json.dumps(calibration, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        provenance_temp.write_text(
            json.dumps(provenance, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        sources = (freeze_temp, calib_temp, provenance_temp, maxima_temp, summary_temp)
        for source, destination in zip(sources, targets):
            try:
                os.link(source, destination)
                installed.append(destination)
            except FileExistsError as exc:
                for dest in reversed(installed):
                    dest.unlink()
                raise ValueError(f"output already exists: {exc.filename}") from exc


def build_parser():
    parser = argparse.ArgumentParser(
        description="M02 corrected-EVT and finite-M calibration stage-0 driver"
    )
    parser.add_argument("--base-n1024-t007-scores", required=True)
    parser.add_argument("--depth-t005-scores", required=True)
    parser.add_argument("--depth-t011-scores", required=True)
    parser.add_argument("--depth-t035-scores", required=True)
    parser.add_argument("--depth-t0035-scores", required=True)
    parser.add_argument("--size-n256-scores", required=True)
    parser.add_argument("--size-n4096-scores", required=True)
    parser.add_argument("--base-n1024-t007-rows", required=True)
    parser.add_argument("--depth-t005-rows", required=True)
    parser.add_argument("--depth-t011-rows", required=True)
    parser.add_argument("--depth-t035-rows", required=True)
    parser.add_argument("--depth-t0035-rows", required=True)
    parser.add_argument("--size-n256-rows", required=True)
    parser.add_argument("--size-n4096-rows", required=True)
    parser.add_argument("--endpoint-grid", required=True)
    parser.add_argument("--provenance-repair-manifest", required=True)
    parser.add_argument("--provenance-repair-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--created-utc", required=True)
    parser.add_argument("--bootstrap-seed", required=True, type=int)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    _validate_created_utc(args.created_utc)
    output, targets = _validate_output(args.output_dir)
    evt.assert_zero_new_runs(0, 0)
    frames, outcomes, endpoint, score_paths, row_paths, endpoint_path = _load_inputs(args)
    maxima_rows = []
    summary_rows = []
    freeze_conditions = {}
    calibration_conditions = {}
    for condition in evt.CONDITION_ORDER:
        rows, summary_entry, calibration_entry = _analyze_condition(
            condition, frames[condition], outcomes[condition], args.bootstrap_seed
        )
        maxima_rows.extend(rows)
        summary_rows.append(
            {"condition": condition, **{k: v for k, v in summary_entry.items() if k != "top_k"}}
        )
        freeze_conditions[condition] = summary_entry
        calibration_conditions[condition] = calibration_entry
    n_score_rows = sum(len(frames[c]) for c in evt.CONDITION_ORDER)
    freeze = {
        "created_utc": args.created_utc,
        "produced_by": "m02_evt_stage0",
        "n_conditions": evt.EVTConfig.n_conditions,
        "n_parents_per_condition": evt.EVTConfig.n_parents_per_condition,
        "n_families": evt.EVTConfig.n_families,
        "n_offsets": evt.EVTConfig.n_offsets,
        "n_score_rows": int(n_score_rows),
        "n_new_runs": 0,
        "aqs_rows_written": 0,
        "top_k": list(_TOP_K),
        "min_separation": evt.EVTConfig.min_separation,
        "min_clusters": evt.EVTConfig.min_clusters,
        "parent_coverage_threshold": evt.EVTConfig.parent_coverage_threshold,
        "holm_boundary": evt.EVTConfig.holm_boundary,
        "n_threads": evt.EVTConfig.n_threads,
        "source_sha256": _EXPECTED_SHAS,
        "conditions": freeze_conditions,
        "predicted_ordering": {
            "name": "M02_EVT_gap_ladder",
            "identity": "E[D_k]=s/k",
            "top_k": list(_TOP_K),
            "inferential": False,
            "ordering": [
                cond
                for cond, _ in sorted(
                    freeze_conditions.items(),
                    key=lambda item: item[1]["scale_estimate"],
                    reverse=True,
                )
            ],
        },
        # Disclosed limitations of the descriptive statistics (not inferential
        # claims): the matched-spectrum control is a phase-randomised null
        # reference, not a calibrated bias correction; the min_clusters=4 gate
        # drops below-coverage parents and coverage is reported per condition;
        # direct_geff is a bounded Herfindahl reciprocal sensitive to beta.
        "limitations": {
            "matched_spectrum_control": (
                "phase-randomised surrogate preserving the circular power "
                "spectrum; a null-distribution reference, not a calibrated "
                "bias correction"
            ),
            "min_clusters_gate": (
                "profiles with fewer than four circular cluster maxima are "
                "dropped; per-condition parent coverage is reported and ranges "
                "0.925 to 1.000; dropped profiles could bias the mean scale if "
                "the drop is informative"
            ),
            "direct_geff": (
                "Herfindahl reciprocal of softmax(beta*z); descriptive and "
                "bounded in [1, 32], sensitive to the promoted beta; not an "
                "inferential statistic"
            ),
        },
    }
    calibration = {
        "created_utc": args.created_utc,
        "produced_by": "m02_evt_stage0",
        "n_conditions": evt.EVTConfig.n_conditions,
        "top_k": list(_TOP_K),
        "conditions": calibration_conditions,
    }
    provenance = _build_input_provenance(
        score_paths, row_paths, endpoint_path, frames, outcomes, args.created_utc,
        args.provenance_repair_manifest, args.provenance_repair_root,
    )
    if not provenance["validated"]:
        raise ValueError("input provenance value-equality check failed")
    evt.assert_zero_new_runs(freeze["n_new_runs"], freeze["aqs_rows_written"])
    _write_outputs(
        output, targets, maxima_rows, summary_rows, freeze, calibration,
        provenance, args.created_utc,
    )
    summary = {
        "aqs_rows_written": 0,
        "n_conditions": evt.EVTConfig.n_conditions,
        "n_new_runs": 0,
        "n_parents_per_condition": evt.EVTConfig.n_parents_per_condition,
        "n_score_rows": int(n_score_rows),
        "output_dir": str(output),
    }
    print(json.dumps(summary, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
