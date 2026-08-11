#!/usr/bin/env python
"""Deterministic producer for the release-closure values of the manuscript.

Every quantity here is recomputed from a banked input that already ships in
this release. Nothing is read from a network, a temporary file or an absolute
path outside the release tree, and no value is copied from the manuscript.

The producer covers the manuscript and supplement numbers that no earlier producer
emitted:

  basin       the 240-configuration dose ladder, the basin-identity agreement,
              the basin-preserving count and the numerical tolerance scale
  mechanics   the exact-healed same-parent mechanics denominator
  parity      the joint pooled percentile and the measurability-filtered
              label-free retention bound
  prospective the one-sided paired Wilcoxon signed-rank statistic
  menu        the two-family low-index menu census, map cohort and scale-up
  u1          the candidate-pair availability count
  kink        the held-out parent-glass replication count

Two runs of this script must produce byte-identical output. The payload records
release-relative input paths and their SHA-256 digests, so the payload digest is
the same in every copy of the release tree.

Usage:
    recompute_release_closure.py --data DIR --output PATH
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

#: Basin identity is recorded by the campaign as a boolean flag. The flag is
#: cross-checked here against an independent inherent-energy-change indicator at
#: this threshold; the two must agree on every configuration.
BASIN_IDENTITY_THRESHOLD = 1e-9

#: The five scale-up conditions whose scanned two-family menu census the manuscript
#: pools, and the map cohort's two low-index families.
SCALEUP_CONDITIONS = (
    "scaleup base_n1024_t007",
    "scaleup size_n256",
    "scaleup depth_t005",
    "scaleup depth_t011",
    "scaleup depth_t035",
)
LOW_INDEX_FAMILY_KEY = "(0, 1)"
LOW_INDEX_FAMILY_IDS = ("0", "1")

INPUTS = {
    "dose_rows": "analyses/dose_rows_tprep035.parquet",
    "mechanics_baseline": "stage0/mechanics_baseline/mechanics_baseline.parquet",
    "parity_joint": "stage0/parity_joint/parity_scaleup_joint.parquet",
    "parity_result": "analyses/parity_result.json",
    "plane_selector": "results/plane_selector.parquet",
    "blind_orient": "analyses/blind_orient_result.json",
    "u1_closure": "stage0/u1_closure_v2/u1_closure.json",
    "critical_mode_gate": "analyses/critical_mode_gate_result.json",
}


class Failure(RuntimeError):
    """Fail-closed producer error."""


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def two_significant_figures(value: float) -> float:
    """The two-significant-figure decimal scale of a positive value."""
    return float(f"{float(value):.1e}")


# --------------------------------------------------------------------------- #


def basin_block(data: pathlib.Path, checks: dict, discrepancies: list) -> dict:
    frame = pd.read_parquet(data / INPUTS["dose_rows"])
    doses = sorted(float(value) for value in frame["dose"].unique())
    smallest = doses[0]
    per_dose = frame.groupby("dose").size().to_dict()
    changed = frame["basin_changed"].astype(bool).to_numpy()
    magnitude = frame["du_inherent"].abs().to_numpy(dtype=np.float64)
    indicator_unchanged = magnitude <= BASIN_IDENTITY_THRESHOLD
    agreement = int((indicator_unchanged == ~changed).sum())
    unchanged = frame.loc[~changed]
    max_unchanged = float(magnitude[~changed].max())
    min_changed = float(magnitude[changed].min())
    tolerance = two_significant_figures(max_unchanged)
    at_smallest = frame.loc[np.isclose(frame["dose"].to_numpy(dtype=np.float64), smallest)]

    checks["basin.n_configurations_is_240"] = len(frame) == 240
    checks["basin.n_parent_glasses_is_30"] = int(frame["parent_id"].nunique()) == 30
    checks["basin.four_doses_of_sixty"] = sorted(per_dose.values()) == [60, 60, 60, 60]
    checks["basin.single_preparation_temperature"] = frame["T_prep"].nunique() == 1
    checks["basin.indicator_agrees_on_every_configuration"] = agreement == len(frame)
    checks["basin.every_preserved_configuration_at_smallest_dose"] = bool(
        np.allclose(unchanged["dose"].to_numpy(dtype=np.float64), smallest)
    )
    checks["basin.preserved_and_changed_groups_are_separated"] = max_unchanged < min_changed
    for name, passed in checks.items():
        if name.startswith("basin.") and not passed:
            discrepancies.append(name)

    return {
        "n_configurations": int(len(frame)),
        "n_parent_glasses": int(frame["parent_id"].nunique()),
        "dose_ladder": doses,
        "smallest_dose_amplitude": smallest,
        "preparation_temperature": float(frame["T_prep"].iloc[0]),
        "n_configurations_at_smallest_dose": int(len(at_smallest)),
        "n_basin_preserved_total": int((~changed).sum()),
        "n_basin_preserved_at_smallest_dose": int(
            (~at_smallest["basin_changed"].astype(bool)).sum()
        ),
        "identity_threshold": BASIN_IDENTITY_THRESHOLD,
        "n_configurations_where_indicators_agree": agreement,
        "max_abs_inherent_change_preserved": max_unchanged,
        "min_abs_inherent_change_changed": min_changed,
        "stated_numerical_tolerance": tolerance,
        "stated_numerical_tolerance_rule": (
            "two-significant-figure decimal scale of the largest inherent-state "
            "change among the basin-preserving configurations"
        ),
        "nested_rows_not_independent": True,
    }


def mechanics_block(data: pathlib.Path, checks: dict, discrepancies: list) -> dict:
    frame = pd.read_parquet(data / INPUTS["mechanics_baseline"])
    rows = frame.loc[frame["metric"] == "denominator_healed_n"]
    checks["mechanics.one_healed_denominator_row"] = len(rows) == 1
    if len(rows) != 1:
        discrepancies.append("mechanics.one_healed_denominator_row")
        raise Failure("mechanics baseline does not carry exactly one healed denominator row")
    row = rows.iloc[0]
    healed = int(round(float(row["value"])))
    cohort = int(row["n"])
    checks["mechanics.healed_not_greater_than_cohort"] = healed <= cohort
    if healed > cohort:
        discrepancies.append("mechanics.healed_not_greater_than_cohort")
    return {
        "exact_healed_denominator": healed,
        "cohort_size": cohort,
        "dose": float(row["dose"]),
        "criterion": str(row["note"]),
    }


def parity_block(data: pathlib.Path, checks: dict, discrepancies: list) -> dict:
    joint = pd.read_parquet(data / INPUTS["parity_joint"])
    scaleup = joint.loc[joint["dataset"] == "scaleup", "soft10_percentile"]
    percentile = float(scaleup.mean())

    result = json.loads((data / INPUTS["parity_result"]).read_text())
    retention = result["plane_retention"]
    measurable = retention["label_free_slab_1.5_measurable_only"]
    banked_upper = retention[
        "label_free_slab_1.5_all_30_treating_unmeasurable_as_retained_upper_bound"
    ]
    denominator = int(banked_upper["n"])
    n_measurable = int(retention["n_measurable_in_low_index_basis"])
    lower = int(measurable["k"])
    unmeasurable = denominator - n_measurable
    upper = lower + unmeasurable

    checks["parity.scaleup_percentile_over_420_rows"] = int(scaleup.notna().sum()) == 420
    checks["parity.measurable_denominator_matches"] = int(measurable["n"]) == n_measurable
    checks["parity.upper_bound_matches_banked"] = upper == int(banked_upper["k"])
    for name in (
        "parity.scaleup_percentile_over_420_rows",
        "parity.measurable_denominator_matches",
        "parity.upper_bound_matches_banked",
    ):
        if not checks[name]:
            discrepancies.append(name)

    return {
        "joint_pooled_percentile": percentile,
        "n_scaleup_rows": int(scaleup.notna().sum()),
        "label_free_bound_lower_k": lower,
        "label_free_bound_upper_k": upper,
        "bound_denominator": denominator,
        "n_measurable_in_low_index_basis": n_measurable,
        "n_unmeasurable": unmeasurable,
        "bound_rule": (
            "lower counts only measurable retentions, upper adds every "
            "unmeasurable glass, both on the same 30-parent denominator"
        ),
    }


def prospective_block(data: pathlib.Path, checks: dict, discrepancies: list) -> dict:
    frame = pd.read_parquet(data / INPUTS["plane_selector"])
    table = frame.pivot_table(
        index="parent_id", columns="arm", values="abs_placement_error", aggfunc="first"
    )
    difference = (
        table["high_softness_plane"] - table["low_softness_plane"]
    ).to_numpy(dtype=np.float64)
    checks["prospective.thirty_finite_paired_differences"] = bool(
        len(difference) == 30 and np.all(np.isfinite(difference))
    )
    if not checks["prospective.thirty_finite_paired_differences"]:
        discrepancies.append("prospective.thirty_finite_paired_differences")
        raise Failure("prospective selector table is not 30 finite paired differences")
    test = wilcoxon(difference, alternative="less")
    return {
        "signed_rank_statistic": float(test.statistic),
        "p_value_one_sided": float(test.pvalue),
        "median_high_minus_low": float(np.median(difference)),
        "n_parent_glasses": int(len(difference)),
        "n_favouring_high_softness": int((difference < 0).sum()),
        "alternative": "less",
    }


def menu_block(data: pathlib.Path, checks: dict, discrepancies: list) -> dict:
    blind = json.loads((data / INPUTS["blind_orient"]).read_text())
    census = blind["can_structure_predict_the_orientation"]["family_census"]
    map_denominator = int(blind["can_structure_predict_the_orientation"]["n_glasses"])
    map_count = sum(int(census[key]) for key in LOW_INDEX_FAMILY_IDS if key in census)

    per_condition = {}
    for condition in SCALEUP_CONDITIONS:
        block = blind["prospective_artifacts"]["per_condition"][condition]
        per_condition[condition.replace("scaleup ", "")] = {
            "count_in_two_family_menu": int(
                block["scanned_menu_census"].get(LOW_INDEX_FAMILY_KEY, 0)
            ),
            "n_parent_glasses": int(block["n_glasses"]),
        }
    scaleup_total = sum(item["count_in_two_family_menu"] for item in per_condition.values())
    scaleup_denominator = sum(item["n_parent_glasses"] for item in per_condition.values())
    family_menu_size = len(blind["per_family_rho_all_16"])

    checks["menu.map_denominator_is_30"] = map_denominator == 30
    checks["menu.five_scaleup_conditions_of_sixty"] = sorted(
        item["n_parent_glasses"] for item in per_condition.values()
    ) == [60, 60, 60, 60, 60]
    checks["menu.scaleup_denominator_is_300"] = scaleup_denominator == 300
    checks["menu.family_menu_has_sixteen_members"] = family_menu_size == 16
    for name in (
        "menu.map_denominator_is_30",
        "menu.five_scaleup_conditions_of_sixty",
        "menu.scaleup_denominator_is_300",
        "menu.family_menu_has_sixteen_members",
    ):
        if not checks[name]:
            discrepancies.append(name)

    return {
        "map_low_index_count": map_count,
        "map_denominator": map_denominator,
        "map_rule": "realised reference-family census of the two low-index families",
        "scaleup_per_condition": per_condition,
        "scaleup_total": scaleup_total,
        "scaleup_denominator": scaleup_denominator,
        "family_menu_size": family_menu_size,
    }


def u1_block(data: pathlib.Path, checks: dict, discrepancies: list) -> dict:
    closure = json.loads((data / INPUTS["u1_closure"]).read_text())
    pair = closure["balanced_high_low_pair"]
    available = int(pair["exists_out_of_n_glasses"])
    cohort = int(pair["n_glasses"])
    checks["u1.pair_available_on_every_glass"] = available == cohort
    if not checks["u1.pair_available_on_every_glass"]:
        discrepancies.append("u1.pair_available_on_every_glass")
    return {
        "candidate_pairs_available": available,
        "n_parent_glasses": cohort,
        "distance_tolerance": float(pair["distance_tolerance"]),
        "min_edit_separation": float(pair["min_edit_separation"]),
        "design_was_run": False,
    }


def kink_block(data: pathlib.Path, checks: dict, discrepancies: list) -> dict:
    gate = json.loads((data / INPUTS["critical_mode_gate"]).read_text())
    primary = int(gate["LEG_1_stage1_reproduction"]["n_glasses_primary"])
    listed = len(gate["LEG_1_stage1_reproduction"]["primary_glasses"])
    better = int(
        gate["LEG_2_mode_shape_PASSED"]["signed_profile_kink_vs_lowest_fourier_mode"][
            "n_glasses_better"
        ]
    )
    checks["kink.primary_cohort_matches_its_roster"] = primary == listed
    checks["kink.kink_wins_on_every_primary_glass"] = better == primary
    for name in (
        "kink.primary_cohort_matches_its_roster",
        "kink.kink_wins_on_every_primary_glass",
    ):
        if not checks[name]:
            discrepancies.append(name)
    return {
        "n_primary_glasses": primary,
        "n_glasses_kink_beats_lowest_fourier_mode": better,
    }


# --------------------------------------------------------------------------- #


def build(data: pathlib.Path) -> dict:
    inputs = {}
    for name, relative in sorted(INPUTS.items()):
        path = data / relative
        if not path.is_file():
            raise Failure(f"banked input is missing: {relative}")
        inputs[name] = {
            "path": "data/" + relative,
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }

    checks: dict[str, bool] = {}
    discrepancies: list[str] = []
    results = {
        "basin": basin_block(data, checks, discrepancies),
        "mechanics": mechanics_block(data, checks, discrepancies),
        "parity": parity_block(data, checks, discrepancies),
        "prospective": prospective_block(data, checks, discrepancies),
        "menu": menu_block(data, checks, discrepancies),
        "u1": u1_block(data, checks, discrepancies),
        "kink": kink_block(data, checks, discrepancies),
    }

    payload = {
        "producer": "a071_release_closure_producer",
        "purpose": (
            "recompute the manuscript and supplement values that no other producer "
            "emits, from banked inputs that already ship in this release"
        ),
        "schema_version": 1,
        "independent_unit": "parent glass",
        "nested_rows_treated_as_independent": False,
        "inputs": inputs,
        "checks": checks,
        "discrepancies": sorted(discrepancies),
        "results": results,
        "status": "VERIFIED" if not discrepancies else "FAILED",
    }
    return payload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="the release data/ directory")
    parser.add_argument("--output", required=True, help="destination JSON path")
    args = parser.parse_args(argv)

    data = pathlib.Path(args.data).resolve()
    payload = build(data)
    document = {
        "payload": payload,
        "payload_sha256": hashlib.sha256(canonical(payload).encode("utf-8")).hexdigest(),
    }
    out = pathlib.Path(args.output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{payload['status']}  {document['payload_sha256']}  {out}")
    return 0 if payload["status"] == "VERIFIED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
