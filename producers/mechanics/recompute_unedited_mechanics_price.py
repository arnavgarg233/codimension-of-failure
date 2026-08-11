#!/usr/bin/env python3
"""Recompute the mechanical price of the blind structural selector.

The blind structural selector is the ``high_softness_plane`` arm. Its own
mechanical price was unreported for as long as no unedited reference shear
existed for the 30 prospective parent glasses that
``data/results/plane_selector.parquet`` scores: the deposit carries three
edited arms per glass and no unedited arm, so no ratio to the unedited parent
could be formed from it. ``scripts/unedited_mechanics_producer.py`` ran that
missing shear and banked one deterministic checkpoint per glass under
``data/mechanics_price/shears/``. This producer joins those checkpoints to the
deposited edited arms and forms the paired price from the raw quantities.

What is recomputed here, and what is not
----------------------------------------
Recomputed from raw shipped inputs: the whole primary block, the 30 parent
glasses prepared at ``T_prep = 0.07``. Every ratio, every median, every
percentile interval, every ratio of means, every retention count and the
per-glass tail come out of the 30 banked unedited checkpoints and the deposited
edited arms, with no banked summary consulted.

Not recomputed here: the matched-cohort block, the 60 parent glasses prepared
at ``T_prep = 0.035``. Its unedited denominator is the oracle lane's own 60
per-glass checkpoints, which are not part of this release, so those values are
re-read from the banked artifact by ``verify/reproduce_letter_values.py`` and
are labelled as re-read rather than recomputed.

Estimator, taken from the banked artifact and not reinvented
-----------------------------------------------------------
Percentile bootstrap resampling the parent glass with replacement,
``np.random.default_rng(20260731)`` then ``integers(0, 30, size=(100000, 30))``,
interval ``np.quantile(samples, [0.025, 0.975])``. One index matrix is drawn and
shared by every arm, every endpoint and every contrast, so every contrast is
paired on the same glass sets. The point estimate is the median over the 30
paired per-glass values. Ratios of means are ``mean(edited) / mean(unedited)``.
The joint retention rule is the deposited one: captured within 1.5 diameters
and ``peak_ratio >= 0.95`` and ``over_ratio >= 0.90``.

Gates, all required for ``status = VERIFIED``
---------------------------------------------
1. Checkpoint identity. The canonical payload digest of each of the 30 banked
   checkpoints must reproduce the digest the banked artifact records for that
   parent seed, so the raw inputs behind this recomputation are the raw inputs
   behind the banked artifact.
2. Cohort identity. The 30 checkpoint parent seeds must be
   ``910000 + 1013 i``, the deposit must carry exactly those 30 seeds and the
   three named arms, and the deposited preparation temperature must be 0.07.
3. Banked agreement. Every quantity recomputed here must equal the
   corresponding leaf of the banked artifact's primary block at an absolute
   difference of exactly zero. The recomputation and the banked artifact share
   the estimator and the raw inputs, so nothing weaker than zero is admissible.

Usage:
    recompute_unedited_mechanics_price.py --output PATH
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parent.parent.parent
DEFAULT_CHECKPOINT_DIR = REPO / "data/mechanics_price/shears"
DEFAULT_DEPOSIT = REPO / "data/results/plane_selector.parquet"
DEFAULT_BANKED = REPO / "data/mechanics_price/unedited_mechanics_baseline.json"

SEED0 = 910_000
PARENT_SEED_STRIDE = 1013
N_PARENTS = 30
T_PREP = 0.07
ARMS = ("high_softness_plane", "low_softness_plane", "displaced")
BLIND_ARM = "high_softness_plane"
COMPARATORS = ("low_softness_plane", "displaced")
ENDPOINTS = ("peak_stress", "overshoot", "shear_modulus")
BOOTSTRAP_SEED = 20_260_731
BOOTSTRAP_N = 100_000
PEAK_THRESHOLD = 0.95
OVER_THRESHOLD = 0.90
N_TAIL = 5


class Failure(RuntimeError):
    """Fail-closed recomputation error."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def canonical_bytes(value: object) -> bytes:
    return (canonical(value) + "\n").encode()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def parent_seeds() -> list[int]:
    return [SEED0 + PARENT_SEED_STRIDE * index for index in range(N_PARENTS)]


def resolve_pointer(root: object, pointer: str) -> object:
    node = root
    for part in pointer.split("/"):
        if part == "":
            continue
        node = node[int(part)] if isinstance(node, list) else node[part]
    return node


# --------------------------------------------------------------------------- #
# raw inputs
# --------------------------------------------------------------------------- #


def read_checkpoints(directory: Path, banked: dict) -> tuple[dict, dict]:
    """Read the 30 banked unedited shears and check each payload digest."""
    seeds = parent_seeds()
    recorded = banked["payload"]["unedited_baseline"]["checkpoints"]
    unedited: dict[int, dict] = {}
    digests: dict[str, dict] = {}
    for index, seed in enumerate(seeds):
        path = directory / f"unedited_p{index:03d}_s{seed}.json"
        if not path.is_file():
            raise Failure(f"missing unedited checkpoint {path.name}")
        document = json.loads(path.read_text())
        payload = document["payload"]
        observed = hashlib.sha256(canonical(payload).encode("utf-8")).hexdigest()
        if observed != document["payload_sha256"]:
            raise Failure(f"{path.name} does not match its own payload digest")
        if str(seed) not in recorded:
            raise Failure(f"banked artifact records no checkpoint for seed {seed}")
        if recorded[str(seed)]["checkpoint"] != path.name:
            raise Failure(f"banked artifact names another checkpoint for seed {seed}")
        digests[str(seed)] = {
            "checkpoint": path.name,
            "file_sha256": sha256_file(path),
            "payload_sha256": observed,
            "banked_payload_sha256": recorded[str(seed)]["payload_sha256"],
            "reproduced": bool(observed == recorded[str(seed)]["payload_sha256"]),
        }
        if int(payload["parent_seed"]) != seed or int(payload["parent_index"]) != index:
            raise Failure(f"{path.name} carries the wrong parent identity")
        if str(payload["arm"]) != "unedited":
            raise Failure(f"{path.name} is not an unedited reference shear")
        if float(payload["T_prep"]) != T_PREP:
            raise Failure(f"{path.name} is not the T_prep = {T_PREP} condition")
        unedited[seed] = payload
    return unedited, digests


def read_deposit(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    frame["parent_seed"] = frame["parent_seed"].astype(int)
    if sorted(frame["arm"].astype(str).unique()) != sorted(ARMS):
        raise Failure("the deposit does not carry the three plane-selector arms")
    if sorted(frame["parent_seed"].unique().tolist()) != parent_seeds():
        raise Failure("the deposit parent seeds are not 910000 + 1013 i over 30 glasses")
    if not np.allclose(frame["T_prep"].to_numpy(float), T_PREP, rtol=0.0, atol=0.0):
        raise Failure(f"the deposit is not the T_prep = {T_PREP} condition")
    return frame


# --------------------------------------------------------------------------- #
# the price
# --------------------------------------------------------------------------- #


def price_block(unedited: dict, deposit: pd.DataFrame) -> dict:
    seeds = parent_seeds()
    reference = {
        key: np.array([unedited[seed][key] for seed in seeds], dtype=float)
        for key in ENDPOINTS
    }
    edited: dict[str, dict[str, np.ndarray]] = {}
    captured: dict[str, np.ndarray] = {}
    for arm in ARMS:
        rows = deposit[deposit["arm"].astype(str) == arm]
        block = rows.set_index(rows["parent_seed"].astype(int)).reindex(seeds)
        edited[arm] = {key: block[key].to_numpy(float) for key in ENDPOINTS}
        captured[arm] = block["captured"].to_numpy(bool)

    # One index matrix, drawn once and shared by every arm, endpoint and contrast.
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    indices = generator.integers(0, N_PARENTS, size=(BOOTSTRAP_N, N_PARENTS))

    def stat(values: np.ndarray) -> dict:
        values = np.asarray(values, dtype=float)
        low, high = np.quantile(np.median(values[indices], axis=1), [0.025, 0.975])
        return {
            "estimate": float(np.median(values)),
            "ci_low": float(low),
            "ci_high": float(high),
            "n_glasses": int(values.size),
            "n_negative": int(np.sum(values < 0.0)),
            "n_below_one": int(np.sum(values < 1.0)),
        }

    ratios: dict[str, dict[str, np.ndarray]] = {}
    prices: dict[str, dict] = {}
    for arm in ARMS:
        ratios[arm] = {
            key: edited[arm][key] / reference[key] for key in ENDPOINTS
        }
        peak_ratio = ratios[arm]["peak_stress"]
        over_ratio = ratios[arm]["overshoot"]
        joint = (
            captured[arm]
            & (peak_ratio >= PEAK_THRESHOLD)
            & (over_ratio >= OVER_THRESHOLD)
        )
        wilcoxon_peak = stats.wilcoxon(
            edited[arm]["peak_stress"], reference["peak_stress"], alternative="less"
        )
        wilcoxon_over = stats.wilcoxon(
            edited[arm]["overshoot"], reference["overshoot"], alternative="less"
        )
        prices[arm] = {
            "is_blind_structural_selector": bool(arm == BLIND_ARM),
            "uses_future_information": bool(arm == "displaced"),
            "n_glasses": N_PARENTS,
            "median_peak_ratio": stat(peak_ratio),
            "median_overshoot_ratio": stat(over_ratio),
            "median_shear_modulus_ratio": stat(ratios[arm]["shear_modulus"]),
            "median_peak_difference": stat(
                edited[arm]["peak_stress"] - reference["peak_stress"]
            ),
            "median_overshoot_difference": stat(
                edited[arm]["overshoot"] - reference["overshoot"]
            ),
            "median_shear_modulus_difference": stat(
                edited[arm]["shear_modulus"] - reference["shear_modulus"]
            ),
            "peak_ratio_of_means": float(
                edited[arm]["peak_stress"].mean() / reference["peak_stress"].mean()
            ),
            "overshoot_ratio_of_means": float(
                edited[arm]["overshoot"].mean() / reference["overshoot"].mean()
            ),
            "shear_modulus_ratio_of_means": float(
                edited[arm]["shear_modulus"].mean() / reference["shear_modulus"].mean()
            ),
            "wilcoxon_peak_less": {
                "statistic": float(wilcoxon_peak.statistic),
                "p_value": float(wilcoxon_peak.pvalue),
            },
            "wilcoxon_overshoot_less": {
                "statistic": float(wilcoxon_over.statistic),
                "p_value": float(wilcoxon_over.pvalue),
            },
            "retention_counts": {
                "peak_ratio_at_or_above_0.95": int(np.sum(peak_ratio >= PEAK_THRESHOLD)),
                "overshoot_ratio_at_or_above_0.90": int(
                    np.sum(over_ratio >= OVER_THRESHOLD)
                ),
                "both_mechanics": int(
                    np.sum(
                        (peak_ratio >= PEAK_THRESHOLD) & (over_ratio >= OVER_THRESHOLD)
                    )
                ),
                "captured_at_1.5_diameters": int(np.sum(captured[arm])),
                "joint_capture_and_both_mechanics": int(np.sum(joint)),
                "n_glasses": N_PARENTS,
            },
        }

    contrasts: dict[str, dict] = {}
    for other in COMPARATORS:
        for key, label in (("peak_stress", "peak_ratio"), ("overshoot", "overshoot_ratio")):
            contrasts[f"{BLIND_ARM}_minus_{other}_{label}"] = stat(
                ratios[BLIND_ARM][key] - ratios[other][key]
            )

    order = np.argsort(ratios[BLIND_ARM]["peak_stress"], kind="stable")
    tail = [
        {
            "rank": position + 1,
            "parent_seed": int(seeds[int(row)]),
            "parent_id": str(unedited[seeds[int(row)]]["parent_id"]),
            "peak_ratio": float(ratios[BLIND_ARM]["peak_stress"][int(row)]),
        }
        for position, row in enumerate(order[:N_TAIL])
    ]
    return {"price_by_arm": prices, "contrasts": contrasts, "heaviest_peak_losses": tail}


# --------------------------------------------------------------------------- #
# banked agreement
# --------------------------------------------------------------------------- #

#: Every recomputed leaf, with the banked pointer it must equal exactly. The
#: banked artifact stores the tail per parent glass, so the tail is compared
#: against the per-parent record of the same parent.
COMPARED_POINTERS = (
    ("/price_by_arm/{arm}/median_peak_ratio/{field}", ("estimate", "ci_low", "ci_high", "n_glasses", "n_negative", "n_below_one")),
    ("/price_by_arm/{arm}/median_overshoot_ratio/{field}", ("estimate", "ci_low", "ci_high", "n_glasses", "n_negative", "n_below_one")),
    ("/price_by_arm/{arm}/median_shear_modulus_ratio/{field}", ("estimate", "ci_low", "ci_high", "n_glasses", "n_negative", "n_below_one")),
    ("/price_by_arm/{arm}/median_peak_difference/{field}", ("estimate", "ci_low", "ci_high", "n_glasses", "n_negative", "n_below_one")),
    ("/price_by_arm/{arm}/median_overshoot_difference/{field}", ("estimate", "ci_low", "ci_high", "n_glasses", "n_negative", "n_below_one")),
    ("/price_by_arm/{arm}/median_shear_modulus_difference/{field}", ("estimate", "ci_low", "ci_high", "n_glasses", "n_negative", "n_below_one")),
)
COMPARED_SCALARS = (
    "peak_ratio_of_means",
    "overshoot_ratio_of_means",
    "shear_modulus_ratio_of_means",
)
COMPARED_RETENTION = (
    "peak_ratio_at_or_above_0.95",
    "overshoot_ratio_at_or_above_0.90",
    "both_mechanics",
    "captured_at_1.5_diameters",
    "joint_capture_and_both_mechanics",
    "n_glasses",
)
COMPARED_CONTRAST_FIELDS = ("estimate", "ci_low", "ci_high", "n_glasses", "n_negative", "n_below_one")


def compare_with_banked(block: dict, banked_payload: dict) -> dict:
    """Require every recomputed leaf to equal the banked leaf exactly."""
    disagreements = []
    n_compared = 0

    def check(pointer: str, observed: object) -> None:
        nonlocal n_compared
        wanted = resolve_pointer(banked_payload, pointer)
        n_compared += 1
        if observed != wanted:
            disagreements.append(
                {"pointer": pointer, "recomputed": observed, "banked": wanted}
            )

    for arm in ARMS:
        for template, fields in COMPARED_POINTERS:
            for field in fields:
                pointer = template.format(arm=arm, field=field)
                parts = pointer.strip("/").split("/")
                check(pointer, block["price_by_arm"][arm][parts[2]][parts[3]])
        for name in COMPARED_SCALARS:
            check(f"/price_by_arm/{arm}/{name}", block["price_by_arm"][arm][name])
        for name in COMPARED_RETENTION:
            check(
                f"/price_by_arm/{arm}/retention_counts/{name}",
                block["price_by_arm"][arm]["retention_counts"][name],
            )
        for name in ("wilcoxon_peak_less", "wilcoxon_overshoot_less"):
            for field in ("statistic", "p_value"):
                check(
                    f"/price_by_arm/{arm}/{name}/{field}",
                    block["price_by_arm"][arm][name][field],
                )
    for name, summary in block["contrasts"].items():
        for field in COMPARED_CONTRAST_FIELDS:
            check(f"/blind_minus_comparator_contrasts/{name}/{field}", summary[field])
    banked_by_seed = {
        int(record["parent_seed"]): record for record in banked_payload["per_parent"]
    }
    for entry in block["heaviest_peak_losses"]:
        record = banked_by_seed[entry["parent_seed"]]
        n_compared += 1
        if entry["peak_ratio"] != record["arms"][BLIND_ARM]["peak_ratio"]:
            disagreements.append(
                {
                    "pointer": f"/per_parent/{entry['parent_seed']}/{BLIND_ARM}/peak_ratio",
                    "recomputed": entry["peak_ratio"],
                    "banked": record["arms"][BLIND_ARM]["peak_ratio"],
                }
            )
    return {
        "what": (
            "every quantity recomputed here against the banked artifact's primary "
            "block, at an absolute difference of exactly zero"
        ),
        "tolerance": 0.0,
        "n_leaves_compared": n_compared,
        "disagreements": disagreements,
        "passed": not disagreements,
    }


# --------------------------------------------------------------------------- #


def recompute(checkpoint_dir: Path, deposit_path: Path, banked_path: Path) -> dict:
    banked = json.loads(banked_path.read_text())
    unedited, digests = read_checkpoints(checkpoint_dir, banked)
    deposit = read_deposit(deposit_path)
    block = price_block(unedited, deposit)
    agreement = compare_with_banked(block, banked["payload"])
    checkpoint_gate = {
        "what": (
            "the canonical payload digest of every banked unedited checkpoint, "
            "against the digest the banked artifact records for that parent seed"
        ),
        "n_checkpoints": len(digests),
        "n_reproduced": sum(1 for entry in digests.values() if entry["reproduced"]),
        "passed": all(entry["reproduced"] for entry in digests.values()),
        "per_parent_seed": digests,
    }
    checks = {
        "checkpoint_payload_digests_reproduced": checkpoint_gate["passed"],
        "recomputation_equals_banked_primary_block": agreement["passed"],
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    result: dict[str, object] = {
        "schema_version": 1,
        "panel": "unedited_mechanics_price",
        "status": "VERIFIED" if not failed else "FAILED",
        "question": (
            "what does the blind structural selector cost in mechanics, measured "
            "against the unedited shear of its own parent glass"
        ),
        "independent_unit": "parent glass",
        "nested_rows_not_independent": True,
        "cohort": {
            "T_prep": T_PREP,
            "n_glasses": N_PARENTS,
            "seed0": SEED0,
            "parent_seed_stride": PARENT_SEED_STRIDE,
            "parent_seeds": parent_seeds(),
            "note": (
                "the 30 glasses the deposited plane_selector.parquet holds; the "
                "matched 60-glass cohort at T_prep = 0.035 is priced in the banked "
                "artifact and is re-read, not recomputed here"
            ),
        },
        "input_files": {
            "unedited_checkpoints": {
                "path": str(checkpoint_dir),
                "n_files": len(digests),
                "tree_sha256": hashlib.sha256(
                    canonical(
                        {name: entry["file_sha256"] for name, entry in sorted(digests.items())}
                    ).encode("utf-8")
                ).hexdigest(),
            },
            "deposited_edited_arms": {
                "path": str(deposit_path),
                "sha256": sha256_file(deposit_path),
                "size_bytes": deposit_path.stat().st_size,
            },
            "banked_artifact": {
                "path": str(banked_path),
                "sha256": sha256_file(banked_path),
                "payload_sha256": banked["payload_sha256"],
                "role": "the comparison target of the banked-agreement gate",
            },
        },
        "producer": {
            "path": str(Path(__file__).resolve()),
            "sha256": sha256_file(Path(__file__).resolve()),
        },
        "method": {
            "point_estimate": "median over the 30 paired per-glass values",
            "ratio_of_means": "mean(edited) / mean(unedited)",
            "joint_retention_rule": (
                "captured within 1.5 diameters and peak_ratio >= 0.95 and "
                "over_ratio >= 0.90, the deposited rule"
            ),
            "bootstrap": {
                "unit": "parent glass",
                "seed": BOOTSTRAP_SEED,
                "n_resamples": BOOTSTRAP_N,
                "shared_resample_matrix_for_all_arms_and_contrasts": True,
                "interval": "percentile 95 percent, np.quantile(samples, [0.025, 0.975])",
            },
            "definitions": {
                "peak_stress": "nanmax(sigma_xy) over the whole run",
                "overshoot": (
                    "(peak - flow) / (peak - sigma_xy[0]) with flow the mean sigma_xy "
                    "over 0.15 <= gamma <= 0.20"
                ),
                "shear_modulus": (
                    "through-origin least-squares slope of sigma_xy - sigma_xy[0] on "
                    "gamma for gamma <= 0.005"
                ),
            },
        },
        "results": block,
        "gates": {
            "checkpoint_payload_digests": checkpoint_gate,
            "banked_agreement": agreement,
        },
        "checks": checks,
        "discrepancies": failed,
    }
    result["output_sha256"] = {
        "payload_sha256": hashlib.sha256(canonical_bytes(result)).hexdigest(),
        "scope": "canonical JSON of this object with output_sha256 omitted",
    }
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoints", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--deposit", type=Path, default=DEFAULT_DEPOSIT)
    parser.add_argument("--banked", type=Path, default=DEFAULT_BANKED)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = recompute(args.checkpoints, args.deposit, args.banked)
    write_json(args.output, result)
    print(result["status"])
    return 0 if result["status"] == "VERIFIED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
