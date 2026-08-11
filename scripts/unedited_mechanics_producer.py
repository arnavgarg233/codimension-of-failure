#!/usr/bin/env python
"""Unedited mechanics baseline for the 30 plane-selector parent glasses.

WHAT IS MISSING AND WHY THIS EXISTS
-----------------------------------
``repo/data/results/plane_selector.parquet`` carries three EDITED arms per
parent glass (``high_softness_plane``, ``low_softness_plane``, ``displaced``)
with ``peak_stress``, ``overshoot`` and ``shear_modulus``, for 30 parents at
``T_prep = 0.07``, ``n = 1024``, ``seed0 = 910000``. It carries no UNEDITED
arm, so no ratio to the unedited parent can be formed from it, and the
mechanical price of the blind structural selector (the ``high_softness_plane``
arm, the device the work proposes) is therefore unreported. This script runs
the missing unedited athermal quasistatic shear for each of those 30 parents
under exactly the protocol the edited arms used, and forms the paired price.

PROTOCOL, REPRODUCED RATHER THAN REINVENTED
-------------------------------------------
Every physics call below is the frozen library call the campaign itself makes.
Nothing is reimplemented.

* Driver read: ``codimension.selectors.planesel.run_plane_selector`` defaults
  (``n = 1024``, ``T_prep = 0.07``, ``n_sweeps = 100_000``, ``seed0 = 910_000``,
  ``gamma_max = 0.20``, ``dgamma = 1e-4``, ``ftol = 1e-10``,
  ``flow_window = (0.15, 0.20)``, ``n_score_sites = 256``, ``n_tiles = 36``,
  ``halfwidth = 1.5``, ``n_offsets = 32``, ``dose = 0.70``, ``r_pert = 2.5``,
  ``stepper = "fire"``), confirmed against the ``plane_selector.parquet``
  key-value metadata (``seed0 = 910000``, ``n_parents = 30``, ``T_prep = 0.07``,
  ``dose = 0.7``, ``halfwidth = 1.5``, ``n_offsets = 32``, ``ref_gamma = 0.15``,
  ``gamma_max = 0.2``) and against the per-row columns.
* Preparation: ``run_plane_selector`` sets
  ``n_sweeps_equil = n_sweeps`` and ``n_sweeps_prod = max(n_sweeps // 5, 200)``,
  so 100_000 and 20_000 sweeps, and the parent seed of glass ``i`` is
  ``seed0 + 1013 * i``. The call is
  ``codimension.engine.prepare.prepare_parent``.
* Unedited shear: ``codimension.perturb.controllability._reference_worker``
  shears the prepared parent with
  ``codimension.perturb.placement._shear_and_phenotype(pos, diam, L,
  gamma_max=..., dgamma=..., ftol=..., flow_window=..., stepper=...)`` and then
  discards the mechanics. This script makes the identical call and keeps them.
* Definitions, from ``_shear_and_phenotype`` and
  ``codimension.instruments.phenotype.failure_observables``:
  ``peak_stress = nanmax(sigma_xy)``;
  ``shear_modulus = codimension.engine.shear.shear_modulus(gamma, sigma_xy)``,
  the through-origin least-squares slope over ``gamma <= 0.005``;
  ``overshoot = (peak - flow) / (peak - sigma_xy[0])`` with ``flow`` the mean
  ``sigma_xy`` over ``0.15 <= gamma <= 0.20``.

VALIDATION GATE
---------------
Two independent checks, both required before any price is reported.

1. Reference-column identity. ``_reference_worker`` writes seven quantities of
   the unedited run into every deposited row: ``gamma_c``,
   ``band_normal_ref_x/y``, ``band_period_ref``, ``band_offset_ref``,
   ``band_snr_ref``, ``gamma_field``, plus ``u_inherent_before``,
   ``pressure_before``, ``drift_z`` and ``L`` from the preparation. The
   recomputed unedited run must reproduce all of them for all 30 parents.
2. Edited-arm regeneration. For the validation glasses this script calls
   ``run_plane_selector`` itself, one glass at a time at
   ``seed0 = parent_seed`` (the sharding identity the scale-up driver uses),
   and the regenerated ``peak_stress``, ``overshoot`` and ``shear_modulus`` of
   all three deposited arms must reproduce the deposited values.

3. Estimator reproduction. The published Fig. 4(c) oracle price is recomputed
   here from the oracle lane's raw per-glass checkpoints with this script's own
   estimator, and must reproduce the published medians, both intervals, both
   ratios of means and the joint retention count exactly.
4. Matched-cohort reference identity. Ten quantities of the unedited run are
   recorded by both the oracle lane and the scale-up table, and must agree
   before the two are joined.

Gates 1 and 2 split their quantities into two classes and test them
differently. Discrete selections (a strain step index, a stripe family, a band
normal, a band period, an edit centre) must be BITWISE identical. Continuous
quantities (stress, energy, pressure, modulus, overshoot, a least-squares
phase) are held to a relative tolerance of 1e-8, because the deposit was
produced on 2026-07-28 by a different numba and numpy build, the kernels are
compiled with fastmath, and the shear is 2000 sequential FIRE minimizations
converged only to ``ftol = 1e-10``: two builds of this protocol cannot agree
better than about 1e-10 relative however correct both are. Both the achieved
absolute and the achieved relative maxima are recorded, so the reader sees the
agreement and not only the verdict.

If any gate fails the artifact is written with ``status = "FAILED"`` and the
prices are still recorded, but flagged as not comparable.

WHAT THE ARTIFACT CONTAINS
--------------------------
Primary: the price of every arm on the 30 glasses of
``plane_selector.parquet`` at ``T_prep = 0.07``, against the unedited shears
this script runs.

Secondary, and simulated by nobody: the price of every arm, including the
oracle, on the exact 60 glasses at ``T_prep = 0.035`` that the published
Fig. 4(c) reports. The oracle lane checkpointed its own unedited reference for
those 60 parents and ``depth_t0035.parquet`` carries the three edited
plane-selector arms of the same 60 parent seeds under the same preparation and
shear, so that price is a join, not a campaign. It is the comparison a referee
actually asks for, because it puts the blind selector and the oracle on the
same parents with the same denominator.

ESTIMATOR CONVENTIONS, TAKEN FROM THE PROJECT
---------------------------------------------
From the Stage-0 ceiling rebuild that produced the published Fig. 4(c)
mechanics (``rebuild_consolidation.py``, ``interval`` and ``stat``):
percentile bootstrap resampling the parent glass with replacement,
``np.random.default_rng(20260731)``, ``integers(0, n, size=(100000, n))``,
interval ``np.quantile(samples, [0.025, 0.975])``. One index matrix is drawn
and shared across arms and endpoints, so every contrast uses the same glass
sets, which is the convention the supplement already states. Ratios of means
are ``mean(edited) / mean(unedited)``, as in Fig. 4(c). The joint retention
rule is the deposited one: captured and ``peak_ratio >= 0.95`` and
``over_ratio >= 0.90``.

Subcommands
-----------
``run``       shear the 30 unedited baselines and the validation glasses,
              checkpointing one deterministic JSON per glass
``analyse``   read the checkpoints, run both validation gates, form the prices,
              write the deterministic artifact

Determinism
-----------
The artifact carries no wall-clock time and no platform string. Two runs of
``analyse`` over the same checkpoints are byte identical. Wall clock, worker
count and platform go to a separate unhashed ``run_meta.json``. Per-glass
checkpoints are likewise wall-clock free, with timings in ``*.timing.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import pathlib
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

# One numerical core per worker process. Set before numpy is imported.
for _thread_variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_thread_variable, "1")

HERE = pathlib.Path(__file__).resolve().parent

# The frozen library is imported, never copied. SRC_DIR is a verified copy of
# repo/src, used only so that numba's on-disk cache cannot write inside the
# published git repository; --src points it anywhere.
DEFAULT_SRC = pathlib.Path("/tmp/d11/src")

DEPOSIT = pathlib.Path(
    "/Users/arnavgarg/A071_PRL/repo/data/results/plane_selector.parquet"
)
REPO_SRC = pathlib.Path("/Users/arnavgarg/A071_PRL/repo/src")

# The already-published oracle-arm mechanical price, for comparison only. A
# DIFFERENT cohort: 60 glasses at T_prep = 0.035, seeds 2400000 + 1013 i. Read,
# not recomputed.
PUBLISHED_ORACLE = pathlib.Path(
    "/Users/arnavgarg/A071_RESULTS/canonical_20260801/lanes/"
    "20260804T135513Z_a071-stage0-freeze/artifacts/stage0/consolidation/ceiling/"
    "result.json"
)

# --------------------------------------------------------------------------- #
# Secondary, matched-cohort block. No simulation.
#
# The oracle lane that produced the published Fig. 4(c) price checkpointed BOTH
# the oracle arm and its own UNEDITED reference shear, for the 60 glasses at
# T_prep = 0.035, seed0 = 2400000. The scale-up table depth_t0035.parquet holds
# the three EDITED plane-selector arms of the SAME 60 seeds under the same
# preparation (n_sweeps 400_000 / 80_000) and the same shear (gamma_max 0.20,
# dgamma 1e-4, ref_gamma 0.15). Joining the two therefore prices the blind
# selector on exactly the cohort Fig. 4(c) reports, paired glass by glass, with
# no new shear. The identity of the two lanes' unedited reference is not
# assumed: it is checked column by column below.
# --------------------------------------------------------------------------- #
ORACLE_LANE = pathlib.Path(
    "/Users/arnavgarg/A071_RESULTS/canonical_20260801/lanes/"
    "20260802T0305_deep-oracle-saturates-the-selector-and-identifies-the-edit-as"
    "-the-contro/artifacts/ceiling"
)
ORACLE_CHECKPOINTS = ORACLE_LANE / "checkpoints"
ORACLE_MECHANICS_ROWS = ORACLE_LANE / "oracle_mechanics_rows.parquet"
DEPTH_T0035 = pathlib.Path(
    "/Users/arnavgarg/A071_PRL/repo/data/results/plane_selection_scaleup/"
    "depth_t0035.parquet"
)
MATCHED_N_GLASSES = 60
MATCHED_SEED0 = 2_400_000
MATCHED_T_PREP = 0.035
# The ten quantities of the unedited run that both lanes record.
SHARED_REFERENCE_COLUMNS = (
    ("u_inherent_before", "u_inherent_before"),
    ("pressure_before", "pressure_before"),
    ("drift_z", "drift_z"),
    ("gamma_at_max_drop", "gamma_c"),
    ("band_offset_ref", "band_offset_ref"),
    ("band_snr_ref", "band_snr_ref"),
    ("band_period_ref", "band_period_ref"),
    ("band_normal_ref_x", "band_normal_ref_x"),
    ("band_normal_ref_y", "band_normal_ref_y"),
    ("gamma_field", "gamma_field"),
)


# --------------------------------------------------------------------------- #
# Frozen campaign protocol. Every value is read from the sources named in the
# module docstring; none is a new choice.
# --------------------------------------------------------------------------- #
N = 1024
T_PREP = 0.07
SEED0 = 910_000
PARENT_SEED_STRIDE = 1013
N_PARENTS = 30
N_SWEEPS = 100_000
N_SWEEPS_EQUIL = N_SWEEPS
N_SWEEPS_PROD = max(N_SWEEPS // 5, 200)
GAMMA_MAX = 0.20
DGAMMA = 1e-4
FTOL = 1e-10
FLOW_WINDOW = (0.15, 0.20)
REF_GAMMA = FLOW_WINDOW[0]
STEPPER = "fire"
N_TILES = 36
N_SCORE_SITES = 256
HALFWIDTH = 1.5
N_OFFSETS = 32
DOSE = 0.70
R_PERT = 2.5
GAMMA_FIT_MAX = 0.005

ARMS = ("high_softness_plane", "low_softness_plane", "displaced")
BLIND_ARM = "high_softness_plane"

# Estimator conventions, from rebuild_consolidation.py.
BOOTSTRAP_SEED = 20_260_731
BOOTSTRAP_N = 100_000
CONFIDENCE_LEVEL = 0.95
PEAK_THRESHOLD = 0.95
OVER_THRESHOLD = 0.90

# --------------------------------------------------------------------------- #
# What "reproduces the deposited value" has to mean, stated before any number
# is looked at.
#
# Two classes of quantity, and they get different tests because they are
# different kinds of thing.
#
# DISCRETE. A strain step index, a stripe family, a band normal, a band period,
# a grid offset, an edit centre. These are selections and exact arithmetic on
# integers or on L; a build difference cannot move them by a little. They are
# required to be BITWISE identical, and a single mismatch means the protocol was
# not recovered.
#
# CONTINUOUS. Stress, energy, pressure, modulus, overshoot, a least-squares
# phase. The deposit was produced on 2026-07-28 by a different numba and numpy
# build. The engine kernels are compiled with fastmath, so a different build may
# associate the same floating-point sum differently, and the shear is 2000
# sequential FIRE minimizations each converged only to ``ftol = 1e-10`` on the
# maximum force. The stress is the pair sum conjugate to that residual, so two
# builds of THIS protocol cannot agree better than about 1e-10 relative no
# matter how correct both are. The test is therefore a RELATIVE tolerance of
# 1e-8: two decades of headroom over that floor, and still six decades tighter
# than the smallest price this artifact reports. The achieved maxima are
# recorded, so a reader sees the agreement and not only the verdict.
# --------------------------------------------------------------------------- #
REFERENCE_COLUMNS_DISCRETE = (
    "L",
    "gamma_c",
    "band_normal_ref_x",
    "band_normal_ref_y",
    "band_period_ref",
    "gamma_field",
)
REFERENCE_COLUMNS_CONTINUOUS = (
    "u_inherent_before",
    "pressure_before",
    "drift_z",
    "band_offset_ref",
    "band_snr_ref",
)
DISCRETE_TOL = 0.0
RELATIVE_TOL = 1e-8
TOLERANCE_RATIONALE = (
    "discrete selections must be bitwise identical; continuous quantities are "
    "held to a relative tolerance of 1e-8, which is two decades above the 1e-10 "
    "floor that the protocol's own force tolerance and 2000 sequential FIRE "
    "minimizations impose on any two builds, and six decades below the smallest "
    "price reported here"
)
# Edited-arm regeneration gate.
ARM_CONTINUOUS = ("peak_stress", "overshoot", "shear_modulus")
ARM_DISCRETE = ("edit_center_x", "edit_center_y")

ARTIFACT_NAME = "unedited_mechanics_baseline.json"
RUN_META_NAME = "run_meta.json"


class Failure(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# hashing helpers
# --------------------------------------------------------------------------- #


def sha256_path(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical(payload) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def source_tree_sha256(src: pathlib.Path) -> dict:
    files = sorted(p for p in src.rglob("*.py"))
    per_file = {
        str(p.relative_to(src)): sha256_path(p) for p in files
    }
    return {
        "n_files": len(files),
        "tree_sha256": sha256_text(canonical(per_file)),
        "files": per_file,
    }


def parent_seeds() -> list[int]:
    return [SEED0 + PARENT_SEED_STRIDE * i for i in range(N_PARENTS)]


def matched_cohort_block(np, pd, published_oracle: dict) -> dict:
    """Price every arm on the exact 60 glasses of the published Fig. 4(c).

    No shear is run. The oracle lane's per-glass checkpoints carry both the
    oracle arm and its own UNEDITED reference; ``depth_t0035.parquet`` carries
    the three edited plane-selector arms of the same 60 parent seeds. The two
    lanes' unedited references are checked against each other column by column
    before anything is divided, and the oracle price recomputed here must
    reproduce the published one bit for bit, which is what makes this block a
    check on the estimator implementation as well as a matched-cohort price.
    """
    from scipy import stats

    paths = sorted(ORACLE_CHECKPOINTS.glob("glass_*.json"))
    if [p.name for p in paths] != [
        f"glass_{i:03d}.json" for i in range(MATCHED_N_GLASSES)
    ]:
        raise Failure("oracle lane checkpoints are not glass_000..glass_059")
    records = []
    for path in paths:
        body = json.loads(path.read_text())
        reference, oracle_arm = body["reference"], body["oracle"]
        if bool(reference["is_oracle"]) or not bool(oracle_arm["is_oracle"]):
            raise Failure(f"{path.name} arms are mislabelled")
        if float(reference["edit_amplitude"]) != 0.0:
            raise Failure(f"{path.name} reference arm is not unedited")
        record = {
            "parent_seed": int(reference["parent_seed"]),
            "parent_id": str(reference["parent_id"]),
            "ref_peak": float(reference["peak_stress"]),
            "ref_over": float(reference["overshoot"]),
            "ref_modulus": float(reference["shear_modulus"]),
            "oracle_peak": float(oracle_arm["peak_stress"]),
            "oracle_over": float(oracle_arm["overshoot"]),
            "oracle_modulus": float(oracle_arm["shear_modulus"]),
            "oracle_error": float(oracle_arm["abs_placement_error"]),
        }
        for column, _ in SHARED_REFERENCE_COLUMNS:
            record["ref__" + column] = float(reference[column])
        records.append(record)
    reference_frame = pd.DataFrame(records).sort_values("parent_seed").reset_index(
        drop=True
    )
    want = [MATCHED_SEED0 + PARENT_SEED_STRIDE * i for i in range(MATCHED_N_GLASSES)]
    if reference_frame["parent_seed"].tolist() != want:
        raise Failure("oracle lane parent seeds are not seed0 + 1013 i at 2400000")

    depth = pd.read_parquet(DEPTH_T0035)
    depth["parent_seed"] = depth["parent_seed"].astype(int)
    if int(depth["parent_seed"].nunique()) != MATCHED_N_GLASSES:
        raise Failure("depth_t0035 does not hold 60 parents")
    if sorted(depth["arm"].astype(str).unique()) != sorted(ARMS):
        raise Failure("depth_t0035 arms are not the three plane-selector arms")
    if not np.allclose(
        depth["T_prep"].to_numpy(float), MATCHED_T_PREP, rtol=0.0, atol=0.0
    ):
        raise Failure("depth_t0035 is not the T_prep = 0.035 condition")
    for column, value in (
        ("gamma_max", GAMMA_MAX),
        ("dgamma", DGAMMA),
        ("ref_gamma", REF_GAMMA),
    ):
        if not np.allclose(depth[column].to_numpy(float), value, rtol=0.0, atol=0.0):
            raise Failure(f"depth_t0035 {column} is not {value}")

    # ---- the identity check: same unedited run behind both lanes -----------
    anchor = (
        depth[depth["arm"].astype(str) == BLIND_ARM]
        .sort_values("parent_seed")
        .reset_index(drop=True)
    )
    if anchor["parent_seed"].tolist() != want:
        raise Failure("depth_t0035 parent seeds do not match the oracle lane")
    identity = {
        "what": (
            "the ten quantities of the unedited run that the oracle lane and the "
            "scale-up table both record; they must agree before the two are joined"
        ),
        "tolerance_rationale": TOLERANCE_RATIONALE,
        "discrete_columns": list(REFERENCE_COLUMNS_DISCRETE),
        "relative_tolerance": RELATIVE_TOL,
        "per_column_max_abs_diff": {},
        "per_column_max_rel_diff": {},
        "n_discrete_mismatches": 0,
    }
    identity_passed = True
    for lane_column, deposit_column in SHARED_REFERENCE_COLUMNS:
        left = reference_frame["ref__" + lane_column].to_numpy(float)
        right = anchor[deposit_column].to_numpy(float)
        scale = np.maximum(np.abs(left), np.abs(right))
        rel = np.where(scale == 0.0, 0.0, np.abs(left - right) / np.where(scale == 0.0, 1.0, scale))
        identity["per_column_max_abs_diff"][deposit_column] = float(
            np.abs(left - right).max()
        )
        identity["per_column_max_rel_diff"][deposit_column] = float(rel.max())
        if deposit_column in REFERENCE_COLUMNS_DISCRETE:
            n_bad = int(np.sum(left != right))
            identity["n_discrete_mismatches"] += n_bad
            if n_bad:
                identity_passed = False
        elif float(rel.max()) > RELATIVE_TOL:
            identity_passed = False
    identity["worst_rel_diff"] = float(
        max(identity["per_column_max_rel_diff"].values())
    )
    identity["passed"] = identity_passed

    # ---- the oracle price, recomputed here from the raw checkpoints --------
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(
        0, MATCHED_N_GLASSES, size=(BOOTSTRAP_N, MATCHED_N_GLASSES)
    )

    def stat(values):
        values = np.asarray(values, dtype=float)
        boot = np.median(values[indices], axis=1)
        low, high = np.quantile(boot, [0.025, 0.975])
        return {
            "estimate": float(np.median(values)),
            "ci_low": float(low),
            "ci_high": float(high),
            "n_glasses": int(values.size),
            "n_below_one": int(np.sum(values < 1.0)),
        }

    ref_peak = reference_frame["ref_peak"].to_numpy(float)
    ref_over = reference_frame["ref_over"].to_numpy(float)
    ref_modulus = reference_frame["ref_modulus"].to_numpy(float)

    arms_block = {}
    ratios = {}
    for arm, peak, over, modulus, error, captured in [
        (
            "oracle",
            reference_frame["oracle_peak"].to_numpy(float),
            reference_frame["oracle_over"].to_numpy(float),
            reference_frame["oracle_modulus"].to_numpy(float),
            reference_frame["oracle_error"].to_numpy(float),
            reference_frame["oracle_error"].to_numpy(float) <= HALFWIDTH,
        )
    ] + [
        (
            arm,
            depth[depth["arm"].astype(str) == arm]
            .sort_values("parent_seed")["peak_stress"]
            .to_numpy(float),
            depth[depth["arm"].astype(str) == arm]
            .sort_values("parent_seed")["overshoot"]
            .to_numpy(float),
            depth[depth["arm"].astype(str) == arm]
            .sort_values("parent_seed")["shear_modulus"]
            .to_numpy(float),
            depth[depth["arm"].astype(str) == arm]
            .sort_values("parent_seed")["abs_placement_error"]
            .to_numpy(float),
            depth[depth["arm"].astype(str) == arm]
            .sort_values("parent_seed")["captured"]
            .to_numpy(bool),
        )
        for arm in ARMS
    ]:
        peak_ratio = peak / ref_peak
        over_ratio = over / ref_over
        modulus_ratio = modulus / ref_modulus
        ratios[arm] = (peak_ratio, over_ratio)
        wilcoxon_peak = stats.wilcoxon(peak, ref_peak, alternative="less")
        arms_block[arm] = {
            "is_blind_structural_selector": bool(arm == BLIND_ARM),
            "uses_future_information": bool(arm in ("oracle", "displaced")),
            "n_glasses": MATCHED_N_GLASSES,
            "median_peak_ratio": stat(peak_ratio),
            "median_overshoot_ratio": stat(over_ratio),
            "median_shear_modulus_ratio": stat(modulus_ratio),
            "median_peak_difference": stat(peak - ref_peak),
            "median_overshoot_difference": stat(over - ref_over),
            "peak_ratio_of_means": float(peak.mean() / ref_peak.mean()),
            "overshoot_ratio_of_means": float(over.mean() / ref_over.mean()),
            "peak_loss_pct_of_means": float(
                (1.0 - peak.mean() / ref_peak.mean()) * 100.0
            ),
            "overshoot_loss_pct_of_means": float(
                (1.0 - over.mean() / ref_over.mean()) * 100.0
            ),
            "wilcoxon_peak_less": {
                "statistic": float(wilcoxon_peak.statistic),
                "p_value": float(wilcoxon_peak.pvalue),
            },
            "retention_counts": {
                "captured_at_1.5_diameters": int(np.sum(captured)),
                "peak_ratio_at_or_above_0.95": int(np.sum(peak_ratio >= PEAK_THRESHOLD)),
                "overshoot_ratio_at_or_above_0.90": int(
                    np.sum(over_ratio >= OVER_THRESHOLD)
                ),
                "both_mechanics": int(
                    np.sum(
                        (peak_ratio >= PEAK_THRESHOLD) & (over_ratio >= OVER_THRESHOLD)
                    )
                ),
                "joint_capture_and_both_mechanics": int(
                    np.sum(
                        captured
                        & (peak_ratio >= PEAK_THRESHOLD)
                        & (over_ratio >= OVER_THRESHOLD)
                    )
                ),
                "n_glasses": MATCHED_N_GLASSES,
            },
        }

    contrasts = {}
    for other in ("oracle", "low_softness_plane", "displaced"):
        contrasts[f"{BLIND_ARM}_minus_{other}_peak_ratio"] = stat(
            ratios[BLIND_ARM][0] - ratios[other][0]
        )
        contrasts[f"{BLIND_ARM}_minus_{other}_overshoot_ratio"] = stat(
            ratios[BLIND_ARM][1] - ratios[other][1]
        )

    # ---- does the recomputed oracle price reproduce the published one? -----
    published = published_oracle["mechanics"]
    recomputed = arms_block["oracle"]
    reproduction = {
        "what": (
            "the published Fig. 4(c) oracle price, recomputed here from the raw "
            "per-glass checkpoints with this script's own estimator; agreement "
            "validates the estimator implementation, not the physics"
        ),
        "median_peak_ratio": {
            "recomputed": recomputed["median_peak_ratio"]["estimate"],
            "published": float(published["median_peak_ratio"]["estimate"]),
            "abs_diff": abs(
                recomputed["median_peak_ratio"]["estimate"]
                - float(published["median_peak_ratio"]["estimate"])
            ),
            "recomputed_ci": [
                recomputed["median_peak_ratio"]["ci_low"],
                recomputed["median_peak_ratio"]["ci_high"],
            ],
            "published_ci": [
                float(published["median_peak_ratio"]["ci_low"]),
                float(published["median_peak_ratio"]["ci_high"]),
            ],
        },
        "median_overshoot_ratio": {
            "recomputed": recomputed["median_overshoot_ratio"]["estimate"],
            "published": float(published["median_overshoot_ratio"]["estimate"]),
            "abs_diff": abs(
                recomputed["median_overshoot_ratio"]["estimate"]
                - float(published["median_overshoot_ratio"]["estimate"])
            ),
            "recomputed_ci": [
                recomputed["median_overshoot_ratio"]["ci_low"],
                recomputed["median_overshoot_ratio"]["ci_high"],
            ],
            "published_ci": [
                float(published["median_overshoot_ratio"]["ci_low"]),
                float(published["median_overshoot_ratio"]["ci_high"]),
            ],
        },
        "peak_ratio_of_means": {
            "recomputed": recomputed["peak_ratio_of_means"],
            "published": float(published["peak_ratio_of_means"]),
            "abs_diff": abs(
                recomputed["peak_ratio_of_means"]
                - float(published["peak_ratio_of_means"])
            ),
        },
        "overshoot_ratio_of_means": {
            "recomputed": recomputed["overshoot_ratio_of_means"],
            "published": float(published["overshoot_ratio_of_means"]),
            "abs_diff": abs(
                recomputed["overshoot_ratio_of_means"]
                - float(published["overshoot_ratio_of_means"])
            ),
        },
        "joint_retention_hits": {
            "recomputed": recomputed["retention_counts"][
                "joint_capture_and_both_mechanics"
            ],
            "published": int(published["joint_retention_hits"]),
        },
        "tolerance": 0.0,
    }
    reproduction["passed"] = bool(
        reproduction["median_peak_ratio"]["abs_diff"] == 0.0
        and reproduction["median_overshoot_ratio"]["abs_diff"] == 0.0
        and reproduction["peak_ratio_of_means"]["abs_diff"] == 0.0
        and reproduction["overshoot_ratio_of_means"]["abs_diff"] == 0.0
        and reproduction["joint_retention_hits"]["recomputed"]
        == reproduction["joint_retention_hits"]["published"]
        and reproduction["median_peak_ratio"]["recomputed_ci"]
        == reproduction["median_peak_ratio"]["published_ci"]
        and reproduction["median_overshoot_ratio"]["recomputed_ci"]
        == reproduction["median_overshoot_ratio"]["published_ci"]
    )

    per_parent = []
    depth_by_arm = {
        arm: depth[depth["arm"].astype(str) == arm]
        .sort_values("parent_seed")
        .reset_index(drop=True)
        for arm in ARMS
    }
    for i in range(MATCHED_N_GLASSES):
        entry = {
            "parent_index": i,
            "parent_id": str(reference_frame["parent_id"].iloc[i]),
            "parent_seed": int(reference_frame["parent_seed"].iloc[i]),
            "unedited": {
                "peak_stress": float(ref_peak[i]),
                "overshoot": float(ref_over[i]),
                "shear_modulus": float(ref_modulus[i]),
            },
            "arms": {
                "oracle": {
                    "peak_ratio": float(
                        reference_frame["oracle_peak"].iloc[i] / ref_peak[i]
                    ),
                    "overshoot_ratio": float(
                        reference_frame["oracle_over"].iloc[i] / ref_over[i]
                    ),
                }
            },
        }
        for arm in ARMS:
            row = depth_by_arm[arm].iloc[i]
            entry["arms"][arm] = {
                "peak_ratio": float(row["peak_stress"] / ref_peak[i]),
                "overshoot_ratio": float(row["overshoot"] / ref_over[i]),
                "shear_modulus_ratio": float(row["shear_modulus"] / ref_modulus[i]),
                "captured_at_1.5_diameters": bool(row["captured"]),
            }
        per_parent.append(entry)

    return {
        "label": "SECONDARY, matched to the published Fig. 4(c) cohort, no new shear",
        "why_this_exists": (
            "the primary block prices the blind selector on its own 30 glasses at "
            "T_prep = 0.07, which is not the cohort Fig. 4(c) reports. This block "
            "prices every arm on exactly those 60 glasses at T_prep = 0.035, so "
            "the blind selector and the oracle are compared on the same parents "
            "with the same unedited denominator"
        ),
        "cohort": {
            "n_glasses": MATCHED_N_GLASSES,
            "n": N,
            "T_prep": MATCHED_T_PREP,
            "seed0": MATCHED_SEED0,
            "parent_seed_stride": PARENT_SEED_STRIDE,
            "n_sweeps_equil": 400_000,
            "n_sweeps_prod": 80_000,
        },
        "inputs": {
            "unedited_and_oracle_checkpoints": {
                "path": str(ORACLE_CHECKPOINTS),
                "n_files": len(paths),
                "per_file_sha256": {p.name: sha256_path(p) for p in paths},
            },
            "published_oracle_mechanics_rows": {
                "path": str(ORACLE_MECHANICS_ROWS),
                "sha256": sha256_path(ORACLE_MECHANICS_ROWS),
                "role": "not consumed; recorded because the published price cites it",
            },
            "edited_plane_selector_arms": {
                "path": str(DEPTH_T0035),
                "sha256": sha256_path(DEPTH_T0035),
                "n_rows": int(len(depth)),
            },
        },
        "unedited_reference_identity_check": identity,
        "estimator_reproduction_of_the_published_oracle_price": reproduction,
        "price_by_arm": arms_block,
        "blind_minus_comparator_contrasts": contrasts,
        "per_parent": per_parent,
        "limits": [
            "Nothing here is simulated. The blind and low-softness arms come from "
            "the deposited scale-up table and the unedited denominator comes from "
            "the oracle lane's own reference shear of the same 60 parents.",
            "The identity of the two lanes' unedited reference is established by "
            "the ten shared columns above, not assumed.",
        ],
    }


# --------------------------------------------------------------------------- #
# workers. Module level and picklable, spawn safe.
# --------------------------------------------------------------------------- #


def _unedited_worker(job) -> dict:
    """One prepared parent, one unedited AQS shear, exactly as stage 1 does."""
    import numpy as np

    from codimension.engine.prepare import prepare_parent
    from codimension.perturb.placement import _shear_and_phenotype

    parent_index, seed = job
    started = time.perf_counter()
    rec = prepare_parent(
        n=N,
        T_prep=T_PREP,
        seed=int(seed),
        n_sweeps_equil=N_SWEEPS_EQUIL,
        n_sweeps_prod=N_SWEEPS_PROD,
    )
    t_prepare = time.perf_counter() - started
    pos = np.ascontiguousarray(rec["pos"], dtype=np.float64)
    diam = np.ascontiguousarray(rec["diam"], dtype=np.float64)
    L = float(rec["L"])

    t0 = time.perf_counter()
    run = _shear_and_phenotype(
        pos,
        diam,
        L,
        gamma_max=GAMMA_MAX,
        dgamma=DGAMMA,
        ftol=FTOL,
        flow_window=FLOW_WINDOW,
        stepper=STEPPER,
    )
    t_shear = time.perf_counter() - t0
    obs = dict(run["observables"])

    payload = {
        "kind": "unedited_reference_shear",
        "arm": "unedited",
        "parent_index": int(parent_index),
        "parent_id": str(rec["parent_id"]),
        "parent_seed": int(seed),
        "n": int(N),
        "T_prep": float(T_PREP),
        "L": L,
        "n_sweeps_equil": int(N_SWEEPS_EQUIL),
        "n_sweeps_prod": int(N_SWEEPS_PROD),
        "gamma_max": float(GAMMA_MAX),
        "dgamma": float(DGAMMA),
        "ftol": float(FTOL),
        "ref_gamma": float(REF_GAMMA),
        "flow_window_lo": float(FLOW_WINDOW[0]),
        "flow_window_hi": float(FLOW_WINDOW[1]),
        "stepper": str(STEPPER),
        # the three requested mechanics
        "peak_stress": float(run["peak_stress"]),
        "overshoot": float(obs["overshoot"]),
        "shear_modulus": float(run["shear_modulus"]),
        # shear diagnostics
        "drop_max": float(obs["drop_max"]),
        "flow_inhomog": float(obs["flow_inhomog"]),
        "gamma_at_max_drop": float(run["gamma_at_max_drop"]),
        "n_unconverged": int(run["n_unconverged"]),
        "worst_fmax": float(run["worst_fmax"]),
        "minimize_fmax": float(run["minimize_fmax"]),
        "u_inherent_after": float(run["u_inherent_after"]),
        "pressure_after": float(run["pressure_after"]),
        "ppr": float(obs["ppr"]),
        "band_width": float(obs["band_width"]),
        "loc_frac": float(obs["loc_frac"]),
        "loc_index": float(obs["loc_index"]),
        # the columns the deposit already carries for this same unedited run
        "u_inherent_before": float(rec["u_inherent"]),
        "pressure_before": float(rec["pressure"]),
        "drift_z": float(rec["drift_z"]),
        "equilibrated": bool(rec["equilibrated"]),
        "gamma_c": float(run["gamma_at_max_drop"]),
        "band_normal_ref_x": float(run["band_normal_own_x"]),
        "band_normal_ref_y": float(run["band_normal_own_y"]),
        "band_period_ref": float(run["band_period_own"]),
        "band_offset_ref": float(run["band_offset_own"]),
        "band_snr_ref": float(run["band_snr_own"]),
        "gamma_field": float(run["gamma_field"]),
        "band_field_source_ref": str(run["band_field_source"]),
        "seed_rule": (
            "parent_seed = 910000 + 1013 * parent_index; the only randomness in "
            "an unedited run is prepare_parent(seed=parent_seed), which seeds "
            "the initial configuration, the diameter sample and both swap-MC "
            "stages; AQS is deterministic"
        ),
    }
    timing = {
        "parent_seed": int(seed),
        "prepare_seconds": float(t_prepare),
        "shear_seconds": float(t_shear),
        "total_seconds": float(time.perf_counter() - started),
    }
    return {"payload": payload, "timing": timing}


def _validation_worker(job) -> dict:
    """Regenerate all three EDITED arms of one deposited glass, end to end.

    ``run_plane_selector`` derives the parent seed as ``seed0 + 1013 * i`` and
    the edit seed as ``seed0 + 1013 * i + 500_000``, so asking for one glass at
    ``seed0 = parent_seed`` reproduces exactly the glass that parent owns in the
    30-glass campaign. This is the same sharding identity
    ``scripts/scaleup_campaign.run_unit`` relies on.
    """
    import pandas as pd

    from codimension.selectors.planesel import run_plane_selector

    parent_index, seed, root = job
    started = time.perf_counter()
    frame = run_plane_selector(
        pathlib.Path(root),
        n=N,
        n_parents=1,
        T_prep=T_PREP,
        n_sweeps=N_SWEEPS,
        n_tiles=N_TILES,
        dose=DOSE,
        halfwidth=HALFWIDTH,
        n_offsets=N_OFFSETS,
        workers=1,
        seed0=int(seed),
        gamma_max=GAMMA_MAX,
        dgamma=DGAMMA,
        ftol=FTOL,
        flow_window=FLOW_WINDOW,
        r_pert=R_PERT,
        n_score_sites=N_SCORE_SITES,
        stepper=STEPPER,
        write=False,
    )
    keep = [
        "arm",
        "parent_id",
        "parent_seed",
        "edit_seed",
        "peak_stress",
        "overshoot",
        "shear_modulus",
        "gamma_at_max_drop_edited",
        "abs_placement_error",
        "captured",
        "plane_score",
        "plane_rank",
        "target_offset_selected",
        "target_family",
        "edit_center_x",
        "edit_center_y",
        "total_disp_norm",
        "n_unconverged",
        "worst_fmax",
        "u_inherent_before",
        "pressure_before",
        "gamma_c",
        "band_offset_ref",
        "band_snr_ref",
        "band_period_ref",
    ]
    arms = {}
    for _, row in frame.iterrows():
        entry = {}
        for column in keep:
            if column == "arm":
                continue
            value = row[column]
            if isinstance(value, (bool,)):
                entry[column] = bool(value)
            elif pd.isna(value):
                entry[column] = None
            elif isinstance(value, str):
                entry[column] = str(value)
            elif float(value).is_integer() and column in (
                "parent_seed",
                "edit_seed",
                "n_unconverged",
            ):
                entry[column] = int(value)
            else:
                entry[column] = float(value)
        arms[str(row["arm"])] = entry

    payload = {
        "kind": "edited_arm_regeneration",
        "parent_index": int(parent_index),
        "parent_seed": int(seed),
        "entry_point": "codimension.selectors.planesel.run_plane_selector",
        "entry_point_arguments": {
            "n": N,
            "n_parents": 1,
            "T_prep": T_PREP,
            "n_sweeps": N_SWEEPS,
            "n_tiles": N_TILES,
            "dose": DOSE,
            "halfwidth": HALFWIDTH,
            "n_offsets": N_OFFSETS,
            "workers": 1,
            "seed0": int(seed),
            "gamma_max": GAMMA_MAX,
            "dgamma": DGAMMA,
            "ftol": FTOL,
            "flow_window": list(FLOW_WINDOW),
            "r_pert": R_PERT,
            "n_score_sites": N_SCORE_SITES,
            "stepper": STEPPER,
            "write": False,
        },
        "arms": arms,
    }
    timing = {
        "parent_seed": int(seed),
        "total_seconds": float(time.perf_counter() - started),
    }
    return {"payload": payload, "timing": timing}


# --------------------------------------------------------------------------- #
# checkpoint io
# --------------------------------------------------------------------------- #


def write_checkpoint(directory: pathlib.Path, name: str, result: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    payload = result["payload"]
    text = canonical(payload)
    body = {"payload": payload, "payload_sha256": sha256_text(text)}
    tmp = directory / (name + ".json.tmp")
    tmp.write_text(
        json.dumps(body, sort_keys=True, separators=(",", ":"), indent=1) + "\n",
        encoding="utf-8",
    )
    tmp.replace(directory / (name + ".json"))
    (directory / (name + ".timing.json")).write_text(
        json.dumps(result["timing"], sort_keys=True, indent=1) + "\n",
        encoding="utf-8",
    )


def read_checkpoint(path: pathlib.Path) -> dict:
    body = json.loads(path.read_text())
    text = canonical(body["payload"])
    if sha256_text(text) != body["payload_sha256"]:
        raise Failure(f"{path} payload hash does not match its own payload")
    return body


# --------------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------------- #


def cmd_run(args) -> int:
    src = pathlib.Path(args.src).resolve()
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    shears = pathlib.Path(args.output_dir) / "shears"
    shears.mkdir(parents=True, exist_ok=True)

    seeds = parent_seeds()
    validation_indices = sorted(set(int(v) for v in args.validate))
    for index in validation_indices:
        if not 0 <= index < N_PARENTS:
            raise Failure(f"validation parent index {index} out of range")

    jobs = []
    # Longest jobs first: a validation glass is four shears, a baseline is one.
    for index in validation_indices:
        name = f"validation_p{index:03d}_s{seeds[index]}"
        if not (shears / f"{name}.json").exists():
            jobs.append(("validation", name, (index, seeds[index], str(args.scratch))))
    for index, seed in enumerate(seeds):
        name = f"unedited_p{index:03d}_s{seed}"
        if not (shears / f"{name}.json").exists():
            jobs.append(("unedited", name, (index, seed)))

    if not jobs:
        print(json.dumps({"status": "all checkpoints present", "n_jobs": 0}))
        return 0

    started = time.time()
    context = multiprocessing.get_context("spawn")
    done = 0
    with ProcessPoolExecutor(
        max_workers=int(args.workers), mp_context=context
    ) as pool:
        futures = {}
        for kind, name, job in jobs:
            worker = _validation_worker if kind == "validation" else _unedited_worker
            futures[pool.submit(worker, job)] = (kind, name)
        for future in as_completed(futures):
            kind, name = futures[future]
            result = future.result()
            write_checkpoint(shears, name, result)
            done += 1
            print(
                f"[{done}/{len(jobs)}] {kind} {name} "
                f"{result['timing']['total_seconds']:.1f}s",
                flush=True,
            )
    elapsed = time.time() - started
    print(
        json.dumps(
            {
                "status": "run complete",
                "n_jobs": len(jobs),
                "workers": int(args.workers),
                "wall_clock_seconds": round(elapsed, 3),
            }
        )
    )
    return 0


# --------------------------------------------------------------------------- #
# analyse
# --------------------------------------------------------------------------- #


def cmd_analyse(args) -> int:
    src = pathlib.Path(args.src).resolve()
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    import numpy as np
    import pandas as pd
    import scipy
    from scipy import stats

    started = time.time()
    out_dir = pathlib.Path(args.output_dir)
    shears = out_dir / "shears"
    status = "VERIFIED"
    blockers: list[str] = []

    # ---------------- inputs ------------------------------------------------
    deposit = pd.read_parquet(DEPOSIT)
    deposit = deposit[
        (deposit["n"].astype(int) == N)
        & np.isclose(deposit["T_prep"].to_numpy(float), T_PREP, rtol=0.0, atol=0.0)
    ].copy()
    if int(deposit["parent_seed"].nunique()) != N_PARENTS:
        raise Failure(
            f"deposit holds {deposit['parent_seed'].nunique()} parents, want "
            f"{N_PARENTS}"
        )
    if sorted(deposit["arm"].astype(str).unique()) != sorted(ARMS):
        raise Failure(f"deposit arms are {sorted(deposit['arm'].unique())}")
    deposited_seeds = sorted(int(s) for s in deposit["parent_seed"].unique())
    if deposited_seeds != parent_seeds():
        raise Failure("deposited parent seeds are not seed0 + 1013 i")

    published = json.loads(PUBLISHED_ORACLE.read_text())
    oracle = published["mechanics"]

    input_receipt = {
        "deposited_edited_arms": {
            "path": str(DEPOSIT),
            "sha256": sha256_path(DEPOSIT),
            "n_rows_used": int(len(deposit)),
            "n_parents": int(deposit["parent_seed"].nunique()),
            "arms": sorted(deposit["arm"].astype(str).unique().tolist()),
        },
        "published_oracle_price": {
            "path": str(PUBLISHED_ORACLE),
            "sha256": sha256_path(PUBLISHED_ORACLE),
            "role": "read only, for comparison; nothing here recomputes it",
        },
        "frozen_library": {
            "path": str(REPO_SRC),
            "note": (
                "imported, never modified; the run used a byte-identical copy at "
                "the path below so that the numba on-disk cache cannot write "
                "inside the published git repository"
            ),
            "run_copy_path": str(src),
            "repo_tree": source_tree_sha256(REPO_SRC / "codimension"),
            "run_copy_tree": source_tree_sha256(src / "codimension"),
        },
    }
    if (
        input_receipt["frozen_library"]["repo_tree"]["tree_sha256"]
        != input_receipt["frozen_library"]["run_copy_tree"]["tree_sha256"]
    ):
        status = "FAILED"
        blockers.append("the run copy of the library is not byte identical to repo/src")

    # ---------------- unedited checkpoints ----------------------------------
    unedited: dict[int, dict] = {}
    unedited_receipt = {}
    for index, seed in enumerate(parent_seeds()):
        path = shears / f"unedited_p{index:03d}_s{seed}.json"
        if not path.exists():
            raise Failure(f"missing unedited checkpoint {path}")
        body = read_checkpoint(path)
        payload = body["payload"]
        if int(payload["parent_seed"]) != seed:
            raise Failure(f"{path} carries the wrong parent seed")
        unedited[seed] = payload
        unedited_receipt[str(seed)] = {
            "checkpoint": path.name,
            "payload_sha256": body["payload_sha256"],
        }

    # ---------------- gate 1: reference-column identity ---------------------
    def relative(a: float, b: float) -> float:
        scale = max(abs(a), abs(b))
        return 0.0 if scale == 0.0 else abs(a - b) / scale

    gate1 = {
        "what": (
            "controllability._reference_worker writes eleven quantities of the "
            "UNEDITED run and its preparation into every deposited row; the "
            "recomputed unedited run must reproduce all of them"
        ),
        "tolerance_rationale": TOLERANCE_RATIONALE,
        "discrete_columns": {
            "columns": list(REFERENCE_COLUMNS_DISCRETE) + ["band_field_source_ref"],
            "tolerance": DISCRETE_TOL,
            "test": "bitwise identical",
        },
        "continuous_columns": {
            "columns": list(REFERENCE_COLUMNS_CONTINUOUS),
            "relative_tolerance": RELATIVE_TOL,
        },
        "per_column_max_abs_diff": {},
        "per_column_max_rel_diff": {},
        "n_discrete_mismatches": 0,
        "worst_rel_diff": 0.0,
        "passed": True,
    }
    columns_all = list(REFERENCE_COLUMNS_DISCRETE) + list(REFERENCE_COLUMNS_CONTINUOUS)
    worst_abs = {c: 0.0 for c in columns_all}
    worst_rel = {c: 0.0 for c in columns_all}
    for seed in parent_seeds():
        rows = deposit[deposit["parent_seed"].astype(int) == seed]
        for column in columns_all:
            values = rows[column].to_numpy(float)
            if not np.all(values == values[0]):
                raise Failure(
                    f"deposited {column} differs between arms of parent {seed}; "
                    "it is a property of the unedited run and must not"
                )
            a, b = float(unedited[seed][column]), float(values[0])
            worst_abs[column] = max(worst_abs[column], abs(a - b))
            worst_rel[column] = max(worst_rel[column], relative(a, b))
            if column in REFERENCE_COLUMNS_DISCRETE:
                if a != b:
                    gate1["n_discrete_mismatches"] += 1
                    gate1["passed"] = False
            elif relative(a, b) > RELATIVE_TOL:
                gate1["passed"] = False
        if str(rows["band_field_source_ref"].iloc[0]) != str(
            unedited[seed]["band_field_source_ref"]
        ):
            gate1["n_discrete_mismatches"] += 1
            gate1["passed"] = False
    gate1["per_column_max_abs_diff"] = {k: float(v) for k, v in worst_abs.items()}
    gate1["per_column_max_rel_diff"] = {k: float(v) for k, v in worst_rel.items()}
    gate1["worst_rel_diff"] = float(max(worst_rel.values()))
    if not gate1["passed"]:
        status = "FAILED"
        blockers.append("reference-column identity gate failed")

    # ---------------- gate 2: edited-arm regeneration -----------------------
    validation_paths = sorted(
        p for p in shears.glob("validation_p*.json") if not p.name.endswith(".timing.json")
    )
    gate2 = {
        "what": (
            "run_plane_selector rerun one glass at a time at seed0 = parent_seed; "
            "the regenerated peak_stress, overshoot and shear_modulus of all "
            "three deposited arms must reproduce the deposited values"
        ),
        "tolerance_rationale": TOLERANCE_RATIONALE,
        "continuous_endpoints": {
            "columns": list(ARM_CONTINUOUS),
            "relative_tolerance": RELATIVE_TOL,
        },
        "discrete_endpoints": {
            "columns": list(ARM_DISCRETE),
            "tolerance": DISCRETE_TOL,
            "test": (
                "bitwise identical; the edit centre is the output of the whole "
                "selector, so an identical centre means the propensity field, the "
                "plane ranking and the arm assignment are reproduced exactly"
            ),
        },
        "n_glasses": len(validation_paths),
        "n_arms_checked": 0,
        "glasses": {},
        "max_abs_diff": {c: 0.0 for c in ARM_CONTINUOUS},
        "max_rel_diff": {c: 0.0 for c in ARM_CONTINUOUS},
        "n_discrete_mismatches": 0,
        "worst_rel_diff": 0.0,
        "passed": bool(validation_paths),
    }
    if not validation_paths:
        status = "FAILED"
        blockers.append("no edited-arm regeneration was run; gate 2 cannot pass")
    for path in validation_paths:
        body = read_checkpoint(path)
        payload = body["payload"]
        seed = int(payload["parent_seed"])
        rows = deposit[deposit["parent_seed"].astype(int) == seed]
        entry = {
            "parent_index": int(payload["parent_index"]),
            "parent_seed": seed,
            "checkpoint": path.name,
            "payload_sha256": body["payload_sha256"],
            "arms": {},
        }
        for arm in ARMS:
            deposited_row = rows[rows["arm"].astype(str) == arm]
            if len(deposited_row) != 1:
                raise Failure(f"parent {seed} does not hold exactly one {arm} row")
            deposited_row = deposited_row.iloc[0]
            regenerated = payload["arms"][arm]
            arm_entry = {}
            gate2["n_arms_checked"] += 1
            for column in ARM_CONTINUOUS:
                a = float(regenerated[column])
                b = float(deposited_row[column])
                rel = relative(a, b)
                gate2["max_abs_diff"][column] = max(
                    gate2["max_abs_diff"][column], abs(a - b)
                )
                gate2["max_rel_diff"][column] = max(gate2["max_rel_diff"][column], rel)
                if rel > RELATIVE_TOL:
                    gate2["passed"] = False
                arm_entry[column] = {
                    "regenerated": a,
                    "deposited": b,
                    "abs_diff": abs(a - b),
                    "rel_diff": rel,
                }
            for column in ARM_DISCRETE:
                a = float(regenerated[column])
                b = float(deposited_row[column])
                if a != b:
                    gate2["n_discrete_mismatches"] += 1
                    gate2["passed"] = False
                arm_entry[column] = {
                    "regenerated": a,
                    "deposited": b,
                    "abs_diff": abs(a - b),
                }
            arm_entry["abs_placement_error"] = {
                "regenerated": float(regenerated["abs_placement_error"]),
                "deposited": float(deposited_row["abs_placement_error"]),
                "abs_diff": abs(
                    float(regenerated["abs_placement_error"])
                    - float(deposited_row["abs_placement_error"])
                ),
                "note": "recorded, not gated; the endpoint is not this artifact's subject",
            }
            entry["arms"][arm] = arm_entry
        gate2["glasses"][str(seed)] = entry
    gate2["worst_rel_diff"] = float(max(gate2["max_rel_diff"].values(), default=0.0))
    if not gate2["passed"]:
        status = "FAILED"
        blockers.append("edited-arm regeneration gate failed")

    # ---------------- the prices -------------------------------------------
    seeds = parent_seeds()
    ref = {
        "peak_stress": np.array(
            [unedited[s]["peak_stress"] for s in seeds], dtype=float
        ),
        "overshoot": np.array([unedited[s]["overshoot"] for s in seeds], dtype=float),
        "shear_modulus": np.array(
            [unedited[s]["shear_modulus"] for s in seeds], dtype=float
        ),
    }
    edited: dict[str, dict[str, np.ndarray]] = {}
    captured: dict[str, np.ndarray] = {}
    for arm in ARMS:
        block = (
            deposit[deposit["arm"].astype(str) == arm]
            .set_index(deposit[deposit["arm"].astype(str) == arm]["parent_seed"].astype(int))
            .reindex(seeds)
        )
        edited[arm] = {
            key: block[key].to_numpy(float)
            for key in ("peak_stress", "overshoot", "shear_modulus")
        }
        captured[arm] = block["captured"].to_numpy(bool)

    # one index matrix, drawn once and shared by every arm and endpoint
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(0, N_PARENTS, size=(BOOTSTRAP_N, N_PARENTS))

    def interval(samples):
        low, high = np.quantile(samples, [0.025, 0.975])
        return {"ci_low": float(low), "ci_high": float(high)}

    def stat(values):
        values = np.asarray(values, dtype=float)
        return {
            "estimate": float(np.median(values)),
            **interval(np.median(values[indices], axis=1)),
            "n_glasses": int(values.size),
            "n_negative": int(np.sum(values < 0.0)),
            "n_below_one": int(np.sum(values < 1.0)),
        }

    prices = {}
    for arm in ARMS:
        peak_ratio = edited[arm]["peak_stress"] / ref["peak_stress"]
        over_ratio = edited[arm]["overshoot"] / ref["overshoot"]
        modulus_ratio = edited[arm]["shear_modulus"] / ref["shear_modulus"]
        peak_diff = edited[arm]["peak_stress"] - ref["peak_stress"]
        over_diff = edited[arm]["overshoot"] - ref["overshoot"]
        modulus_diff = edited[arm]["shear_modulus"] - ref["shear_modulus"]
        joint = (
            captured[arm]
            & (peak_ratio >= PEAK_THRESHOLD)
            & (over_ratio >= OVER_THRESHOLD)
        )
        wilcoxon_peak = stats.wilcoxon(
            edited[arm]["peak_stress"], ref["peak_stress"], alternative="less"
        )
        wilcoxon_over = stats.wilcoxon(
            edited[arm]["overshoot"], ref["overshoot"], alternative="less"
        )
        prices[arm] = {
            "is_blind_structural_selector": bool(arm == BLIND_ARM),
            "uses_future_information": bool(arm == "displaced"),
            "n_glasses": N_PARENTS,
            "median_peak_ratio": stat(peak_ratio),
            "median_overshoot_ratio": stat(over_ratio),
            "median_shear_modulus_ratio": stat(modulus_ratio),
            "median_peak_difference": stat(peak_diff),
            "median_overshoot_difference": stat(over_diff),
            "median_shear_modulus_difference": stat(modulus_diff),
            "peak_ratio_of_means": float(
                edited[arm]["peak_stress"].mean() / ref["peak_stress"].mean()
            ),
            "overshoot_ratio_of_means": float(
                edited[arm]["overshoot"].mean() / ref["overshoot"].mean()
            ),
            "shear_modulus_ratio_of_means": float(
                edited[arm]["shear_modulus"].mean() / ref["shear_modulus"].mean()
            ),
            "peak_loss_pct_of_means": float(
                (1.0 - edited[arm]["peak_stress"].mean() / ref["peak_stress"].mean())
                * 100.0
            ),
            "overshoot_loss_pct_of_means": float(
                (1.0 - edited[arm]["overshoot"].mean() / ref["overshoot"].mean())
                * 100.0
            ),
            "wilcoxon_peak_less": {
                "statistic": float(wilcoxon_peak.statistic),
                "p_value": float(wilcoxon_peak.pvalue),
                "alternative": "edited peak_stress less than unedited",
            },
            "wilcoxon_overshoot_less": {
                "statistic": float(wilcoxon_over.statistic),
                "p_value": float(wilcoxon_over.pvalue),
                "alternative": "edited overshoot less than unedited",
            },
            "retention_counts": {
                "peak_ratio_at_or_above_0.95": int(
                    np.sum(peak_ratio >= PEAK_THRESHOLD)
                ),
                "overshoot_ratio_at_or_above_0.90": int(
                    np.sum(over_ratio >= OVER_THRESHOLD)
                ),
                "both_mechanics": int(
                    np.sum(
                        (peak_ratio >= PEAK_THRESHOLD)
                        & (over_ratio >= OVER_THRESHOLD)
                    )
                ),
                "captured_at_1.5_diameters": int(np.sum(captured[arm])),
                "joint_capture_and_both_mechanics": int(np.sum(joint)),
                "n_glasses": N_PARENTS,
                "definition": (
                    "captured and peak_ratio >= 0.95 and over_ratio >= 0.90, the "
                    "deposited Fig. 4(c) rule"
                ),
            },
        }

    # blind minus the two comparators, paired on the same glasses
    contrasts = {}
    for other in ("low_softness_plane", "displaced"):
        for key, label in (
            ("peak_stress", "peak_ratio"),
            ("overshoot", "overshoot_ratio"),
        ):
            blind_ratio = edited[BLIND_ARM][key] / ref[key]
            other_ratio = edited[other][key] / ref[key]
            contrasts[f"{BLIND_ARM}_minus_{other}_{label}"] = stat(
                blind_ratio - other_ratio
            )

    # ---------------- secondary, matched to the published Fig. 4(c) cohort ---
    matched = matched_cohort_block(np, pd, published)
    gate3 = matched["estimator_reproduction_of_the_published_oracle_price"]
    if not matched["unedited_reference_identity_check"]["passed"]:
        status = "FAILED"
        blockers.append(
            "the two lanes' unedited reference does not agree, so the matched "
            "cohort join is not valid"
        )
    if not gate3["passed"]:
        status = "FAILED"
        blockers.append(
            "this script's estimator does not reproduce the published oracle price"
        )

    per_parent = []
    for index, seed in enumerate(seeds):
        entry = {
            "parent_index": index,
            "parent_id": str(unedited[seed]["parent_id"]),
            "parent_seed": seed,
            "unedited": {
                "peak_stress": float(unedited[seed]["peak_stress"]),
                "overshoot": float(unedited[seed]["overshoot"]),
                "shear_modulus": float(unedited[seed]["shear_modulus"]),
                "gamma_at_max_drop": float(unedited[seed]["gamma_at_max_drop"]),
                "drop_max": float(unedited[seed]["drop_max"]),
                "n_unconverged": int(unedited[seed]["n_unconverged"]),
                "worst_fmax": float(unedited[seed]["worst_fmax"]),
                "equilibrated": bool(unedited[seed]["equilibrated"]),
            },
            "arms": {},
        }
        for arm in ARMS:
            entry["arms"][arm] = {
                "peak_stress": float(edited[arm]["peak_stress"][index]),
                "overshoot": float(edited[arm]["overshoot"][index]),
                "shear_modulus": float(edited[arm]["shear_modulus"][index]),
                "peak_ratio": float(
                    edited[arm]["peak_stress"][index] / ref["peak_stress"][index]
                ),
                "overshoot_ratio": float(
                    edited[arm]["overshoot"][index] / ref["overshoot"][index]
                ),
                "shear_modulus_ratio": float(
                    edited[arm]["shear_modulus"][index] / ref["shear_modulus"][index]
                ),
                "peak_difference": float(
                    edited[arm]["peak_stress"][index] - ref["peak_stress"][index]
                ),
                "overshoot_difference": float(
                    edited[arm]["overshoot"][index] - ref["overshoot"][index]
                ),
                "captured_at_1.5_diameters": bool(captured[arm][index]),
            }
        per_parent.append(entry)

    payload = {
        "artifact": "unedited mechanics baseline for the plane-selection campaign",
        "purpose": (
            "the mechanical price of the blind structural selector, the "
            "high_softness_plane arm, measured against its own unedited parent "
            "glass; the price was previously unreported because no unedited "
            "reference shear was stored for these 30 parents"
        ),
        "status": status,
        "blockers": blockers,
        "sample_size_unit": "independent parent glass",
        "n_glasses": N_PARENTS,
        "cohort": {
            "n": N,
            "T_prep": T_PREP,
            "seed0": SEED0,
            "parent_seed_stride": PARENT_SEED_STRIDE,
            "parent_seeds": seeds,
            "parent_ids": [str(unedited[s]["parent_id"]) for s in seeds],
            "note": (
                "the same 30 glasses the deposited plane_selector.parquet holds; "
                "disjoint from base_n1024_t007 (seed0 = 1400000) and from the "
                "T_prep = 0.035 ceiling cohort (seed0 = 2400000)"
            ),
        },
        "protocol": {
            "read_from": [
                "codimension.selectors.planesel.run_plane_selector (defaults)",
                "codimension.perturb.controllability._reference_worker",
                "codimension.perturb.placement._shear_and_phenotype",
                "codimension.engine.prepare.prepare_parent",
                "codimension.engine.shear.aqs_shear",
                "codimension.engine.shear.shear_modulus",
                "codimension.instruments.phenotype.failure_observables",
                "scripts/scaleup_campaign.py (sharding identity for one glass)",
                "plane_selector.parquet key-value metadata",
            ],
            "preparation": {
                "call": "prepare_parent(n, T_prep, seed, n_sweeps_equil, n_sweeps_prod)",
                "n": N,
                "T_prep": T_PREP,
                "n_sweeps_equil": N_SWEEPS_EQUIL,
                "n_sweeps_prod": N_SWEEPS_PROD,
                "rho": 1.0,
                "swap_prob": 0.2,
                "swap_dmax": 0.2,
                "quench": "FIRE to ftol 1e-10 at zero strain",
                "production_stage_seed": "seed + 10_000_000, set inside prepare_parent",
            },
            "shear": {
                "call": (
                    "_shear_and_phenotype(pos, diam, L, gamma_max, dgamma, ftol, "
                    "flow_window, stepper) with no edit applied"
                ),
                "pre_shear_minimization": "fire_minimize(pos, diam, L, 0.0, ftol)",
                "gamma_max": GAMMA_MAX,
                "dgamma": DGAMMA,
                "n_strain_steps": int(round(GAMMA_MAX / DGAMMA)),
                "ftol": FTOL,
                "minimizer": "FIRE, stepper='fire', affine kick then minimize at fixed strain",
                "boundary": "Lees-Edwards simple shear",
                "ref_gamma": REF_GAMMA,
                "flow_window": list(FLOW_WINDOW),
                "detect_ignition": True,
            },
            "definitions": {
                "peak_stress": "nanmax(sigma_xy) over the whole run",
                "shear_modulus": (
                    "through-origin least-squares slope of sigma_xy - sigma_xy[0] "
                    f"on gamma for gamma <= {GAMMA_FIT_MAX}"
                ),
                "overshoot": (
                    "(peak - flow) / (peak - sigma_xy[0]) with flow the mean "
                    "sigma_xy over 0.15 <= gamma <= 0.20; NaN if the rise is not "
                    "positive"
                ),
            },
            "unchanged_from_the_edited_arms": (
                "the unedited run differs from an edited arm only in that "
                "apply_matched_shell_edit is not called; preparation, "
                "pre-shear minimization, dgamma, gamma_max, ftol, minimizer, "
                "ref_gamma and every observable definition are the same code"
            ),
        },
        "seeding": {
            "parent_seed": "seed0 + 1013 * parent_index, seed0 = 910000",
            "edit_seed": "parent_seed + 500000, used by the edited arms only",
            "randomness_in_an_unedited_run": (
                "prepare_parent(seed=parent_seed) alone: the jittered initial "
                "configuration, the diameter sample and both swap-MC stages. AQS "
                "shear draws no random numbers, so the unedited mechanics of a "
                "parent is a deterministic function of its parent seed"
            ),
            "parallelism": (
                "one glass per worker process, spawn context, one numerical "
                "thread per process; no random state is shared between workers "
                "and the result does not depend on the worker count"
            ),
        },
        "inputs": input_receipt,
        "validation": {
            "rule": (
                "gates 1 and 2 must pass before the primary price is comparable, "
                "gates 3 and 4 before the secondary one; a failed gate means the "
                "protocol or the estimator was not fully recovered"
            ),
            "gate_1_reference_column_identity": gate1,
            "gate_2_edited_arm_regeneration": gate2,
            "gate_3_estimator_reproduces_the_published_oracle_price": gate3,
            "gate_4_matched_cohort_unedited_reference_identity": matched[
                "unedited_reference_identity_check"
            ],
        },
        "estimators": {
            "read_from": (
                "rebuild_consolidation.py, the Stage-0 ceiling rebuild that "
                "produced the published Fig. 4(c) mechanics"
            ),
            "point_estimate": "np.median over the 30 paired per-glass values",
            "interval": (
                "percentile bootstrap resampling the parent glass with "
                "replacement, np.quantile(samples, [0.025, 0.975])"
            ),
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_resamples": BOOTSTRAP_N,
            "confidence_level": CONFIDENCE_LEVEL,
            "resamples_drawn_once_and_shared": True,
            "ratio_of_means": "mean(edited) / mean(unedited), as in Fig. 4(c)",
            "joint_retention_thresholds": {
                "peak_ratio": PEAK_THRESHOLD,
                "overshoot_ratio": OVER_THRESHOLD,
            },
        },
        "unedited_baseline": {
            "checkpoints": unedited_receipt,
            "peak_stress_median": float(np.median(ref["peak_stress"])),
            "overshoot_median": float(np.median(ref["overshoot"])),
            "shear_modulus_median": float(np.median(ref["shear_modulus"])),
            "n_unconverged_total": int(
                sum(int(unedited[s]["n_unconverged"]) for s in seeds)
            ),
            "worst_fmax_over_glasses": float(
                max(float(unedited[s]["worst_fmax"]) for s in seeds)
            ),
            "n_not_equilibrated": int(
                sum(0 if unedited[s]["equilibrated"] else 1 for s in seeds)
            ),
        },
        "price_by_arm": prices,
        "blind_minus_comparator_contrasts": contrasts,
        "published_oracle_price_for_comparison": {
            "arm": "oracle, the realized band plane",
            "cohort": {
                "n_glasses": int(oracle["n_glasses"]),
                "n": 1024,
                "T_prep": 0.035,
                "seed0": 2_400_000,
                "note": (
                    "a DIFFERENT and deeper-annealed cohort than the 30 glasses "
                    "priced here; the two prices are not paired and any "
                    "difference between them mixes arm with preparation depth"
                ),
            },
            "median_peak_ratio": oracle["median_peak_ratio"],
            "median_overshoot_ratio": oracle["median_overshoot_ratio"],
            "peak_ratio_of_means": oracle["peak_ratio_of_means"],
            "overshoot_ratio_of_means": oracle["overshoot_ratio_of_means"],
            "joint_retention_hits": oracle["joint_retention_hits"],
            "joint_retention_n": oracle["joint_retention_n"],
        },
        "per_parent": per_parent,
        "matched_cohort_secondary": matched,
        "limits": [
            "The 30 glasses are prepared at T_prep = 0.07. The published oracle "
            "price is 60 glasses at T_prep = 0.035. A comparison across the two "
            "is unpaired and confounds the arm with the preparation depth, which "
            "is why the matched-cohort secondary block exists.",
            "This artifact adds an unedited arm to an existing edited deposit. "
            "It changes no deposited value, no endpoint and no placement result.",
            "The edited arms are read from the deposit rather than rerun for all "
            "30 glasses; gate 2 rerun them for the validation glasses only.",
        ],
        "library_versions_note": (
            "library versions are recorded in run_meta.json, which is not part "
            "of this hashed payload"
        ),
    }

    text = canonical(payload)
    artifact = {"payload": payload, "payload_sha256": sha256_text(text)}
    artifact_path = out_dir / ARTIFACT_NAME
    artifact_path.write_text(
        json.dumps(artifact, sort_keys=True, separators=(",", ":"), indent=1) + "\n",
        encoding="utf-8",
    )

    run_meta = {
        "note": (
            "not part of the hashed payload; carries everything that is not "
            "reproducible byte for byte"
        ),
        "artifact": ARTIFACT_NAME,
        "artifact_sha256": sha256_path(artifact_path),
        "payload_sha256": artifact["payload_sha256"],
        "script_path": str(pathlib.Path(__file__).resolve()),
        "script_sha256": sha256_path(pathlib.Path(__file__).resolve()),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "analyse_wall_clock_seconds": round(time.time() - started, 3),
        "shear_timings": [
            json.loads(p.read_text()) | {"file": p.name}
            for p in sorted(shears.glob("*.timing.json"))
        ],
    }
    (out_dir / RUN_META_NAME).write_text(
        json.dumps(run_meta, sort_keys=True, indent=1) + "\n", encoding="utf-8"
    )

    blind = prices[BLIND_ARM]
    print(
        json.dumps(
            {
                "status": status,
                "blockers": blockers,
                "gate_1_passed": gate1["passed"],
                "gate_1_worst_rel_diff": gate1["worst_rel_diff"],
                "gate_1_n_discrete_mismatches": gate1["n_discrete_mismatches"],
                "gate_2_passed": gate2["passed"],
                "gate_2_n_arms_checked": gate2["n_arms_checked"],
                "gate_2_max_abs_diff": gate2["max_abs_diff"],
                "gate_2_max_rel_diff": gate2["max_rel_diff"],
                "gate_2_n_discrete_mismatches": gate2["n_discrete_mismatches"],
                "gate_3_passed": gate3["passed"],
                "gate_4_passed": matched["unedited_reference_identity_check"][
                    "passed"
                ],
                "blind_median_peak_ratio": blind["median_peak_ratio"],
                "blind_median_overshoot_ratio": blind["median_overshoot_ratio"],
                "blind_peak_ratio_of_means": blind["peak_ratio_of_means"],
                "blind_overshoot_ratio_of_means": blind["overshoot_ratio_of_means"],
                "matched_cohort_blind_median_peak_ratio": matched["price_by_arm"][
                    BLIND_ARM
                ]["median_peak_ratio"],
                "matched_cohort_blind_median_overshoot_ratio": matched["price_by_arm"][
                    BLIND_ARM
                ]["median_overshoot_ratio"],
                "matched_cohort_oracle_median_peak_ratio": matched["price_by_arm"][
                    "oracle"
                ]["median_peak_ratio"],
                "matched_cohort_oracle_median_overshoot_ratio": matched["price_by_arm"][
                    "oracle"
                ]["median_overshoot_ratio"],
                "artifact": str(artifact_path),
                "artifact_sha256": run_meta["artifact_sha256"],
                "payload_sha256": artifact["payload_sha256"],
            },
            sort_keys=True,
            indent=1,
        )
    )
    return 0 if status == "VERIFIED" else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", default=str(HERE))
    parser.add_argument("--src", default=str(DEFAULT_SRC))
    sub = parser.add_subparsers(dest="command", required=True)

    runner = sub.add_parser("run", help="shear the baselines and validation glasses")
    runner.add_argument("--workers", type=int, required=True)
    runner.add_argument(
        "--validate",
        type=int,
        nargs="*",
        default=[0, 4],
        help="parent indices whose three EDITED arms are regenerated",
    )
    runner.add_argument("--scratch", default="/tmp/d11/scratch")
    runner.set_defaults(handler=cmd_run)

    analyser = sub.add_parser("analyse", help="validate, price, write the artifact")
    analyser.set_defaults(handler=cmd_analyse)

    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
