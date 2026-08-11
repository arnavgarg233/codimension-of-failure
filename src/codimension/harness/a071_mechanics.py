"""C4 exact-healed mechanics baselines from banked Stage-0 dose rows.

The operative denominator is the banked soft10 dose-0.35 row for the same
parent and arm, never the propensity baseline or any stored peak_base column.
The propensity baseline frame is read only for the retired defective
comparator, which is reported separately and never feeds an operative metric.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "DENOMINATOR_DOSE",
    "ENDPOINT_DOSES",
    "ENDPOINT_GRID_SHA256",
    "HEALED_ABS_DU_MAX",
    "REQUIRED_COLUMNS",
    "healed_denominator_mask",
    "pair_exact_denominator",
    "endpoint_metrics",
    "capture_counts",
    "retired_propensity_comparator",
    "registry_rows",
]

#: The exact-healed denominator dose on the soft10 grid.
DENOMINATOR_DOSE = 0.35
#: Operative endpoint doses measured against the denominator.
ENDPOINT_DOSES = (0.70, 1.40, 2.80)
#: Semantic SHA-256 of the frozen Stage-0 endpoint-grid payload this
#: analysis is bound to. The CLI verifies the chain file against it.
ENDPOINT_GRID_SHA256 = "c9fae1ee4d5a2fa9b98d66bf17d3877a247ccdba19110a421480831cb8cd34e9"
#: Healing qualifier: |du_inherent| below this and no basin change.
HEALED_ABS_DU_MAX = 1e-9
#: Columns the banked dose frame must carry for this analysis.
REQUIRED_COLUMNS = (
    "parent_id",
    "arm",
    "dose",
    "selector_field",
    "du_inherent",
    "basin_changed",
    "peak_stress",
    "overshoot",
    "captured",
)

_PAIR_KEYS = ["parent_id", "arm"]
_RETIRED_METRIC = "retired_defective_propensity_peak_loss_pct"


def _dose_mask(frame: pd.DataFrame, dose: float) -> np.ndarray:
    return np.isclose(frame["dose"].to_numpy(dtype=float), dose, rtol=0.0, atol=1e-12)


def healed_denominator_mask(frame: pd.DataFrame) -> pd.Series:
    """True where a row is exactly healed: |du_inherent| < 1e-9, same basin."""
    du = frame["du_inherent"].to_numpy(dtype=float)
    basin = frame["basin_changed"].to_numpy(dtype=bool)
    return pd.Series((np.abs(du) < HEALED_ABS_DU_MAX) & ~basin, index=frame.index)


def pair_exact_denominator(dose_rows: pd.DataFrame, endpoint: float) -> pd.DataFrame:
    """Pair each endpoint row with its dose-0.35 same parent+arm denominator."""
    if np.isclose(endpoint, DENOMINATOR_DOSE, rtol=0.0, atol=1e-12):
        raise ValueError("endpoint dose must differ from the denominator dose")
    denominator = dose_rows[_dose_mask(dose_rows, DENOMINATOR_DOSE)]
    numerator = dose_rows[_dose_mask(dose_rows, endpoint)]
    for label, subset in (("denominator", denominator), ("endpoint", numerator)):
        if subset.duplicated(subset=_PAIR_KEYS).any():
            raise ValueError(f"{label} must hold exactly one row per parent+arm")
    paired = numerator.merge(
        denominator[_PAIR_KEYS + ["peak_stress", "overshoot"]],
        on=_PAIR_KEYS,
        how="inner",
        suffixes=("", "_denominator"),
        validate="one_to_one",
    )
    return paired


def endpoint_metrics(
    dose_rows: pd.DataFrame, endpoint: float, *, wilcoxon: bool = False
) -> dict:
    """Peak/overshoot ratios and losses for one endpoint against dose 0.35."""
    paired = pair_exact_denominator(dose_rows, endpoint)
    denominator = dose_rows[_dose_mask(dose_rows, DENOMINATOR_DOSE)]
    peak_ratio = paired["peak_stress"] / paired["peak_stress_denominator"]
    overshoot_ratio = paired["overshoot"] / paired["overshoot_denominator"]
    metrics = {
        "dose": float(endpoint),
        "n_pairs": int(len(paired)),
        "n_denominator": int(len(denominator)),
        "n_denominator_healed": int(healed_denominator_mask(denominator).sum()),
        "peak_ratio_mean": float(peak_ratio.mean()),
        "peak_ratio_median": float(peak_ratio.median()),
        "peak_loss_pct": float((1.0 - peak_ratio.mean()) * 100.0),
        "overshoot_ratio_mean": float(overshoot_ratio.mean()),
        "overshoot_ratio_median": float(overshoot_ratio.median()),
        "overshoot_loss_pct": float((1.0 - overshoot_ratio.mean()) * 100.0),
    }
    if wilcoxon:
        result = stats.wilcoxon(
            paired["peak_stress"],
            paired["peak_stress_denominator"],
            alternative="less",
        )
        metrics["wilcoxon_statistic"] = float(result.statistic)
        metrics["wilcoxon_pvalue"] = float(result.pvalue)
    return metrics


def capture_counts(dose_rows: pd.DataFrame) -> dict:
    """Captured rows per dose as {dose: (n_captured, n_total)}."""
    counts = {}
    for dose in (DENOMINATOR_DOSE, *ENDPOINT_DOSES):
        subset = dose_rows[_dose_mask(dose_rows, dose)]
        counts[float(dose)] = (int(subset["captured"].sum()), int(len(subset)))
    return counts


def retired_propensity_comparator(
    dose_rows: pd.DataFrame, baseline_rows: pd.DataFrame
) -> dict:
    """Defective retired comparator: dose-0.70 peak vs propensity baseline.

    This reproduces the historical 1.814% loss that used the propensity
    baseline as denominator. It is kept only as a labeled retired comparator
    and is never the operative denominator.
    """
    numerator = dose_rows[_dose_mask(dose_rows, ENDPOINT_DOSES[0])]
    if baseline_rows.duplicated(subset=_PAIR_KEYS).any():
        raise ValueError("baseline must hold exactly one row per parent+arm")
    paired = numerator.merge(
        baseline_rows[_PAIR_KEYS + ["peak_stress"]],
        on=_PAIR_KEYS,
        how="inner",
        suffixes=("", "_baseline"),
        validate="one_to_one",
    )
    ratio = paired["peak_stress"] / paired["peak_stress_baseline"]
    return {
        "n_pairs": int(len(paired)),
        "peak_loss_pct": float((1.0 - ratio.mean()) * 100.0),
        "note": "retired comparator only; never the operative denominator",
    }


def registry_rows(dose_rows: pd.DataFrame, baseline_rows: pd.DataFrame) -> pd.DataFrame:
    """Long-format metric rows for every dose, for the registry artifact."""
    rows = []

    def add(dose, metric, value, n, note):
        rows.append(
            {"dose": float(dose), "metric": metric, "value": float(value), "n": int(n), "note": note}
        )

    counts = capture_counts(dose_rows)
    denominator = dose_rows[_dose_mask(dose_rows, DENOMINATOR_DOSE)]
    add(
        DENOMINATOR_DOSE,
        "denominator_healed_n",
        int(healed_denominator_mask(denominator).sum()),
        len(denominator),
        "abs(du_inherent)<1e-9 and basin_changed false",
    )
    for dose, (n_captured, n_total) in counts.items():
        add(dose, "capture_n", n_captured, n_total, "capture invariant count")
    for endpoint in ENDPOINT_DOSES:
        metrics = endpoint_metrics(
            dose_rows, endpoint, wilcoxon=np.isclose(endpoint, ENDPOINT_DOSES[0])
        )
        n = metrics["n_pairs"]
        add(endpoint, "peak_ratio_mean", metrics["peak_ratio_mean"], n, "vs exact dose-0.35 denominator")
        add(endpoint, "peak_ratio_median", metrics["peak_ratio_median"], n, "vs exact dose-0.35 denominator")
        add(endpoint, "peak_loss_pct", metrics["peak_loss_pct"], n, "(1 - peak_ratio_mean) * 100")
        add(endpoint, "overshoot_ratio_mean", metrics["overshoot_ratio_mean"], n, "vs exact dose-0.35 denominator")
        add(endpoint, "overshoot_ratio_median", metrics["overshoot_ratio_median"], n, "vs exact dose-0.35 denominator")
        add(endpoint, "overshoot_loss_pct", metrics["overshoot_loss_pct"], n, "(1 - overshoot_ratio_mean) * 100")
        if "wilcoxon_statistic" in metrics:
            add(endpoint, "wilcoxon_statistic", metrics["wilcoxon_statistic"], n, "paired Wilcoxon dose-0.70 < dose-0.35 on peak_stress")
            add(endpoint, "wilcoxon_pvalue", metrics["wilcoxon_pvalue"], n, "paired Wilcoxon dose-0.70 < dose-0.35 on peak_stress")
    comparator = retired_propensity_comparator(dose_rows, baseline_rows)
    add(ENDPOINT_DOSES[0], _RETIRED_METRIC, comparator["peak_loss_pct"], comparator["n_pairs"], comparator["note"])
    rows.append(
        {
            "dose": np.nan,
            "metric": "endpoint_grid_sha256",
            "value": np.nan,
            "n": 0,
            "note": ENDPOINT_GRID_SHA256,
        }
    )
    return pd.DataFrame(rows, columns=["dose", "metric", "value", "n", "note"])
