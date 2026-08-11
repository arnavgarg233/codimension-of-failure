"""U1 closure statistics: the balanced high/low control that replaces the displaced arm.

The glass is the unit of analysis everywhere. Every estimator here consumes clean
banked frames that the caller has already validated, and none of them writes a
receipt, reads the quarantined closure note, or runs any simulation.
"""

import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "ARMS",
    "BALANCED_DISTANCE_TOL",
    "BOOTSTRAP_SEED",
    "C11_CAVEAT",
    "CONDITIONS",
    "DISPLACED_ARM",
    "ENDPOINTS",
    "HIGH_ARM",
    "LOW_ARM",
    "MIN_EDIT_SEPARATION",
    "N_BOOTSTRAP",
    "SUPERSESSION_STATEMENT",
    "ancova_at_zero_gap",
    "balanced_pair_summary",
    "balanced_pairs",
    "c11_diagnostics",
    "distance_gap",
    "score_at_edit",
    "wilcoxon_sensitivity",
]

HIGH_ARM = "high_softness_plane"
LOW_ARM = "low_softness_plane"
DISPLACED_ARM = "displaced"
ARMS = (HIGH_ARM, LOW_ARM, DISPLACED_ARM)
CONDITIONS = (
    "size_n256",
    "base_n1024_t007",
    "depth_t035",
    "depth_t011",
    "depth_t005",
)
ENDPOINTS = (("abs_placement_error", "less"), ("captured", "greater"))
BOOTSTRAP_SEED = 20260730
N_BOOTSTRAP = 10000
BALANCED_DISTANCE_TOL = 0.5
MIN_EDIT_SEPARATION = 5.0
_SENSITIVITY_MULTIPLIERS = (0.0, 1.0, 2.0, 3.0, 5.0)
_ALTERNATIVES = ("less", "greater")

C11_CAVEAT = (
    "the displaced arm is a weak treatment on a plane nobody selected, "
    "not a distance-matched control"
)
SUPERSESSION_STATEMENT = (
    "this retained fraction supersedes the unsupported 0.81 figure, "
    "which no clean artifact reproduces"
)
_BALANCED_CONSTRUCTION = (
    "pick the pair of already scored candidate planes whose edit sites sit at the "
    "same distance from the incumbent band to within "
    f"{BALANCED_DISTANCE_TOL} diameters and at least {MIN_EDIT_SEPARATION} "
    "diameters apart, and keep the largest positive score gap. The geometric "
    "confound is then absent by construction and no displaced arm is needed."
)


def _float(value):
    """A plain float with the sign of zero normalised.

    ``scipy.stats.theilslopes`` returns either sign of zero for a slope that is
    exactly zero, so an unnormalised payload would not be byte reproducible.
    Adding zero is exact for every other value.
    """
    return float(value) + 0.0


def _finite_array(values, label):
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{label} must be one dimensional")
    if not array.size:
        raise ValueError(f"{label} must be nonempty")
    if not np.isfinite(array).all():
        raise ValueError(f"{label} must be finite")
    return array


def score_at_edit(runs, displaced_lookup):
    """The integrated softness of the plane each run actually edited.

    The two selected arms sit on their own source plane. The displaced arm sits on
    the half-period shifted candidate plane, whose score the campaign recorded as
    null, so it is recovered from the banked displaced lookup.
    """
    for label, frame in (("runs", runs), ("displaced lookup", displaced_lookup)):
        if not isinstance(frame, pd.DataFrame):
            raise ValueError(f"{label} must be a pandas DataFrame")
    lookup = displaced_lookup
    if "glass" in lookup.columns:
        lookup = lookup.set_index("glass")
    if not lookup.index.is_unique:
        raise ValueError("displaced lookup glasses must be unique")
    if "disp_plane_score" not in lookup.columns:
        raise ValueError("displaced lookup must carry disp_plane_score")
    for column in ("arm", "glass", "plane_score_source_plane"):
        if column not in runs.columns:
            raise ValueError(f"runs must carry {column}")
    scores = runs["plane_score_source_plane"].astype(float)
    mask = runs["arm"].eq(DISPLACED_ARM)
    recovered = runs.loc[mask, "glass"].map(lookup["disp_plane_score"])
    if recovered.isna().any():
        missing = sorted(set(runs.loc[mask & recovered.isna(), "glass"]))
        raise ValueError(f"displaced glasses missing from the lookup: {missing}")
    scores = scores.astype(float).copy()
    scores.loc[mask] = recovered.astype(float)
    if not np.isfinite(scores.to_numpy(dtype=float)).all():
        raise ValueError("score at edit must be finite in every run")
    return scores


def distance_gap(treatment, control):
    """Treatment minus control distance to the incumbent band, per glass."""
    for label, frame in (("treatment", treatment), ("control", control)):
        if not isinstance(frame, pd.DataFrame):
            raise ValueError(f"{label} must be a pandas DataFrame")
        if "dist_to_incumbent_band" not in frame.columns:
            raise ValueError(f"{label} must carry dist_to_incumbent_band")
        if not frame.index.is_unique:
            raise ValueError(f"{label} glass index must be unique")
    if set(treatment.index) != set(control.index):
        raise ValueError("treatment and control must cover the same glass set")
    aligned = control["dist_to_incumbent_band"].reindex(treatment.index)
    gap = treatment["dist_to_incumbent_band"].astype(float) - aligned.astype(float)
    if not np.isfinite(gap.to_numpy(dtype=float)).all():
        raise ValueError("distance gap must be finite in every glass")
    return gap


def wilcoxon_sensitivity(
    values, covariate, slope, *, alternative, multipliers=_SENSITIVITY_MULTIPLIERS
):
    """One-sided Wilcoxon test after removing a multiple of the fitted slope."""
    if alternative not in _ALTERNATIVES:
        raise ValueError(f"alternative must be one of {_ALTERNATIVES}")
    y = _finite_array(values, "values")
    x = _finite_array(covariate, "covariate")
    if y.size != x.size:
        raise ValueError("values and covariate must share one index")
    sweep = {}
    for multiplier in multipliers:
        adjusted = y - float(multiplier) * float(slope) * x
        if np.all(adjusted == 0.0):
            pvalue = 1.0
        else:
            pvalue = _float(stats.wilcoxon(adjusted, alternative=alternative).pvalue)
        sweep[f"slope_x{float(multiplier)}"] = {
            "median_adjusted_diff": _float(np.median(adjusted)),
            "p_wilcoxon_one_sided": pvalue,
        }
    return sweep


def ancova_at_zero_gap(
    values,
    covariate,
    *,
    alternative,
    seed=BOOTSTRAP_SEED,
    n_boot=N_BOOTSTRAP,
    multipliers=_SENSITIVITY_MULTIPLIERS,
):
    """OLS ANCOVA on paired differences, read at a zero distance gap.

    The interval and the one-sided p come from resampling glasses with
    replacement, which is the only unit the design randomised over. Theil-Sen is
    co-reported so the reading does not rest on one loss function.
    """
    if alternative not in _ALTERNATIVES:
        raise ValueError(f"alternative must be one of {_ALTERNATIVES}")
    for label, series in (("values", values), ("covariate", covariate)):
        if not isinstance(series, pd.Series):
            raise ValueError(f"{label} must be a pandas Series")
    if not values.index.equals(covariate.index):
        raise ValueError("values and covariate must share one index")
    y = _finite_array(values.to_numpy(), "values")
    x = _finite_array(covariate.to_numpy(), "covariate")
    if int(n_boot) <= 0:
        raise ValueError("n_boot must be a positive integer")
    design = np.column_stack([np.ones_like(x), x])
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    theil = stats.theilslopes(y, x)
    rng = np.random.default_rng(seed)
    draws = np.empty(int(n_boot))
    indices = rng.integers(0, len(y), size=(int(n_boot), len(y)))
    for step in range(int(n_boot)):
        sample = indices[step]
        resampled = np.column_stack([np.ones(len(sample)), x[sample]])
        draws[step] = np.linalg.lstsq(resampled, y[sample], rcond=None)[0][0]
    lower, upper = np.nanpercentile(draws, [2.5, 97.5])
    if alternative == "less":
        pvalue = _float(np.nanmean(draws >= 0.0))
    else:
        pvalue = _float(np.nanmean(draws <= 0.0))
    return {
        "n": int(len(y)),
        "alternative": alternative,
        "ols_slope_on_distance_gap": _float(beta[1]),
        "effect_at_zero_distance_gap": _float(beta[0]),
        "ci95_effect_at_zero_gap": [_float(lower), _float(upper)],
        "p_bootstrap_one_sided": pvalue,
        "bootstrap_seed": int(seed),
        "n_bootstrap": int(n_boot),
        "bootstrap_resampling_unit": "glass",
        "theilsen_slope": _float(theil.slope),
        "theilsen_adjusted_median": _float(np.median(y - theil.slope * x)),
        "sensitivity_to_adjustment_slope": wilcoxon_sensitivity(
            y, x, float(beta[1]), alternative=alternative, multipliers=multipliers
        ),
    }


def balanced_pairs(
    candidates,
    box_lengths,
    *,
    distance_tol=BALANCED_DISTANCE_TOL,
    min_separation=MIN_EDIT_SEPARATION,
):
    """Per glass, the largest positive score gap over distance-balanced plane pairs.

    Both members are already scored candidate planes, they sit at the same
    distance from the incumbent band to within ``distance_tol``, and their edit
    sites are at least ``min_separation`` apart in the periodic box.
    """
    if not isinstance(candidates, pd.DataFrame):
        raise ValueError("candidates must be a pandas DataFrame")
    required = (
        "glass",
        "plane_score",
        "dist_to_incumbent_band",
        "center_x",
        "center_y",
    )
    missing = [column for column in required if column not in candidates.columns]
    if missing:
        raise ValueError(f"candidates are missing required columns: {missing}")
    lengths = pd.Series(box_lengths).astype(float)
    if not lengths.index.is_unique:
        raise ValueError("box length index must be unique")
    rows = []
    for glass, group in candidates.groupby("glass", sort=False):
        if glass not in lengths.index:
            raise ValueError(f"no box length for glass {glass}")
        length = float(lengths.loc[glass])
        if not np.isfinite(length) or length <= 0.0:
            raise ValueError(f"box length for glass {glass} must be positive")
        score = _finite_array(group["plane_score"].to_numpy(), "plane_score")
        distance = _finite_array(
            group["dist_to_incumbent_band"].to_numpy(), "dist_to_incumbent_band"
        )
        x = _finite_array(group["center_x"].to_numpy(), "center_x")
        y = _finite_array(group["center_y"].to_numpy(), "center_y")
        balanced = np.abs(distance[:, None] - distance[None, :]) <= distance_tol
        dx = np.abs(x[:, None] - x[None, :])
        dy = np.abs(y[:, None] - y[None, :])
        dx = np.minimum(dx, length - dx)
        dy = np.minimum(dy, length - dy)
        separated = np.hypot(dx, dy) >= min_separation
        gaps = score[:, None] - score[None, :]
        admissible = balanced & separated & (gaps > 0.0)
        best = _float(gaps[admissible].max()) if admissible.any() else np.nan
        rows.append(
            {"glass": glass, "gap": best, "exists": bool(np.isfinite(best))}
        )
    return pd.DataFrame(rows, columns=["glass", "gap", "exists"])


def balanced_pair_summary(pairs, high_minus_low_gap):
    """Retention of the current high minus low score gap by the balanced design."""
    if not isinstance(pairs, pd.DataFrame):
        raise ValueError("pairs must be a pandas DataFrame")
    for column in ("gap", "exists"):
        if column not in pairs.columns:
            raise ValueError(f"pairs must carry {column}")
    reference = float(high_minus_low_gap)
    if not np.isfinite(reference) or reference <= 0.0:
        raise ValueError("high minus low score gap must be positive and finite")
    retained = _float(pairs["gap"].median())
    fraction = _float(retained / reference)
    return {
        "construction": _BALANCED_CONSTRUCTION,
        "distance_tolerance": BALANCED_DISTANCE_TOL,
        "min_edit_separation": MIN_EDIT_SEPARATION,
        "n_glasses": int(len(pairs)),
        "exists_out_of_n_glasses": int(pairs["exists"].sum()),
        "median_score_gap_retained": retained,
        "current_high_minus_low_score_gap": reference,
        "fraction_of_the_current_high_low_gap_retained": fraction,
        "supersedes": (
            f"the retained fraction is {fraction:.10f}; {SUPERSESSION_STATEMENT}"
        ),
    }


def c11_diagnostics(high, low, displaced, displaced_lookup):
    """What the displaced arm matches and what it does not.

    Where the treatment plane is in the incumbent family the half-period shift
    forces ``dist(displaced) = period_ref / 2 - dist(high)`` exactly, so the arm
    is distance anti-matched by construction rather than distance matched.
    """
    lookup = displaced_lookup
    if isinstance(lookup, pd.DataFrame) and "glass" in lookup.columns:
        lookup = lookup.set_index("glass")
    identity = (
        high["dist_to_incumbent_band"].astype(float)
        + displaced["dist_to_incumbent_band"].reindex(high.index).astype(float)
        - high["band_period_ref"].astype(float) / 2.0
    )
    is_reference = high["target_is_reference_family"].astype(bool).to_numpy()
    deviation = identity.abs().to_numpy(dtype=float)
    ranks = lookup["disp_plane_rank"].astype(float)
    displaced_scores = lookup["disp_plane_score"].astype(float).reindex(high.index)
    gap = high["plane_score_source_plane"].astype(float) - displaced_scores
    return {
        "n_glasses": int(len(high)),
        "half_period_identity": {
            "identity": "dist(displaced) = period_ref / 2 - dist(high), exactly",
            "n_glasses": int(len(high)),
            "n_incumbent_family": int(is_reference.sum()),
            "max_abs_deviation_incumbent_family": (
                _float(deviation[is_reference].max()) if is_reference.any() else 0.0
            ),
            "n_other_family": int((~is_reference).sum()),
            "max_abs_deviation_other_family": (
                _float(deviation[~is_reference].max())
                if (~is_reference).any()
                else 0.0
            ),
        },
        "displaced_is_a_weak_treatment": {
            "displaced_plane_rank_min": _float(ranks.min()),
            "displaced_plane_rank_median": _float(ranks.median()),
            "displaced_plane_rank_max": _float(ranks.max()),
            "mean_plane_score_high": _float(
                high["plane_score_source_plane"].astype(float).mean()
            ),
            "mean_plane_score_low": _float(
                low["plane_score_source_plane"].astype(float).mean()
            ),
            "mean_plane_score_displaced": _float(displaced_scores.mean()),
            "median_score_gap_high_minus_displaced": _float(gap.median()),
        },
        "displaced_is_distance_matched": False,
        "statement": C11_CAVEAT,
    }
