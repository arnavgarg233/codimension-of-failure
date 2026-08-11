import numpy as _np
import pandas as _pd
from scipy import stats as _stats

__all__ = [
    "align_parity_offset",
    "material_frame",
    "parity_sign_calibration",
    "positive_control_rows",
    "summarize_parity_metrics",
]


def _as_finite(value, label):
    array = _np.asarray(value, dtype=float)
    if not _np.isfinite(array).all():
        raise ValueError(f"{label} must be finite")
    return array


def _return_scalar(array):
    return float(array) if _np.ndim(array) == 0 else array


def align_parity_offset(frame_period, u_int, m):
    frame_period = _as_finite(frame_period, "frame_period")
    u_int = _as_finite(u_int, "u_int")
    m = _as_finite(m, "m")
    try:
        frame_period, u_int, m = _np.broadcast_arrays(frame_period, u_int, m)
    except ValueError as exc:
        raise ValueError("frame_period, u_int, and m must be broadcast-compatible") from exc
    if _np.any(frame_period <= 0.0):
        raise ValueError("frame_period must be positive")
    if _np.any(m <= 0.0):
        raise ValueError("m must be positive")
    aligned = ((frame_period - u_int) % frame_period) / m
    return _return_scalar(aligned)


def material_frame(
    frame_normal_x,
    frame_normal_y,
    frame_period,
    u_int,
    gamma,
):
    nx = _as_finite(frame_normal_x, "frame_normal_x")
    ny = _as_finite(frame_normal_y, "frame_normal_y")
    period = _as_finite(frame_period, "frame_period")
    offset = _as_finite(u_int, "u_int")
    shear = _as_finite(gamma, "gamma")
    try:
        nx, ny, period, offset, shear = _np.broadcast_arrays(
            nx, ny, period, offset, shear
        )
    except ValueError as exc:
        raise ValueError("material-frame inputs must be broadcast-compatible") from exc
    if not _np.allclose(_np.hypot(nx, ny), 1.0, rtol=0.0, atol=1.0e-12):
        raise ValueError("frame normal must be unit length")

    material_x = nx
    material_y = ny + shear * nx
    scale = _np.hypot(material_x, material_y)
    if _np.any(scale <= 0.0) or not _np.isfinite(scale).all():
        raise ValueError("material normal must be finite and nonzero")
    normal_x = material_x / scale
    normal_y = material_y / scale

    tangent_x = -ny
    tangent_y = nx
    slide_raw_x = tangent_x - shear * tangent_y
    slide_raw_y = tangent_y
    slide_scale = _np.hypot(slide_raw_x, slide_raw_y)
    if _np.any(slide_scale <= 0.0) or not _np.isfinite(slide_scale).all():
        raise ValueError("material slide must be finite and nonzero")

    result = {
        "material_scale": scale,
        "normal_x": normal_x,
        "normal_y": normal_y,
        "period": period / scale,
        "offset": align_parity_offset(period, offset, scale),
        "slide_x": slide_raw_x / slide_scale,
        "slide_y": slide_raw_y / slide_scale,
    }
    return {key: _return_scalar(value) for key, value in result.items()}


def _periodic_delta(a, b, period):
    return (a - b + 0.5 * period) % period - 0.5 * period


def _periodic_error(a, b, period):
    return _np.abs(_periodic_delta(a, b, period))


def parity_sign_calibration(runs, *, tolerance=1.0e-12):
    required = {"arm", "family", "frame_period", "frame_offset", "u_int"}
    missing = sorted(required - set(runs.columns))
    if missing:
        raise ValueError(f"parity calibration missing columns {missing}")
    if not _np.isfinite(float(tolerance)) or float(tolerance) < 0.0:
        raise ValueError("tolerance must be finite and nonnegative")

    calibration = runs.loc[
        (runs["arm"].astype(str) == "forward")
        & (runs["family"].astype(str) == "(0,1)")
    ]
    if len(calibration) != 24:
        raise ValueError("parity calibration must contain exactly 24 forward (0,1) rows")
    period = calibration["frame_period"].to_numpy(dtype=float)
    observed = calibration["frame_offset"].to_numpy(dtype=float)
    u_int = calibration["u_int"].to_numpy(dtype=float)
    if not (_np.isfinite(period).all() and _np.isfinite(observed).all() and _np.isfinite(u_int).all()):
        raise ValueError("parity calibration coordinates must be finite")

    corrected = _np.asarray(align_parity_offset(period, u_int, 1.0), dtype=float)
    residual = _periodic_delta(corrected, observed, period)
    unflipped = u_int % period
    unflipped_residual = _periodic_delta(unflipped, observed, period)
    maximum = float(_np.max(_np.abs(residual)))
    unflipped_maximum = float(_np.max(_np.abs(unflipped_residual)))
    passed = bool(maximum <= float(tolerance))
    unflipped_passed = bool(unflipped_maximum <= float(tolerance))
    if not passed:
        raise ValueError(
            f"sign-corrected calibration residual {maximum} exceeds {tolerance}"
        )
    if unflipped_passed:
        raise ValueError("unflipped calibration unexpectedly passed")
    return {
        "count": 24,
        "max_abs_residual": maximum,
        "passed": True,
        "tolerance": float(tolerance),
        "unflipped_max_abs_residual": unflipped_maximum,
        "unflipped_passed": False,
        "identity_scope": "forward (0,1) calibration rows only",
    }


def _constant_parent_rows(outcomes):
    columns = [
        "parent_index",
        "parent_seed",
        "band_normal_ref_x",
        "band_normal_ref_y",
        "band_period_ref",
        "band_offset_ref",
    ]
    missing = sorted({"parent_id", *columns} - set(outcomes.columns))
    if missing:
        raise ValueError(f"scaleup outcomes missing columns {missing}")
    if outcomes.empty:
        raise ValueError("scaleup outcomes must not be empty")
    grouped = outcomes.groupby("parent_id", sort=False, dropna=False)
    for column in columns:
        if not grouped[column].nunique(dropna=False).eq(1).all():
            raise ValueError(f"scaleup outcome {column} must be constant per parent")
    return grouped.first().reset_index()


def positive_control_rows(outcomes, scores, *, condition, capture_tolerance=1.5):
    if not isinstance(condition, str) or not condition:
        raise ValueError("condition must be a non-empty string")
    if not _np.isfinite(float(capture_tolerance)) or float(capture_tolerance) < 0.0:
        raise ValueError("capture_tolerance must be finite and nonnegative")
    required_scores = {
        "parent_id",
        "parent_index",
        "family",
        "is_reference_family",
        "normal_x",
        "normal_y",
        "period",
        "offset_index",
        "offset",
        "plane_score",
        "softness_field",
    }
    missing = sorted(required_scores - set(scores.columns))
    if missing:
        raise ValueError(f"scaleup scores missing columns {missing}")
    if scores.empty:
        raise ValueError("scaleup scores must not be empty")

    parents = _constant_parent_rows(outcomes).set_index("parent_id", drop=False)
    reference = scores.loc[scores["is_reference_family"].astype(bool)].copy()
    if set(reference["parent_id"].astype(str)) != set(parents.index.astype(str)):
        raise ValueError("scaleup score and outcome parent cohorts differ")
    if set(scores["parent_id"].astype(str)) != set(parents.index.astype(str)):
        raise ValueError("scaleup score and outcome parent cohorts differ")

    rows = []
    for parent_id, group in reference.groupby("parent_id", sort=False):
        group = group.sort_values("offset_index", kind="mergesort")
        if len(group) < 2 or group["offset_index"].duplicated().any():
            raise ValueError("reference-family score grid must have distinct offsets")
        if group["family"].astype(str).nunique() != 1:
            raise ValueError("reference-family score labels must be constant")
        fields = group["softness_field"].astype(str).unique()
        if len(fields) != 1:
            raise ValueError("score field must be constant per parent")
        numeric = group[["normal_x", "normal_y", "period", "offset", "plane_score"]]
        if not _np.isfinite(numeric.to_numpy(dtype=float)).all():
            raise ValueError("scaleup reference scores must be finite")
        for column in ("normal_x", "normal_y", "period"):
            if group[column].nunique(dropna=False) != 1:
                raise ValueError(f"reference-family {column} must be constant per parent")

        outcome = parents.loc[parent_id]
        period = float(group["period"].iloc[0])
        if period <= 0.0:
            raise ValueError("scaleup score period must be positive")
        if not _np.isclose(
            period,
            float(outcome["band_period_ref"]),
            rtol=0.0,
            atol=1.0e-12,
        ):
            raise ValueError("scaleup score and outcome periods differ")
        for score_column, outcome_column in (
            ("normal_x", "band_normal_ref_x"),
            ("normal_y", "band_normal_ref_y"),
        ):
            if not _np.isclose(
                float(group[score_column].iloc[0]),
                float(outcome[outcome_column]),
                rtol=0.0,
                atol=1.0e-12,
            ):
                raise ValueError("scaleup score and outcome normals differ")

        offsets = group["offset"].to_numpy(dtype=float)
        values = group["plane_score"].to_numpy(dtype=float)
        band_offset = float(outcome["band_offset_ref"]) % period
        true_index = int(_np.argmin(_periodic_error(offsets, band_offset, period)))
        best_index = int(_np.argmax(values))
        percentile = float(_np.count_nonzero(values > values[true_index])) / float(
            len(values) - 1
        )
        error = float(_periodic_error(offsets[best_index], band_offset, period))
        rows.append(
            {
                "dataset": "scaleup",
                "condition": condition,
                "parent_id": str(parent_id),
                "parent_index": int(outcome["parent_index"]),
                "parent_seed": int(outcome["parent_seed"]),
                "arm": "reference_band",
                "score_field": str(fields[0]),
                "frame_normal_x": float(outcome["band_normal_ref_x"]),
                "frame_normal_y": float(outcome["band_normal_ref_y"]),
                "material_normal_x": float(group["normal_x"].iloc[0]),
                "material_normal_y": float(group["normal_y"].iloc[0]),
                "material_scale": 1.0,
                "frame_period": period,
                "material_period": period,
                "source_band_coordinate": float(outcome["band_offset_ref"]),
                "aligned_band_offset": band_offset,
                "alignment_applied": False,
                "soft10_percentile": percentile,
                "soft10_error": error,
                "soft10_capture": bool(error <= float(capture_tolerance)),
                "capacity_percentile": _np.nan,
                "capacity_error": _np.nan,
                "capacity_capture": _pd.NA,
                "capacity_soft10_landscape_rho": _np.nan,
            }
        )
    return _pd.DataFrame(rows)


def _bootstrap_mean(values, *, n_resamples=20000, seed=882):
    values = _np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size == 0 or not _np.isfinite(values).all():
        raise ValueError("bootstrap values must be a finite non-empty vector")
    generator = _np.random.default_rng(seed)
    estimates = values[
        generator.integers(0, values.size, size=(n_resamples, values.size))
    ].mean(axis=1)
    low, high = _np.quantile(estimates, [0.025, 0.975])
    return float(values.mean()), float(low), float(high)


def _wilcoxon(values, *, minimum=5):
    values = _np.asarray(values, dtype=float)
    values = values[_np.isfinite(values)]
    if values.size < minimum:
        return float("nan")
    return float(_stats.wilcoxon(values).pvalue)


def _restore_rank_percentiles(values):
    values = _np.asarray(values, dtype=float)
    ranks = _np.rint(31.0 * values)
    restored = ranks / 31.0
    if _np.max(_np.abs(values - restored)) <= 1.0e-14:
        return restored
    return values


def summarize_parity_metrics(rows, *, repeat_max_abs_du):
    required = {
        "glass",
        "arm",
        "pct_cap",
        "pct_soft10",
        "err_min_cap",
        "err_soft10",
        "cap_capture",
        "soft10_capture",
        "rho_cap_soft10_landscape",
    }
    missing = sorted(required - set(rows.columns))
    if missing:
        raise ValueError(f"parity metric rows missing columns {missing}")
    if rows.empty:
        raise ValueError("parity metric rows must not be empty")
    if set(rows["arm"].astype(str)) != {"forward", "reverse"}:
        raise ValueError("parity metric rows must contain forward and reverse arms")
    if not rows.groupby(["glass", "arm"], sort=False).size().eq(1).all():
        raise ValueError("parity metric rows must contain one row per glass and arm")
    numeric = rows[
        [
            "pct_cap",
            "pct_soft10",
            "err_min_cap",
            "err_soft10",
            "rho_cap_soft10_landscape",
        ]
    ].to_numpy(dtype=float)
    if not _np.isfinite(numeric).all():
        raise ValueError("parity metrics must be finite")
    if not _np.isfinite(float(repeat_max_abs_du)) or float(repeat_max_abs_du) < 0.0:
        raise ValueError("repeat_max_abs_du must be finite and nonnegative")
    rows = rows.copy()
    for column in ("pct_cap", "pct_soft10"):
        rows[column] = _restore_rank_percentiles(rows[column].to_numpy(dtype=float))

    output = {
        "n_draws": int(len(rows)),
        "n_glasses": int(rows["glass"].nunique()),
        "arms": {
            str(key): int(value)
            for key, value in rows["arm"].value_counts().items()
        },
        "validations": {
            "repeat_max_abs_du": float(repeat_max_abs_du),
            "excluded": [],
        },
    }
    for name, column in (("capacity", "pct_cap"), ("soft10", "pct_soft10")):
        for scope, block in (
            ("all", rows),
            ("forward", rows.loc[rows["arm"] == "forward"]),
            ("reverse", rows.loc[rows["arm"] == "reverse"]),
        ):
            values = block[column].to_numpy(dtype=float)
            mean, low, high = _bootstrap_mean(values)
            pvalue = _wilcoxon(values - 0.5, minimum=10)
            output[f"pct_{name}_{scope}"] = {
                "mean": mean,
                "ci": [low, high],
                "wilcoxon_p": pvalue,
            }

    percentile_difference = (
        rows["pct_cap"].to_numpy(dtype=float)
        - rows["pct_soft10"].to_numpy(dtype=float)
    )
    mean, low, high = _bootstrap_mean(percentile_difference)
    nonzero = percentile_difference[percentile_difference != 0.0]
    output["paired_pct_cap_minus_soft10"] = {
        "mean": mean,
        "ci": [low, high],
        "wilcoxon_p": _wilcoxon(nonzero),
    }
    for column in ("err_min_cap", "err_soft10"):
        mean, low, high = _bootstrap_mean(rows[column].to_numpy(dtype=float))
        output[f"mean_{column}"] = {"mean": mean, "ci": [low, high]}
    error_difference = (
        rows["err_min_cap"].to_numpy(dtype=float)
        - rows["err_soft10"].to_numpy(dtype=float)
    )
    mean, low, high = _bootstrap_mean(error_difference)
    ranked_error_difference = _np.round(error_difference, decimals=14)
    output["paired_err_cap_minus_soft10"] = {
        "mean": mean,
        "ci": [low, high],
        "wilcoxon_p": _wilcoxon(
            ranked_error_difference[ranked_error_difference != 0.0]
        ),
    }
    output["capture"] = {
        "capacity": float(rows["cap_capture"].astype(bool).mean()),
        "soft10": float(rows["soft10_capture"].astype(bool).mean()),
    }
    rho = rows["rho_cap_soft10_landscape"].to_numpy(dtype=float)
    output["landscape_rho_cap_soft10"] = {
        "mean": float(rho.mean()),
        "median": float(_np.median(rho)),
    }
    per_glass = rows.groupby("glass", sort=True).agg(
        pct_cap=("pct_cap", "mean"), pct_soft10=("pct_soft10", "mean")
    )
    capacity = _bootstrap_mean(per_glass["pct_cap"].to_numpy(dtype=float))
    soft10 = _bootstrap_mean(per_glass["pct_soft10"].to_numpy(dtype=float))
    output["per_glass_mean_pct"] = {
        "capacity": list(capacity),
        "soft10": list(soft10),
        "capacity_wilcoxon": _wilcoxon(
            per_glass["pct_cap"].to_numpy(dtype=float) - 0.5
        ),
        "soft10_wilcoxon": _wilcoxon(
            per_glass["pct_soft10"].to_numpy(dtype=float) - 0.5
        ),
    }
    return output
