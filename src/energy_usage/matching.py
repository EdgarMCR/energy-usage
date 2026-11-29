"""Match each comparison day to baseline days with the most similar hourly temperatures."""

from __future__ import annotations

import numpy as np
import pandas as pd

from energy_usage._index import time_index

BASELINE_DATE = "baseline_date"
COMPARISON_DATE = "comparison_date"
DISTANCE = "rms_distance_c"


def match_days(
    baseline_profiles: pd.DataFrame,
    comparison_profiles: pd.DataFrame,
    *,
    k: int = 3,
    same_day_type: bool = True,
) -> pd.DataFrame:
    """For each comparison day, the ``k`` nearest baseline days by RMS hourly-temperature gap.

    Returns a long frame with one row per (comparison day, matched baseline day).
    """
    rows = [
        _nearest(date, profile, _candidates(baseline_profiles, date, same_day_type), k)
        for date, profile in zip(
            time_index(comparison_profiles), comparison_profiles.to_numpy(dtype=float), strict=True
        )
    ]
    columns = [COMPARISON_DATE, BASELINE_DATE, DISTANCE]
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=columns)


def summarise_matches(matches: pd.DataFrame, daily_gas: pd.Series) -> pd.DataFrame:
    """Per comparison day: actual gas vs. mean gas of its matched baseline days."""
    with_gas = matches.assign(baseline_kwh=daily_gas.reindex(matches[BASELINE_DATE]).to_numpy())
    summary = with_gas.groupby(COMPARISON_DATE).agg(
        matched_baseline_kwh=("baseline_kwh", "mean"),
        mean_distance_c=(DISTANCE, "mean"),
    )
    summary["comparison_kwh"] = daily_gas.reindex(summary.index).to_numpy()
    summary["matched_days"] = matches.groupby(COMPARISON_DATE)[BASELINE_DATE].agg(_join_dates)
    summary["difference_kwh"] = summary["comparison_kwh"] - summary["matched_baseline_kwh"]
    return summary.dropna()


def closest_match(matches: pd.DataFrame, comparison_date: pd.Timestamp) -> pd.Timestamp:
    """The single most similar baseline day for ``comparison_date``."""
    rows = matches[matches[COMPARISON_DATE] == comparison_date]
    return pd.Timestamp(rows.sort_values(DISTANCE)[BASELINE_DATE].iloc[0])


def _join_dates(dates: pd.Series) -> str:
    return ", ".join(f"{pd.Timestamp(d):%a %d %b %Y}" for d in dates)


def _candidates(baseline: pd.DataFrame, date: pd.Timestamp, same_day_type: bool) -> pd.DataFrame:
    if not same_day_type:
        return baseline
    is_weekend = date.day_of_week >= 5
    mask = (time_index(baseline).day_of_week >= 5) == is_weekend
    return baseline.iloc[np.flatnonzero(mask)]


def _nearest(date: pd.Timestamp, profile: np.ndarray, pool: pd.DataFrame, k: int) -> pd.DataFrame:
    gaps = pool.to_numpy(dtype=float) - profile
    distances = pd.Series(np.sqrt(np.mean(gaps**2, axis=1)), index=pool.index)
    best = distances.nsmallest(k)
    return pd.DataFrame({COMPARISON_DATE: date, BASELINE_DATE: best.index, DISTANCE: best.values})
