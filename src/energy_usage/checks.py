"""Data-quality checks that flag when a comparison may be unreliable.

Each check is a pure function returning human-readable warnings (empty if fine).
"""

from __future__ import annotations

import pandas as pd

from energy_usage.analysis import ComparisonResult, PeriodData
from energy_usage.features import HDH

MIN_COVERAGE = 0.9
MAX_EXTRAPOLATED_SHARE = 0.1


def coverage_warning(data: PeriodData, min_coverage: float = MIN_COVERAGE) -> list[str]:
    """Warn when a period has meter+weather data for too few of its calendar days."""
    available, requested = len(data.daily), data.period.n_days
    if available >= min_coverage * requested:
        return []
    span = _span(data.daily.index)
    return [
        f"{data.period.label}: only {available} of {requested} requested days have complete "
        f"data ({span}). Results describe those days only."
    ]


def extrapolation_warning(
    baseline: PeriodData, comparison: PeriodData, max_share: float = MAX_EXTRAPOLATED_SHARE
) -> list[str]:
    """Warn when many comparison days are colder/milder than any baseline day.

    The baseline model is then predicting outside the conditions it was fitted on.
    """
    low, high = baseline.daily[HDH].min(), baseline.daily[HDH].max()
    outside = comparison.daily[HDH].lt(low) | comparison.daily[HDH].gt(high)
    if outside.mean() <= max_share:
        return []
    return [
        f"{int(outside.sum())} of {len(outside)} {comparison.period.label} days have weather "
        f"outside the {baseline.period.label} range ({low:.0f} to {high:.0f} degree-hours); "
        "the weather-normalised saving extrapolates for those days."
    ]


def all_warnings(result: ComparisonResult) -> list[str]:
    return [
        *coverage_warning(result.baseline),
        *coverage_warning(result.comparison),
        *extrapolation_warning(result.baseline, result.comparison),
    ]


def _span(index: pd.Index) -> str:
    if len(index) == 0:
        return "no data"
    dates = pd.DatetimeIndex(index)
    return f"{dates.min():%d %b %Y} to {dates.max():%d %b %Y}"
