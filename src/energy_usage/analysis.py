"""Pure orchestration of a before/after comparison.

``compare_periods`` is the single entry point used by the CLI (and any future
GUI): it takes already-loaded data and returns a ``ComparisonResult`` with no
I/O side effects.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import pandas as pd

from energy_usage import features, matching, meter
from energy_usage._index import time_index
from energy_usage.model import LinearModel, SavingEstimate, estimate_saving, fit_linear
from energy_usage.periods import Period

GAS = "gas_kwh"


@dataclass(frozen=True)
class AnalysisSettings:
    base_temperature_c: float = features.DEFAULT_BASE_TEMPERATURE_C
    model_features: Sequence[str] = (features.HDH,)
    matches_per_day: int = 3
    n_bootstrap: int = 2000


@dataclass(frozen=True)
class PeriodData:
    period: Period
    daily: pd.DataFrame  # one row per day: gas + weather features
    profiles: pd.DataFrame  # date x hour temperature matrix
    gas_profile: pd.Series  # mean kWh per half-hour slot
    model: LinearModel


@dataclass(frozen=True)
class ComparisonResult:
    baseline: PeriodData
    comparison: PeriodData
    saving: SavingEstimate
    matched_days: pd.DataFrame  # one row per comparison day
    matches: pd.DataFrame  # one row per (comparison day, baseline day) pair, closest first
    gas_readings: pd.Series  # half-hourly kWh, both periods
    hourly_weather: pd.DataFrame
    settings: AnalysisSettings = field(default_factory=AnalysisSettings)


def compare_periods(
    gas_readings: pd.Series,
    hourly_weather: pd.DataFrame,
    baseline: Period,
    comparison: Period,
    settings: AnalysisSettings | None = None,
) -> ComparisonResult:
    settings = settings or AnalysisSettings()
    daily = build_daily_table(gas_readings, hourly_weather, settings.base_temperature_c)
    profiles = features.daily_temperature_profiles(hourly_weather)
    before = _period_data(baseline, daily, profiles, gas_readings, settings)
    after = _period_data(comparison, daily, profiles, gas_readings, settings)
    saving = estimate_saving(
        before.daily, after.daily, GAS, settings.model_features, n_bootstrap=settings.n_bootstrap
    )
    matches = matching.match_days(before.profiles, after.profiles, k=settings.matches_per_day)
    summary = matching.summarise_matches(matches, daily[GAS])
    return ComparisonResult(
        before, after, saving, summary, matches, gas_readings, hourly_weather, settings
    )


def build_daily_table(
    gas_readings: pd.Series, hourly_weather: pd.DataFrame, base_temperature_c: float
) -> pd.DataFrame:
    """Join daily gas totals with daily weather features (complete days only)."""
    weather = features.daily_features(hourly_weather, base_temperature_c)
    gas = meter.daily_totals(gas_readings).rename(GAS)
    return weather.join(gas, how="inner")


def _period_data(
    period: Period,
    daily: pd.DataFrame,
    profiles: pd.DataFrame,
    gas_readings: pd.Series,
    settings: AnalysisSettings,
) -> PeriodData:
    period_daily = daily[period.mask(daily.index)]
    period_profiles = profiles.loc[profiles.index.isin(period_daily.index)]
    period_gas = gas_readings[period.mask(pd.Index(time_index(gas_readings).date)).to_numpy()]
    return PeriodData(
        period=period,
        daily=period_daily,
        profiles=period_profiles,
        gas_profile=meter.mean_daily_profile(period_gas),
        model=fit_linear(period_daily, GAS, settings.model_features),
    )
