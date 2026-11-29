"""Daily weather features derived from hourly observations.

The key feature is heating degree-hours (HDH): summing ``max(0, base - T)``
over each hour captures the intra-day temperature shape, unlike a daily mean.
"""

from __future__ import annotations

import pandas as pd

from energy_usage._index import time_index
from energy_usage.weather import SOLAR, TEMPERATURE, WIND

DEFAULT_BASE_TEMPERATURE_C = 15.5

HDH = "hdh"
HDH_PREV = "hdh_prev"
T_MIN = "t_min"
T_MEAN = "t_mean"
WIND_MEAN = "wind_mean"
SOLAR_KWH = "solar_kwh_m2"
IS_WEEKEND = "is_weekend"


def degree_hours(temperatures: pd.Series, base: float = DEFAULT_BASE_TEMPERATURE_C) -> pd.Series:
    """Per-hour heating degree-hours: how far each hour is below ``base``."""
    return (base - temperatures).clip(lower=0.0)


def daily_features(
    hourly: pd.DataFrame, base: float = DEFAULT_BASE_TEMPERATURE_C
) -> pd.DataFrame:
    """Aggregate hourly weather into one row per local calendar day."""
    days = time_index(hourly).date
    by_day = hourly.groupby(days)
    frame = pd.DataFrame(
        {
            HDH: degree_hours(hourly[TEMPERATURE], base).groupby(days).sum(),
            T_MIN: by_day[TEMPERATURE].min(),
            T_MEAN: by_day[TEMPERATURE].mean(),
            WIND_MEAN: by_day[WIND].mean(),
            SOLAR_KWH: by_day[SOLAR].sum() / 1000.0,
        }
    )
    frame.index = pd.DatetimeIndex(frame.index, name="date")
    frame[HDH_PREV] = frame[HDH].shift(1)
    frame[IS_WEEKEND] = frame.index.day_of_week >= 5
    return frame


def daily_temperature_profiles(hourly: pd.DataFrame) -> pd.DataFrame:
    """Matrix of local dates x hour-of-day (0..23) temperatures.

    DST days have 23 or 25 hours; duplicates are averaged and gaps interpolated.
    """
    temps = hourly[TEMPERATURE]
    index = time_index(temps)
    table = temps.groupby([index.date, index.hour]).mean().unstack()
    table = table.reindex(columns=range(24)).interpolate(axis=1, limit_direction="both")
    table.index = pd.DatetimeIndex(table.index, name="date")
    return table
