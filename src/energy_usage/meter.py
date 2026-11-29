"""Loading and aggregating smart-meter readings (Octopus Energy CSV export)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from energy_usage import LOCAL_TZ
from energy_usage._index import time_index

_CONSUMPTION_COL = "Consumption (kwh)"
_START_COL = "Start"


def load_consumption(path: Path) -> pd.Series:
    """Read an Octopus CSV into a kWh series indexed by local interval start."""
    frame = pd.read_csv(path, skipinitialspace=True)
    frame.columns = [c.strip() for c in frame.columns]
    return parse_consumption(frame)


def parse_consumption(frame: pd.DataFrame) -> pd.Series:
    """Convert a raw export frame into a sorted, de-duplicated kWh series."""
    index = pd.to_datetime(frame[_START_COL], utc=True).dt.tz_convert(LOCAL_TZ)
    series = pd.Series(frame[_CONSUMPTION_COL].astype(float).to_numpy(), index=index, name="kwh")
    series = series[~series.index.duplicated(keep="first")]
    return series.sort_index()


def daily_totals(readings: pd.Series) -> pd.Series:
    """Sum readings per local calendar day, dropping days with missing intervals."""
    grouped = readings.groupby(time_index(readings).date)
    totals = grouped.sum()
    counts = grouped.count()
    expected = _expected_intervals(pd.Index(totals.index), readings)
    totals = totals[counts.to_numpy() >= expected.to_numpy()]
    totals.index = pd.DatetimeIndex(totals.index, name="date")
    return totals.rename("gas_kwh")


def mean_daily_profile(readings: pd.Series) -> pd.Series:
    """Average consumption per time-of-day slot (e.g. 00:00, 00:30, ...)."""
    slots = time_index(readings).strftime("%H:%M")
    return readings.groupby(slots).mean().rename("kwh")


def _expected_intervals(dates: pd.Index, readings: pd.Series) -> pd.Series:
    """Number of meter intervals each local day should have (handles DST days)."""
    step = pd.Series(readings.index).diff().median()
    starts = pd.DatetimeIndex(dates).tz_localize(LOCAL_TZ)
    ends = pd.DatetimeIndex(dates + pd.Timedelta(days=1)).tz_localize(LOCAL_TZ)
    lengths = ends - starts
    return pd.Series((lengths / step).astype(int), index=dates)
