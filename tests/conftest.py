from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from energy_usage import LOCAL_TZ
from energy_usage.weather import SOLAR, TEMPERATURE, WIND, Location


def make_hourly_weather(start: str, end: str, seed: int = 0) -> pd.DataFrame:
    """Synthetic hourly weather with a diurnal cycle and day-to-day variation."""
    index = pd.date_range(start, end, freq="h", tz=LOCAL_TZ, inclusive="left", name="time")
    rng = np.random.default_rng(seed)
    n_days = len(index) // 24 + 2
    daily_offset = np.repeat(rng.normal(0, 4, n_days), 24)[: len(index)]
    diurnal = 3 * np.sin((index.hour.to_numpy() - 9) / 24 * 2 * np.pi)
    return pd.DataFrame(
        {
            TEMPERATURE: 7 + diurnal + daily_offset,
            WIND: np.full(len(index), 10.0),
            SOLAR: np.clip(diurnal * 50, 0, None),
        },
        index=index,
    )


def make_gas(hourly: pd.DataFrame, k: float, baseload: float, base: float = 15.5) -> pd.Series:
    """Half-hourly gas consistent with ``baseload + k * HDH`` per day."""
    hdh = (base - hourly[TEMPERATURE]).clip(lower=0)
    per_hour = hdh * k + baseload / 24
    half_hourly = per_hour.resample("30min").ffill() / 2
    last = half_hourly.index[-1] + pd.Timedelta("30min")
    return pd.concat([half_hourly, pd.Series([per_hour.iloc[-1] / 2], index=[last])]).rename("kwh")


class FakeWeather:
    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame = frame
        self.calls: list[tuple[Location, dt.date, dt.date]] = []

    def hourly(self, location: Location, start: dt.date, end: dt.date) -> pd.DataFrame:
        self.calls.append((location, start, end))
        return self.frame


@pytest.fixture
def two_winters() -> tuple[pd.DataFrame, pd.Series]:
    """Baseline Nov 2024 with k=1.0, comparison Nov 2026 with k=0.6; same baseload."""
    w1 = make_hourly_weather("2024-10-31", "2024-12-01", seed=1)
    w2 = make_hourly_weather("2026-10-31", "2026-12-01", seed=2)
    gas = pd.concat([make_gas(w1, 1.0, 10.0), make_gas(w2, 0.6, 10.0)])
    return pd.concat([w1, w2]), gas
