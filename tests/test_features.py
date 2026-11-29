import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from energy_usage.features import (
    HDH,
    HDH_PREV,
    IS_WEEKEND,
    T_MIN,
    daily_features,
    daily_temperature_profiles,
    degree_hours,
)
from energy_usage.weather import TEMPERATURE
from tests.conftest import make_hourly_weather

temps = st.lists(st.floats(-30, 40, allow_nan=False), min_size=1, max_size=48)


@given(temps)
def test_degree_hours_non_negative(values: list[float]) -> None:
    assert (degree_hours(pd.Series(values)) >= 0).all()


@given(temps, st.floats(0, 10))
def test_degree_hours_decrease_when_warmer(values: list[float], delta: float) -> None:
    series = pd.Series(values)
    assert (degree_hours(series + delta) <= degree_hours(series) + 1e-9).all()


def test_intraday_shape_matters_not_just_mean() -> None:
    # Same daily mean (15.5 °C) but a cold night yields degree-hours; a flat day yields none.
    flat = pd.Series([15.5] * 24)
    swinging = pd.Series([10.5] * 12 + [20.5] * 12)
    assert degree_hours(flat).sum() == 0
    assert degree_hours(swinging).sum() == 60


def test_daily_features_columns_and_values() -> None:
    hourly = make_hourly_weather("2024-11-01", "2024-11-04")
    daily = daily_features(hourly)
    assert len(daily) == 3
    first_day = hourly[TEMPERATURE].iloc[:24]
    assert daily[HDH].iloc[0] == pytest.approx(degree_hours(first_day).sum())
    assert daily[T_MIN].iloc[0] == first_day.min()
    assert daily[HDH_PREV].iloc[1] == daily[HDH].iloc[0]
    assert daily[IS_WEEKEND].tolist() == [False, True, True]  # Fri, Sat, Sun


def test_profiles_have_24_hours_on_dst_days() -> None:
    hourly = make_hourly_weather("2024-10-26", "2024-10-29")  # includes 25h day
    profiles = daily_temperature_profiles(hourly)
    assert list(profiles.columns) == list(range(24))
    assert not profiles.isna().any().any()
