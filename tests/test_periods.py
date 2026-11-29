import datetime as dt

import pandas as pd
import pytest

from energy_usage.periods import Period


def test_parse() -> None:
    period = Period.parse("Nov", "2024-11-01:2024-11-30")
    assert period == Period("Nov", dt.date(2024, 11, 1), dt.date(2024, 11, 30))


@pytest.mark.parametrize("spec", ["2024-11-01", "2024-11-30:2024-11-01"])
def test_parse_rejects_bad_specs(spec: str) -> None:
    with pytest.raises(ValueError):
        Period.parse("x", spec)


def test_heating_season_is_october_to_april() -> None:
    season = Period.heating_season(2024)
    assert (season.label, season.start, season.end) == (
        "24/25", dt.date(2024, 10, 1), dt.date(2025, 4, 30))


def test_mask_is_inclusive() -> None:
    dates = pd.DatetimeIndex(["2024-10-31", "2024-11-01", "2024-11-30", "2024-12-01"])
    mask = Period.parse("Nov", "2024-11-01:2024-11-30").mask(dates)
    assert mask.tolist() == [False, True, True, False]
