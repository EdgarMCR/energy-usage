import pandas as pd
import pytest

from energy_usage.matching import BASELINE_DATE, closest_match, match_days, summarise_matches


def _profiles(dates: list[str], levels: list[float]) -> pd.DataFrame:
    return pd.DataFrame([[lvl] * 24 for lvl in levels], index=pd.DatetimeIndex(dates),
                        columns=range(24))


# 2024-11-04 Mon, 05 Tue, 09 Sat; 2026-11-02 Mon, 07 Sat
BASELINE = _profiles(["2024-11-04", "2024-11-05", "2024-11-09"], [0.0, 10.0, 1.0])


def test_matches_nearest_profile() -> None:
    comparison = _profiles(["2026-11-02"], [9.0])
    matches = match_days(BASELINE, comparison, k=1)
    assert matches[BASELINE_DATE].tolist() == [pd.Timestamp("2024-11-05")]


def test_respects_day_type() -> None:
    comparison = _profiles(["2026-11-07"], [0.0])  # Saturday: only 2024-11-09 eligible
    matches = match_days(BASELINE, comparison, k=1)
    assert matches[BASELINE_DATE].tolist() == [pd.Timestamp("2024-11-09")]
    anyday = match_days(BASELINE, comparison, k=1, same_day_type=False)
    assert anyday[BASELINE_DATE].tolist() == [pd.Timestamp("2024-11-04")]


def test_summarise_matches() -> None:
    comparison = _profiles(["2026-11-02"], [5.0])
    matches = match_days(BASELINE, comparison, k=2)
    gas = pd.Series({pd.Timestamp("2024-11-04"): 40.0, pd.Timestamp("2024-11-05"): 20.0,
                     pd.Timestamp("2026-11-02"): 18.0})
    summary = summarise_matches(matches, gas)
    row = summary.iloc[0]
    assert row["matched_baseline_kwh"] == pytest.approx(30.0)
    assert row["difference_kwh"] == pytest.approx(-12.0)
    assert row["mean_distance_c"] == pytest.approx(5.0)
    assert row["matched_days"] == "Mon 04 Nov 2024, Tue 05 Nov 2024"


def test_closest_match() -> None:
    matches = match_days(BASELINE, _profiles(["2026-11-02"], [9.0]), k=2)
    assert closest_match(matches, pd.Timestamp("2026-11-02")) == pd.Timestamp("2024-11-05")
