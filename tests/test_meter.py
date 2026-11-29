from pathlib import Path

import pandas as pd

from energy_usage.meter import daily_totals, load_consumption, mean_daily_profile

HEADER = ("Consumption (kwh), Estimated Cost Inc. Tax (p) if applicable, "
          "Standing Charge Inc. Tax (p) if applicable, Start, End\n")


def _write_csv(path: Path, start: str, periods: int, kwh: float = 0.5) -> Path:
    starts = pd.date_range(start, periods=periods, freq="30min", tz="Europe/London")
    lines = [f"{kwh}, 1.0, 0.6, {s.isoformat()}, {(s + pd.Timedelta('30min')).isoformat()}\n"
             for s in starts]
    path.write_text(HEADER + "".join(lines))
    return path


def test_load_consumption_parses_local_times(tmp_path: Path) -> None:
    series = load_consumption(_write_csv(tmp_path / "g.csv", "2024-11-01", 4))
    assert series.tolist() == [0.5] * 4
    assert str(series.index.tz) == "Europe/London"
    assert series.index[0] == pd.Timestamp("2024-11-01", tz="Europe/London")


def test_daily_totals_drops_incomplete_days(tmp_path: Path) -> None:
    series = load_consumption(_write_csv(tmp_path / "g.csv", "2024-11-01", 48 + 10))
    totals = daily_totals(series)
    assert totals.index.tolist() == [pd.Timestamp("2024-11-01")]
    assert totals.iloc[0] == 24.0


def test_daily_totals_handles_dst_day(tmp_path: Path) -> None:
    # 2024-10-27 is 25 hours long in the UK: 50 half-hours.
    series = load_consumption(_write_csv(tmp_path / "g.csv", "2024-10-27", 50, kwh=1.0))
    assert daily_totals(series).tolist() == [50.0]


def test_duplicate_intervals_are_removed(tmp_path: Path) -> None:
    path = _write_csv(tmp_path / "g.csv", "2024-11-01", 2)
    path.write_text(path.read_text() + path.read_text().splitlines(keepends=True)[1])
    assert len(load_consumption(path)) == 2


def test_mean_daily_profile_groups_by_slot(tmp_path: Path) -> None:
    series = load_consumption(_write_csv(tmp_path / "g.csv", "2024-11-01", 96))
    profile = mean_daily_profile(series)
    assert len(profile) == 48
    assert profile.index[1] == "00:30"
