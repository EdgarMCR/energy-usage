from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from energy_usage.analysis import AnalysisSettings, ComparisonResult, compare_periods
from energy_usage.annex import PANELS, day_slice, hours_of_day, plot_day_pair, write_annex
from energy_usage.periods import Period


@pytest.fixture
def result(two_winters: tuple[pd.DataFrame, pd.Series]) -> ComparisonResult:
    weather, gas = two_winters
    return compare_periods(gas, weather, Period.parse("Before", "2024-11-01:2024-11-30"),
                           Period.parse("After", "2026-11-01:2026-11-30"),
                           AnalysisSettings(n_bootstrap=10))


def test_day_slice_and_hours(result: ComparisonResult) -> None:
    day = day_slice(result.gas_readings, pd.Timestamp("2024-11-05"))
    assert len(day) == 48
    hours = hours_of_day(day)
    assert hours[0] == 0.0 and hours[1] == 0.5 and hours[-1] == 23.5


def test_plot_day_pair_draws_both_days_in_every_panel(result: ComparisonResult) -> None:
    fig, axes = plt.subplots(len(PANELS), 1)
    plot_day_pair(list(axes), result, pd.Timestamp("2026-11-02"), pd.Timestamp("2024-11-04"))
    assert all(len(ax.get_lines()) == 2 for ax in axes)
    plt.close(fig)


def test_write_annex_one_figure_per_comparison_day(
    result: ComparisonResult, tmp_path: Path
) -> None:
    entries = write_annex(result, tmp_path)
    assert len(entries) == len(result.matched_days) == 30
    first = entries[0]
    assert (tmp_path / first.image).exists()
    # The plotted baseline day is the closest of the matches, and of the same day type.
    assert first.baseline_date in set(result.matches["baseline_date"])
    assert (first.baseline_date.day_of_week >= 5) == (first.comparison_date.day_of_week >= 5)
