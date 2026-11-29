import pandas as pd
import pytest

from energy_usage.analysis import AnalysisSettings, ComparisonResult, compare_periods
from energy_usage.checks import all_warnings, coverage_warning, extrapolation_warning
from energy_usage.periods import Period

FAST = AnalysisSettings(n_bootstrap=20)


def _result(two_winters: tuple[pd.DataFrame, pd.Series], baseline: str, comparison: str
            ) -> ComparisonResult:
    weather, gas = two_winters
    return compare_periods(gas, weather, Period.parse("Before", baseline),
                           Period.parse("After", comparison), FAST)


def test_no_warnings_for_complete_matching_periods(
    two_winters: tuple[pd.DataFrame, pd.Series],
) -> None:
    result = _result(two_winters, "2024-11-01:2024-11-30", "2026-11-01:2026-11-30")
    assert coverage_warning(result.baseline) == []
    assert coverage_warning(result.comparison) == []


def test_coverage_warning_when_period_lacks_data(
    two_winters: tuple[pd.DataFrame, pd.Series],
) -> None:
    # Synthetic gas data starts 31 Oct 2024, so October is requested but missing.
    result = _result(two_winters, "2024-10-01:2024-11-30", "2026-11-01:2026-11-30")
    [warning] = coverage_warning(result.baseline)
    assert "only 31 of 61 requested days" in warning
    assert "31 Oct 2024 to 30 Nov 2024" in warning


def test_extrapolation_warning(two_winters: tuple[pd.DataFrame, pd.Series]) -> None:
    result = _result(two_winters, "2024-11-01:2024-11-30", "2026-11-01:2026-11-30")
    assert extrapolation_warning(result.baseline, result.comparison, max_share=1.0) == []
    narrow = result.baseline.daily.iloc[[0]]
    baseline = type(result.baseline)(
        result.baseline.period, narrow, result.baseline.profiles,
        result.baseline.gas_profile, result.baseline.model)
    [warning] = extrapolation_warning(baseline, result.comparison)
    assert "outside the Before range" in warning


def test_all_warnings_collects(two_winters: tuple[pd.DataFrame, pd.Series]) -> None:
    result = _result(two_winters, "2024-10-01:2024-11-30", "2026-11-01:2026-11-30")
    assert any("requested days" in w for w in all_warnings(result))


@pytest.mark.parametrize("spec, expected", [("2024-11-01:2024-11-30", 30),
                                            ("2024-10-01:2025-04-30", 212)])
def test_period_n_days(spec: str, expected: int) -> None:
    assert Period.parse("x", spec).n_days == expected
