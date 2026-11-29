"""Analysis + report + CLI on synthetic data with a known 40% heat-loss reduction."""

from pathlib import Path

import pandas as pd
import pytest

from energy_usage.analysis import AnalysisSettings, compare_periods
from energy_usage.cli import run
from energy_usage.features import HDH
from energy_usage.periods import Period
from energy_usage.report import CHARTS, write_report
from tests.conftest import FakeWeather
from tests.test_meter import HEADER

NOV24 = Period.parse("Nov 24", "2024-11-01:2024-11-30")
NOV26 = Period.parse("Nov 26", "2026-11-01:2026-11-30")


def test_compare_periods_recovers_heat_loss(two_winters: tuple[pd.DataFrame, pd.Series]) -> None:
    weather, gas = two_winters
    result = compare_periods(gas, weather, NOV24, NOV26, AnalysisSettings(n_bootstrap=50))
    assert result.baseline.model.coefficients[HDH] == pytest.approx(1.0, rel=1e-6)
    assert result.comparison.model.coefficients[HDH] == pytest.approx(0.6, rel=1e-6)
    assert result.comparison.model.intercept == pytest.approx(10.0, abs=1e-6)
    assert len(result.baseline.daily) == 30
    assert result.saving.saving_pct > 0
    assert (result.matched_days["difference_kwh"] < 0).all()


def test_write_report(two_winters: tuple[pd.DataFrame, pd.Series], tmp_path: Path) -> None:
    weather, gas = two_winters
    result = compare_periods(gas, weather, NOV24, NOV26, AnalysisSettings(n_bootstrap=20))
    html_path = write_report(result, tmp_path)
    text = html_path.read_text()
    assert "Weather-normalised saving" in text
    assert "refurbishment" in text  # introduction present
    assert "30 of 30 days" in text
    assert "Data warnings" not in text
    assert "Gas(d) = a + b₁·hdh(d)" in text  # general equation
    assert "Gas(d) = 10.00 + 1.000 × hdh" in text  # fitted baseline equation
    assert "Matched Nov 24 days (closest first)" in text
    assert text.count("<img src='annex/") == 30
    for name in CHARTS:
        assert (tmp_path / f"{name}.png").stat().st_size > 0


def test_cli_run(two_winters: tuple[pd.DataFrame, pd.Series], tmp_path: Path,
                 capsys: pytest.CaptureFixture[str]) -> None:
    weather, gas = two_winters
    csv = tmp_path / "gas.csv"
    lines = [f"{v}, 0, 0, {t.isoformat()}, {(t + pd.Timedelta('30min')).isoformat()}\n"
             for t, v in gas.items()]
    csv.write_text(HEADER + "".join(lines))
    fake = FakeWeather(weather)
    run(["--gas", str(csv), "--baseline", "2024-11-01:2024-11-30",
         "--comparison", "2026-11-01:2026-11-30", "--out", str(tmp_path / "out"),
         "--latitude", "51.5", "--longitude", "-0.12"], weather=fake)
    assert (tmp_path / "out" / "report.html").exists()
    assert fake.calls[0][1].isoformat() == "2024-10-31"
    assert "Weather-normalised saving" in capsys.readouterr().out
