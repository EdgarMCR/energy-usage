import numpy as np
import pandas as pd
import pytest

from energy_usage.model import estimate_saving, fit_linear


def _frame(
    k: float, baseload: float, n: int = 30, noise: float = 0.0, seed: int = 0
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    hdh = rng.uniform(50, 250, n)
    gas = baseload + k * hdh + rng.normal(0, noise, n) if noise else baseload + k * hdh
    return pd.DataFrame({"hdh": hdh, "gas": gas})


def test_fit_recovers_known_coefficients() -> None:
    model = fit_linear(_frame(k=0.8, baseload=12.0), "gas", ["hdh"])
    assert model.intercept == pytest.approx(12.0)
    assert model.coefficients["hdh"] == pytest.approx(0.8)
    assert model.r_squared == pytest.approx(1.0)


def test_fit_drops_missing_rows() -> None:
    frame = _frame(0.8, 12.0)
    frame.loc[0, "hdh"] = np.nan
    assert fit_linear(frame, "gas", ["hdh"]).n_days == 29


def test_fit_requires_enough_rows() -> None:
    with pytest.raises(ValueError):
        fit_linear(_frame(1, 1, n=2), "gas", ["hdh"])


def test_equation_text() -> None:
    model = fit_linear(_frame(0.5, 10.0), "gas", ["hdh"])
    assert model.equation("Gas(d)") == "Gas(d) = 10.00 + 0.500 × hdh"


def test_equation_shows_negative_terms() -> None:
    frame = _frame(0.5, 10.0)
    frame["sun"] = np.random.default_rng(7).uniform(0, 5, len(frame))
    frame["gas"] -= 2 * frame["sun"]
    assert "- 2.000 × sun" in fit_linear(frame, "gas", ["hdh", "sun"]).equation()


def test_predict() -> None:
    model = fit_linear(_frame(0.5, 10.0), "gas", ["hdh"])
    assert model.predict(pd.DataFrame({"hdh": [100.0]})).iloc[0] == pytest.approx(60.0)


def test_saving_detects_reduced_heat_loss() -> None:
    before = _frame(k=1.0, baseload=10.0, noise=3.0, seed=1)
    after = _frame(k=0.6, baseload=10.0, noise=3.0, seed=2)
    estimate = estimate_saving(before, after, "gas", ["hdh"], n_bootstrap=200)
    expected = 100 * (1 - (10 + 0.6 * after.hdh).sum() / (10 + after.hdh).sum())
    assert estimate.saving_pct == pytest.approx(expected, abs=3)
    assert estimate.ci_low_pct < estimate.saving_pct < estimate.ci_high_pct
    assert estimate.ci_low_pct > 0


def test_no_change_gives_ci_spanning_zero() -> None:
    before = _frame(k=1.0, baseload=10.0, noise=5.0, seed=1)
    after = _frame(k=1.0, baseload=10.0, noise=5.0, seed=2)
    estimate = estimate_saving(before, after, "gas", ["hdh"], n_bootstrap=200)
    assert estimate.ci_low_pct < 0 < estimate.ci_high_pct
