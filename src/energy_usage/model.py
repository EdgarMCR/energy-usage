"""Energy-signature regression and weather-normalised savings.

The energy signature models daily gas as ``baseload + sum(coef_i * feature_i)``.
With HDH as the feature, its coefficient is the heat-loss rate in kWh per
degree-hour, which should fall after insulation improvements.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class LinearModel:
    intercept: float
    coefficients: dict[str, float]
    r_squared: float
    n_days: int

    @property
    def features(self) -> list[str]:
        return list(self.coefficients)

    def equation(self, target: str = "Gas") -> str:
        """Fitted model as text, e.g. ``Gas = 4.30 + 0.261 × hdh``."""
        terms = "".join(
            f" {'-' if value < 0 else '+'} {abs(value):.3f} × {name}"
            for name, value in self.coefficients.items()
        )
        return f"{target} = {self.intercept:.2f}{terms}"

    def predict(self, frame: pd.DataFrame) -> pd.Series:
        weights = np.array([self.coefficients[f] for f in self.features])
        values = frame[self.features].to_numpy(dtype=float) @ weights + self.intercept
        return pd.Series(values, index=frame.index, name="predicted_kwh")


@dataclass(frozen=True)
class SavingEstimate:
    """Comparison-period actual use vs. what the baseline model predicts."""

    actual_kwh: float
    predicted_kwh: float
    ci_low_pct: float
    ci_high_pct: float

    @property
    def saving_kwh(self) -> float:
        return self.predicted_kwh - self.actual_kwh

    @property
    def saving_pct(self) -> float:
        return 100.0 * self.saving_kwh / self.predicted_kwh


def fit_linear(frame: pd.DataFrame, target: str, features: Sequence[str]) -> LinearModel:
    """Ordinary least squares fit of ``target`` on ``features`` (rows with NaN dropped)."""
    clean = frame.dropna(subset=[target, *features])
    if len(clean) <= len(features) + 1:
        raise ValueError(f"Need more than {len(features) + 1} complete days, got {len(clean)}")
    design = np.column_stack([np.ones(len(clean)), clean[list(features)].to_numpy(dtype=float)])
    observed = clean[target].to_numpy(dtype=float)
    solution, *_ = np.linalg.lstsq(design, observed, rcond=None)
    return LinearModel(
        intercept=float(solution[0]),
        coefficients=dict(zip(features, map(float, solution[1:]), strict=True)),
        r_squared=_r_squared(observed, design @ solution),
        n_days=len(clean),
    )


def estimate_saving(
    baseline: pd.DataFrame,
    comparison: pd.DataFrame,
    target: str,
    features: Sequence[str],
    *,
    n_bootstrap: int = 2000,
    seed: int = 0,
) -> SavingEstimate:
    """Predict comparison-period use from a baseline fit; bootstrap a 95% CI."""
    comparison = comparison.dropna(subset=[target, *features])
    actual = float(comparison[target].sum())
    predicted = float(fit_linear(baseline, target, features).predict(comparison).sum())
    samples = _bootstrap_saving_pct(baseline, comparison, target, features, n_bootstrap, seed)
    low, high = np.percentile(samples, [2.5, 97.5])
    return SavingEstimate(actual, predicted, float(low), float(high))


def _bootstrap_saving_pct(
    baseline: pd.DataFrame,
    comparison: pd.DataFrame,
    target: str,
    features: Sequence[str],
    n_bootstrap: int,
    seed: int,
) -> np.ndarray:
    """Resample days of both periods (with replacement) and recompute saving %."""
    rng = np.random.default_rng(seed)
    results = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        base_sample = baseline.sample(frac=1.0, replace=True, random_state=rng)
        comp_sample = comparison.sample(frac=1.0, replace=True, random_state=rng)
        predicted = fit_linear(base_sample, target, features).predict(comp_sample).sum()
        results[i] = 100.0 * (predicted - comp_sample[target].sum()) / predicted
    return results


def _r_squared(observed: np.ndarray, fitted: np.ndarray) -> float:
    total = float(np.sum((observed - observed.mean()) ** 2))
    residual = float(np.sum((observed - fitted) ** 2))
    return 1.0 - residual / total if total > 0 else 0.0
