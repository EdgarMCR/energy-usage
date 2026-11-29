"""Report annex: each comparison day side by side with its closest matched baseline day.

For every day, four panels share a time-of-day axis: gas use, outdoor
temperature, solar radiation and wind speed.
"""

from __future__ import annotations

import datetime as dt
import html
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from energy_usage._index import time_index
from energy_usage.analysis import ComparisonResult
from energy_usage.matching import closest_match
from energy_usage.weather import SOLAR, TEMPERATURE, WIND

ANNEX_DIR = "annex"
_COLOURS = ("tab:red", "tab:blue")


@dataclass(frozen=True)
class Panel:
    title: str
    unit: str
    values: Callable[[ComparisonResult], pd.Series]
    step: bool = False  # draw as steps (interval totals) rather than a line


PANELS: tuple[Panel, ...] = (
    Panel("Gas", "kWh per half-hour", lambda r: r.gas_readings, step=True),
    Panel("Temperature", "°C", lambda r: r.hourly_weather[TEMPERATURE]),
    Panel("Sun (shortwave radiation)", "W/m²", lambda r: r.hourly_weather[SOLAR]),
    Panel("Wind speed", "km/h", lambda r: r.hourly_weather[WIND]),
)


@dataclass(frozen=True)
class AnnexEntry:
    comparison_date: pd.Timestamp
    baseline_date: pd.Timestamp
    image: str  # path relative to the report directory


def day_slice(series: pd.Series, date: pd.Timestamp) -> pd.Series:
    """Values whose local timestamp falls on ``date``."""
    return series.iloc[np.flatnonzero(time_index(series).date == date.date())]


def hours_of_day(series: pd.Series) -> np.ndarray:
    """Fractional local hour of each timestamp (e.g. 13:30 -> 13.5)."""
    index = time_index(series)
    return np.asarray(index.hour + index.minute / 60.0, dtype=float)


def plot_day_pair(
    axes: Sequence[Axes], result: ComparisonResult, comparison: pd.Timestamp, baseline: pd.Timestamp
) -> None:
    """Draw every panel for one comparison day and its matched baseline day."""
    labelled = (
        (baseline, f"{result.baseline.period.label}: {baseline:%a %d %b %Y}", _COLOURS[0]),
        (comparison, f"{result.comparison.period.label}: {comparison:%a %d %b %Y}", _COLOURS[1]),
    )
    for ax, panel in zip(axes, PANELS, strict=True):
        for date, label, colour in labelled:
            _plot_series(ax, panel, day_slice(panel.values(result), date), label, colour)
        ax.set(ylabel=panel.unit, title=panel.title, xlim=(0, 24), xticks=range(0, 25, 3))
    axes[0].legend()
    axes[-1].set_xlabel("Hour of day (local time)")


def write_annex(result: ComparisonResult, out_dir: Path) -> list[AnnexEntry]:
    """Save one figure per comparison day under ``out_dir/annex``."""
    (out_dir / ANNEX_DIR).mkdir(parents=True, exist_ok=True)
    return [_write_day(result, pd.Timestamp(date), out_dir) for date in result.matched_days.index]


def annex_html(result: ComparisonResult, entries: list[AnnexEntry]) -> str:
    sections = "".join(_entry_html(result, entry) for entry in entries)
    return (
        "<h2 id='annex'>Annex: each day vs its closest matched day</h2>"
        f"<p>Each {html.escape(result.comparison.period.label)} day is shown with the "
        f"{html.escape(result.baseline.period.label)} day whose 24-hour temperature profile was "
        "closest (same weekday/weekend type).</p>"
        f"{sections}"
    )


def _write_day(result: ComparisonResult, comparison: pd.Timestamp, out_dir: Path) -> AnnexEntry:
    baseline = closest_match(result.matches, comparison)
    fig, axes = plt.subplots(len(PANELS), 1, figsize=(10, 10), sharex=True)
    plot_day_pair(list(axes), result, comparison, baseline)
    fig.tight_layout()
    image = f"{ANNEX_DIR}/{comparison:%Y-%m-%d}.png"
    fig.savefig(out_dir / image, dpi=90)
    plt.close(fig)
    return AnnexEntry(comparison, baseline, image)


def _plot_series(ax: Axes, panel: Panel, values: pd.Series, label: str, colour: str) -> None:
    hours = hours_of_day(values)
    if panel.step:
        ax.step(hours, values.to_numpy(), where="post", label=label, color=colour)
    else:
        ax.plot(hours, values.to_numpy(), label=label, color=colour)


def _entry_html(result: ComparisonResult, entry: AnnexEntry) -> str:
    gas = result.gas_readings
    title = (
        f"{_fmt(entry.comparison_date)}: {day_slice(gas, entry.comparison_date).sum():.1f} kWh"
        f" — matched {_fmt(entry.baseline_date)}: "
        f"{day_slice(gas, entry.baseline_date).sum():.1f} kWh"
    )
    return f"<h3>{html.escape(title)}</h3><p><img src='{entry.image}' alt='{entry.image}'></p>"


def _fmt(date: dt.date | pd.Timestamp) -> str:
    return f"{pd.Timestamp(date):%a %d %b %Y}"
