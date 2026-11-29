"""Render a ``ComparisonResult`` as charts plus an HTML report.

Chart functions each draw onto a supplied ``Axes`` so they can be reused by
a GUI; ``write_report`` handles files.
"""

from __future__ import annotations

import html
from collections.abc import Callable, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from energy_usage.analysis import GAS, ComparisonResult, PeriodData
from energy_usage.annex import AnnexEntry, annex_html, write_annex
from energy_usage.checks import all_warnings
from energy_usage.features import HDH

ChartFn = Callable[[Axes, ComparisonResult], None]
_COLOURS = ("tab:red", "tab:blue")


def plot_energy_signature(ax: Axes, result: ComparisonResult) -> None:
    for data, colour in zip(_periods(result), _COLOURS, strict=True):
        ax.scatter(data.daily[HDH], data.daily[GAS], color=colour, alpha=0.6,
                   label=data.period.label)
        if data.model.features == [HDH]:
            xs = np.linspace(0, data.daily[HDH].max(), 50)
            ax.plot(xs, data.model.intercept + data.model.coefficients[HDH] * xs, color=colour)
    ax.set(xlabel="Heating degree-hours (°C·h)", ylabel="Gas per day (kWh)",
           title="Energy signature")
    ax.legend()


def plot_matched_days(ax: Axes, result: ComparisonResult) -> None:
    matched = result.matched_days
    x = np.arange(len(matched))
    ax.bar(x - 0.2, matched["matched_baseline_kwh"], 0.4, color=_COLOURS[0],
           label=f"{result.baseline.period.label} (similar-weather days)")
    ax.bar(x + 0.2, matched["comparison_kwh"], 0.4, color=_COLOURS[1],
           label=result.comparison.period.label)
    ax.set_xticks(x, [d.strftime("%d %b") for d in matched.index], rotation=90)
    ax.set(ylabel="Gas per day (kWh)", title="Days matched on hourly temperature profile")
    ax.legend()


def plot_gas_profile(ax: Axes, result: ComparisonResult) -> None:
    for data, colour in zip(_periods(result), _COLOURS, strict=True):
        profile = data.gas_profile
        ax.plot(range(len(profile)), profile.to_numpy(), color=colour, label=data.period.label)
        ticks = range(0, len(profile), 4)
        ax.set_xticks(list(ticks), [profile.index[i] for i in ticks], rotation=90)
    ax.set(ylabel="Mean gas per half-hour (kWh)", title="Average daily gas profile")
    ax.legend()


def plot_temperature_profile(ax: Axes, result: ComparisonResult) -> None:
    for data, colour in zip(_periods(result), _COLOURS, strict=True):
        ax.plot(data.profiles.columns, data.profiles.mean().to_numpy(), color=colour,
                label=data.period.label)
    ax.set(xlabel="Hour of day", ylabel="Mean temperature (°C)",
           title="Average outdoor temperature by hour")
    ax.legend()


CHARTS: dict[str, ChartFn] = {
    "energy_signature": plot_energy_signature,
    "matched_days": plot_matched_days,
    "gas_profile": plot_gas_profile,
    "temperature_profile": plot_temperature_profile,
}


def summary_lines(result: ComparisonResult) -> list[str]:
    """Plain-text key findings, shared by CLI output and the HTML report."""
    saving, matched = result.saving, result.matched_days
    lines = [_model_line(d) for d in _periods(result)]
    lines.append(
        f"Weather-normalised saving: {saving.saving_kwh:.0f} kWh "
        f"({saving.saving_pct:.1f}%, 95% CI {saving.ci_low_pct:.1f}% to {saving.ci_high_pct:.1f}%)"
        f" — actual {saving.actual_kwh:.0f} kWh vs {saving.predicted_kwh:.0f} kWh predicted"
        f" from {result.baseline.period.label} behaviour."
    )
    matched_pct = 100 * matched["difference_kwh"].sum() / matched["matched_baseline_kwh"].sum()
    lines.append(
        f"Matched days: {len(matched)} days, change {matched_pct:+.1f}% vs similar-weather days "
        f"(mean profile RMS gap {matched['mean_distance_c'].mean():.1f} °C)."
    )
    return lines


def write_report(result: ComparisonResult, out_dir: Path) -> Path:
    """Write PNG charts and ``report.html`` to ``out_dir``; return the HTML path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    images = [_save_chart(name, fn, result, out_dir) for name, fn in CHARTS.items()]
    annex = write_annex(result, out_dir)
    path = out_dir / "report.html"
    path.write_text(_render_html(result, images, annex), encoding="utf-8")
    return path


def _save_chart(name: str, fn: ChartFn, result: ComparisonResult, out_dir: Path) -> str:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    fn(ax, result)
    fig.tight_layout()
    filename = f"{name}.png"
    fig.savefig(out_dir / filename, dpi=120)
    plt.close(fig)
    return filename


def intro_paragraphs(result: ComparisonResult) -> list[str]:
    """Plain-text explanation of the project and method for the top of the report."""
    before, after = result.baseline.period.label, result.comparison.period.label
    base_temp = result.settings.base_temperature_c
    return [
        "This report checks whether the house refurbishment (April 2025 to April 2026) reduced "
        "the gas needed for heating. Comparing gas bills directly is misleading because one "
        "winter can be much colder than another, so gas use is compared after allowing for "
        "the weather actually experienced.",
        f"Half-hourly gas readings from the smart meter are combined with hourly outdoor "
        f"temperatures (Open-Meteo / ERA5) for the house's location. Each day's coldness is "
        f"measured in heating degree-hours: how far each hour was below {base_temp:g} °C, "
        "summed over the day. This captures the shape of the day (a cold night and mild "
        "afternoon differ from a steady day with the same average).",
        f"Two methods are used. (1) Energy signature: for each period, daily gas is fitted "
        f"against degree-hours. The slope approximates the heat-loss rate, and the intercept "
        f"is weather-independent use such as hot water. The {before} model then predicts what "
        f"{after} would have used on its actual weather; the gap is the weather-normalised "
        "saving, with a bootstrap 95% confidence interval. (2) Matched days: each "
        f"{after} day is compared with the {before} days whose 24-hour temperature profiles "
        "were most similar. Differences in thermostat settings between the periods are not "
        "controlled for and remain the main source of uncertainty.",
    ]


_STYLE = (
    "<style>body{font-family:sans-serif;max-width:1000px;margin:auto}"
    "img{max-width:100%}table{border-collapse:collapse;font-size:90%}"
    "td,th{padding:2px 8px;border-bottom:1px solid #ddd}"
    ".eq{font-family:serif;font-size:120%;margin-left:2em}"
    ".warn{background:#fff3cd;border:1px solid #e0c36a;padding:4px 12px}</style>"
)

MATCH_COLUMNS = {
    "matched_days": "Matched {before} days (closest first)",
    "comparison_kwh": "{after} gas (kWh)",
    "matched_baseline_kwh": "Matched days mean gas (kWh)",
    "difference_kwh": "Difference (kWh)",
    "mean_distance_c": "Temperature-profile gap (RMS °C)",
}


def general_equation(features: Sequence[str]) -> str:
    """Symbolic model, e.g. ``Gas(d) = a + b₁·hdh(d) + b₂·wind_mean(d)``."""
    subscripts = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
    terms = "".join(
        f" + b{str(i).translate(subscripts)}·{name}(d)" for i, name in enumerate(features, 1)
    )
    return f"Gas(d) = a{terms}"


def matched_days_table(result: ComparisonResult) -> pd.DataFrame:
    """Readable matched-days table indexed by the comparison day."""
    labels = {"before": result.baseline.period.label, "after": result.comparison.period.label}
    table = result.matched_days[list(MATCH_COLUMNS)].round(1)
    table.index = pd.Index([f"{pd.Timestamp(d):%a %d %b %Y}" for d in table.index],
                           name=f"{labels['after']} day")
    return table.rename(columns={k: v.format(**labels) for k, v in MATCH_COLUMNS.items()})


def _render_html(result: ComparisonResult, images: list[str], annex: list[AnnexEntry]) -> str:
    title = f"Gas heating: {result.baseline.period.label} vs {result.comparison.period.label}"
    intro = "".join(f"<p>{html.escape(text)}</p>" for text in intro_paragraphs(result))
    items = "".join(f"<li>{html.escape(line)}</li>" for line in summary_lines(result))
    figures = "".join(f'<p><img src="{name}" alt="{name}"></p>' for name in images)
    table = matched_days_table(result).to_html(classes="matches")
    return (
        f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
        f"{_STYLE}</head><body><h1>{html.escape(title)}</h1>{intro}{_warnings_html(result)}"
        f"{_model_html(result)}<h2>Results</h2><ul>{items}</ul>{figures}"
        f"<h2>Matched days</h2><p>Per-day charts are in the <a href='#annex'>annex</a>.</p>"
        f"{table}{annex_html(result, annex)}</body></html>"
    )


def _model_html(result: ComparisonResult) -> str:
    base = result.settings.base_temperature_c
    fitted = "".join(
        f"<li>{html.escape(d.period.label)}: <span class='eq'>"
        f"{html.escape(d.model.equation('Gas(d)'))}</span> (R² {d.model.r_squared:.2f})</li>"
        for d in _periods(result)
    )
    return (
        "<h2>Model</h2><p>Fitted separately for each period by least squares, one point per day "
        "<i>d</i>:</p>"
        f"<p class='eq'>{html.escape(general_equation(result.settings.model_features))}</p>"
        f"<p class='eq'>hdh(d) = Σ<sub>hours h in d</sub> max(0, {base:g} °C − T<sub>h</sub>)</p>"
        "<p>where Gas(d) is the day's gas use in kWh, <i>a</i> is the weather-independent "
        "baseload (kWh/day: hot water, cooking, boiler losses) and <i>b</i> on hdh is the extra "
        "gas per degree-hour (kWh/°C·h), approximating the heat-loss rate. T<sub>h</sub> is the "
        "outdoor temperature in hour <i>h</i>.</p>"
        f"<p>Fitted coefficients:</p><ul>{fitted}</ul>"
    )


def _warnings_html(result: ComparisonResult) -> str:
    warnings = all_warnings(result)
    if not warnings:
        return ""
    items = "".join(f"<li>{html.escape(w)}</li>" for w in warnings)
    return f"<div class='warn'><h2>Data warnings</h2><ul>{items}</ul></div>"


def _model_line(data: PeriodData) -> str:
    model = data.model
    terms = ", ".join(f"{name} {value:.3f}" for name, value in model.coefficients.items())
    dates = pd.DatetimeIndex(data.daily.index)
    return (
        f"{data.period.label}: {data.daily[GAS].sum():.0f} kWh over {model.n_days} of "
        f"{data.period.n_days} days ({dates.min():%d %b %Y} to {dates.max():%d %b %Y}); "
        f"baseload {model.intercept:.1f} kWh/day, {terms} kWh per unit, R² {model.r_squared:.2f}."
    )


def _periods(result: ComparisonResult) -> tuple[PeriodData, PeriodData]:
    return result.baseline, result.comparison
