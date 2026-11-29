"""Command-line entry point: load inputs, run the comparison, write the report."""

from __future__ import annotations

import argparse
import datetime as dt
from collections.abc import Sequence
from pathlib import Path

from energy_usage import features
from energy_usage.analysis import AnalysisSettings, compare_periods
from energy_usage.checks import all_warnings
from energy_usage.config import DEFAULT_CONFIG_PATH, resolve_location
from energy_usage.meter import load_consumption
from energy_usage.periods import Period
from energy_usage.report import summary_lines, write_report
from energy_usage.weather import CachedWeatherSource, OpenMeteoClient, WeatherSource


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Weather-normalised gas heating comparison")
    parser.add_argument("--gas", type=Path, required=True, help="Octopus gas CSV export")
    parser.add_argument("--baseline", required=True, help="START:END, e.g. 2024-11-01:2024-11-30")
    parser.add_argument("--comparison", required=True, help="START:END")
    parser.add_argument("--baseline-label", default="Before")
    parser.add_argument("--comparison-label", default="After")
    parser.add_argument("--out", type=Path, default=Path("reports/latest"))
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--base-temp", type=float, default=features.DEFAULT_BASE_TEMPERATURE_C)
    parser.add_argument("--features", nargs="+", default=[features.HDH],
                        help=f"Model features, e.g. {features.HDH} {features.WIND_MEAN}")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH,
                        help="TOML file with [location] latitude/longitude (git-ignored)")
    parser.add_argument("--latitude", type=float, help="Overrides the config file")
    parser.add_argument("--longitude", type=float, help="Overrides the config file")
    return parser


def run(argv: Sequence[str] | None = None, weather: WeatherSource | None = None) -> Path:
    args = build_parser().parse_args(argv)
    baseline = Period.parse(args.baseline_label, args.baseline)
    comparison = Period.parse(args.comparison_label, args.comparison)
    source = weather or CachedWeatherSource(OpenMeteoClient(), args.cache)
    location = resolve_location(args.latitude, args.longitude, args.config)
    hourly = source.hourly(location, _day_before(baseline.start), comparison.end)
    settings = AnalysisSettings(base_temperature_c=args.base_temp, model_features=args.features)
    result = compare_periods(load_consumption(args.gas), hourly, baseline, comparison, settings)
    for line in summary_lines(result):
        print(line)
    for warning in all_warnings(result):
        print(f"WARNING: {warning}")
    path = write_report(result, args.out)
    print(f"Report written to {path}")
    return path


def main() -> None:
    run()


def _day_before(date: dt.date) -> dt.date:
    """Previous-day HDH needs weather from one day before the first period."""
    return date - dt.timedelta(days=1)
