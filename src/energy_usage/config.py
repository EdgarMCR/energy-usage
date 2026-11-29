"""Private, per-user settings (the house location) read from a git-ignored TOML file."""

from __future__ import annotations

import tomllib
from pathlib import Path

from energy_usage.weather import Location

DEFAULT_CONFIG_PATH = Path("config.toml")


def load_location(path: Path) -> Location:
    """Read ``[location] latitude/longitude`` from ``path``."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Copy config.example.toml to {path} and set your location, "
            "or pass --latitude and --longitude."
        )
    section = tomllib.loads(path.read_text(encoding="utf-8"))["location"]
    return Location(float(section["latitude"]), float(section["longitude"]))


def resolve_location(
    latitude: float | None, longitude: float | None, config_path: Path
) -> Location:
    """Command-line coordinates take precedence over the config file."""
    if latitude is not None and longitude is not None:
        return Location(latitude, longitude)
    return load_location(config_path)
