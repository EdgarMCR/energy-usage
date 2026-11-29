from pathlib import Path

import pytest

from energy_usage.config import load_location, resolve_location
from energy_usage.weather import Location


def _config(tmp_path: Path) -> Path:
    path = tmp_path / "config.toml"
    path.write_text("[location]\nlatitude = 51.5\nlongitude = -0.12\n")
    return path


def test_load_location(tmp_path: Path) -> None:
    assert load_location(_config(tmp_path)) == Location(51.5, -0.12)


def test_missing_config_explains_how_to_fix(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"config\.example\.toml"):
        load_location(tmp_path / "nope.toml")


def test_command_line_overrides_config(tmp_path: Path) -> None:
    assert resolve_location(1.0, 2.0, _config(tmp_path)) == Location(1.0, 2.0)
    assert resolve_location(1.0, None, _config(tmp_path)) == Location(51.5, -0.12)


def test_example_config_is_valid() -> None:
    example = Path(__file__).parent.parent / "config.example.toml"
    assert isinstance(load_location(example), Location)
