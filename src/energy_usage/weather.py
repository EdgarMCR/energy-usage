"""Hourly weather data: a source protocol, an Open-Meteo client and a file cache.

Hourly weather frames are indexed by tz-aware local time and have the columns
listed in ``WEATHER_COLUMNS``.
"""

from __future__ import annotations

import datetime as dt
import json
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import pandas as pd

from energy_usage import LOCAL_TZ

TEMPERATURE = "temperature_c"
WIND = "wind_speed_kmh"
SOLAR = "solar_w_m2"
WEATHER_COLUMNS = (TEMPERATURE, WIND, SOLAR)

_OPEN_METEO_VARS = {
    "temperature_2m": TEMPERATURE,
    "wind_speed_10m": WIND,
    "shortwave_radiation": SOLAR,
}
_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

HttpGet = Callable[[str], bytes]


@dataclass(frozen=True)
class Location:
    latitude: float
    longitude: float


class WeatherSource(Protocol):
    def hourly(self, location: Location, start: dt.date, end: dt.date) -> pd.DataFrame:
        """Hourly weather covering local dates ``start``..``end`` inclusive."""
        ...


def _urlopen_get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as response:
        body: bytes = response.read()
    return body


class OpenMeteoClient:
    """Fetches ERA5-based hourly history from the Open-Meteo archive API."""

    def __init__(
        self,
        http_get: HttpGet = _urlopen_get,
        today: Callable[[], dt.date] = dt.date.today,
    ) -> None:
        self._http_get = http_get
        self._today = today

    def hourly(self, location: Location, start: dt.date, end: dt.date) -> pd.DataFrame:
        # Pad by a day either side (local days straddle UTC days), never past today.
        padded_end = min(end + dt.timedelta(days=1), self._today())
        url = build_archive_url(location, start - dt.timedelta(days=1), padded_end)
        payload = json.loads(self._http_get(url))
        return parse_open_meteo(payload)


def build_archive_url(location: Location, start: dt.date, end: dt.date) -> str:
    query = {
        "latitude": f"{location.latitude:.4f}",
        "longitude": f"{location.longitude:.4f}",
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": ",".join(_OPEN_METEO_VARS),
        "timezone": "UTC",
        "wind_speed_unit": "kmh",
    }
    return f"{_ARCHIVE_URL}?{urllib.parse.urlencode(query)}"


def parse_open_meteo(payload: dict[str, Any]) -> pd.DataFrame:
    """Convert an Open-Meteo JSON response into a local-time weather frame."""
    hourly = payload["hourly"]
    index = pd.to_datetime(hourly["time"]).tz_localize("UTC").tz_convert(LOCAL_TZ)
    frame = pd.DataFrame({ours: hourly[theirs] for theirs, ours in _OPEN_METEO_VARS.items()})
    frame.index = pd.DatetimeIndex(index, name="time")
    return frame.astype(float).dropna(subset=[TEMPERATURE])


class CachedWeatherSource:
    """Wraps another source, storing each request as CSV for offline reruns."""

    def __init__(self, inner: WeatherSource, cache_dir: Path) -> None:
        self._inner = inner
        self._cache_dir = cache_dir

    def hourly(self, location: Location, start: dt.date, end: dt.date) -> pd.DataFrame:
        path = self._cache_path(location, start, end)
        if path.exists():
            return _read_cache(path)
        frame = self._inner.hourly(location, start, end)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, date_format="%Y-%m-%dT%H:%M:%S%z")
        return frame

    def _cache_path(self, location: Location, start: dt.date, end: dt.date) -> Path:
        name = f"weather_{location.latitude:.4f}_{location.longitude:.4f}_{start}_{end}.csv"
        return self._cache_dir / name


def _read_cache(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, index_col="time")
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index, utc=True), name="time")
    frame.index = frame.index.tz_convert(LOCAL_TZ)
    return frame.astype(float)
