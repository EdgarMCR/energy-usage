import datetime as dt
import json
import urllib.parse
from pathlib import Path

import pandas as pd

from energy_usage.weather import (
    TEMPERATURE,
    CachedWeatherSource,
    Location,
    OpenMeteoClient,
    build_archive_url,
    parse_open_meteo,
)

LOC = Location(51.5, -0.12)
PAYLOAD = {
    "hourly": {
        "time": ["2024-06-01T00:00", "2024-06-01T01:00"],
        "temperature_2m": [10.0, 9.5],
        "wind_speed_10m": [5.0, 6.0],
        "shortwave_radiation": [0.0, 0.0],
    }
}


def test_build_archive_url() -> None:
    url = build_archive_url(LOC, dt.date(2024, 11, 1), dt.date(2024, 11, 30))
    query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
    assert query["start_date"] == ["2024-11-01"]
    assert query["timezone"] == ["UTC"]
    assert "temperature_2m" in query["hourly"][0]


def test_parse_converts_utc_to_local() -> None:
    frame = parse_open_meteo(PAYLOAD)
    # 00:00 UTC in June is 01:00 BST.
    assert frame.index[0] == pd.Timestamp("2024-06-01 01:00", tz="Europe/London")
    assert frame[TEMPERATURE].tolist() == [10.0, 9.5]


def test_client_pads_request_dates() -> None:
    urls: list[str] = []

    def fake_get(url: str) -> bytes:
        urls.append(url)
        return json.dumps(PAYLOAD).encode()

    OpenMeteoClient(fake_get).hourly(LOC, dt.date(2024, 6, 2), dt.date(2024, 6, 3))
    assert "start_date=2024-06-01" in urls[0] and "end_date=2024-06-04" in urls[0]


def test_client_never_requests_future_dates() -> None:
    urls: list[str] = []

    def fake_get(url: str) -> bytes:
        urls.append(url)
        return json.dumps(PAYLOAD).encode()

    client = OpenMeteoClient(fake_get, today=lambda: dt.date(2026, 11, 29))
    client.hourly(LOC, dt.date(2026, 11, 1), dt.date(2026, 11, 30))
    assert "end_date=2026-11-29" in urls[0]


class CountingSource:
    def __init__(self) -> None:
        self.calls = 0

    def hourly(self, location: Location, start: dt.date, end: dt.date) -> pd.DataFrame:
        self.calls += 1
        return parse_open_meteo(PAYLOAD)


def test_cache_round_trips_and_avoids_refetch(tmp_path: Path) -> None:
    inner = CountingSource()
    cached = CachedWeatherSource(inner, tmp_path)
    first = cached.hourly(LOC, dt.date(2024, 6, 1), dt.date(2024, 6, 1))
    second = cached.hourly(LOC, dt.date(2024, 6, 1), dt.date(2024, 6, 1))
    assert inner.calls == 1
    pd.testing.assert_frame_equal(first, second, check_freq=False)
