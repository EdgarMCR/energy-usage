"""Analysis periods: inclusive date ranges in local time."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Period:
    """An inclusive range of local calendar dates with a display label."""

    label: str
    start: dt.date
    end: dt.date

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError(f"Period {self.label!r} ends before it starts")

    @classmethod
    def parse(cls, label: str, spec: str) -> Period:
        """Build from ``"YYYY-MM-DD:YYYY-MM-DD"``."""
        start_text, sep, end_text = spec.partition(":")
        if not sep:
            raise ValueError(f"Expected START:END, got {spec!r}")
        return cls(label, dt.date.fromisoformat(start_text), dt.date.fromisoformat(end_text))

    @classmethod
    def heating_season(cls, start_year: int) -> Period:
        """October of ``start_year`` to April of the following year."""
        label = f"{start_year % 100:02d}/{(start_year + 1) % 100:02d}"
        return cls(label, dt.date(start_year, 10, 1), dt.date(start_year + 1, 4, 30))

    @property
    def n_days(self) -> int:
        """Number of calendar days in the period (inclusive)."""
        return (self.end - self.start).days + 1

    def mask(self, dates: pd.Index) -> pd.Series:
        """Boolean mask selecting index entries (dates) inside the period."""
        values = pd.Series(pd.to_datetime(dates).date, index=dates)
        return (values >= self.start) & (values <= self.end)
