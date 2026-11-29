"""Type-narrowing helper for time-indexed pandas objects."""

from __future__ import annotations

import pandas as pd


def time_index(obj: pd.Series | pd.DataFrame) -> pd.DatetimeIndex:
    """Return ``obj.index`` as a DatetimeIndex, failing loudly otherwise."""
    if not isinstance(obj.index, pd.DatetimeIndex):
        raise TypeError(f"Expected a DatetimeIndex, got {type(obj.index).__name__}")
    return obj.index
