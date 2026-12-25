"""Known defects in the dashboard panels and the placeholder data.

Streamlit is replaced by a recorder where a panel is rendered, so the tests read
the table or figure the panel would show.
"""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

SPOT = 100.0


def make_slices(days: list[int], levels: list[float], b: float) -> pd.DataFrame:
    """Symmetric slices with the given maturities and variance levels."""
    return pd.DataFrame(
        {
            "expiry": [str(i) for i in range(len(days))],
            "T": np.array(days) / 365.25,
            "a": levels,
            "b": b,
            "rho": 0.0,
            "m": 0.0,
            "sigma": 0.1,
        }
    )


# ---------------------------------------------------------------------------
# Placeholder data
# ---------------------------------------------------------------------------
@pytest.fixture
def placeholder_days(monkeypatch, freeze_clock) -> list[int]:
    """Days from today to each placeholder expiry, without fitting the surface."""
    from dashboard import app

    today = pd.Timestamp("2026-03-05", tz="America/New_York")
    freeze_clock(app, today + pd.Timedelta(hours=12))
    monkeypatch.setattr(app, "build_surface", lambda chain, *market: chain)
    chain = inspect.unwrap(app._generate_placeholder)()
    return [(expiry - today.tz_localize(None)).days for expiry in chain["expiry"].unique()]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="the placeholder generator truncates days to a whole number after a round trip "
    "through years, so the 7-day and 14-day slices are dated 6 and 13 days ahead",
)
def test_short_placeholder_expiries_are_dated_their_stated_days_ahead(placeholder_days):
    assert placeholder_days[:2] == [7, 14]


def test_longer_placeholder_expiries_are_dated_their_stated_days_ahead(placeholder_days):
    assert placeholder_days[2:] == [30, 60, 90, 120, 180, 270, 365]
