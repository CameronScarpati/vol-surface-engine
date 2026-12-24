"""Known defects in loading, caching and dating the options chain.

The network functions are replaced in every test, and the bundled Parquet file
is only read or copied.
"""

from __future__ import annotations

import contextlib
import shutil
from types import SimpleNamespace

import pandas as pd
import pytest

from src import data_loader

SPOT = 205.0
NEW_YORK = "America/New_York"


def make_raw_chain(expiry: pd.Timestamp, bid: float, ask: float) -> pd.DataFrame:
    """Eighteen raw rows: strikes 200 to 208, a call and a put at each."""
    return pd.DataFrame(
        [
            {
                "expiry": expiry,
                "strike": float(strike),
                "option_type": option_type,
                "bid": bid,
                "ask": ask,
                "volume": 10,
                "openInterest": 10,
            }
            for strike in range(200, 209)
            for option_type in ("call", "put")
        ]
    )


def expiry_in_30_days() -> pd.Timestamp:
    return pd.Timestamp.now().normalize() + pd.Timedelta(days=30)


@pytest.fixture
def cache_copy(tmp_path):
    """A temporary copy of the bundled chain."""
    return shutil.copy(data_loader.PARQUET_PATH, tmp_path / "options.parquet")


@pytest.fixture
def stub_fetch(monkeypatch):
    """Return a function that makes the loader fetch the given raw chain."""

    def install(raw: pd.DataFrame) -> None:
        ticker = SimpleNamespace(dividends=pd.Series(dtype=float))
        monkeypatch.setattr(data_loader, "fetch_raw_chain", lambda symbol: (ticker, raw, SPOT))
        monkeypatch.setattr(data_loader, "fetch_risk_free_rate", lambda: 0.04)

    return install


class FetchRequestedError(Exception):
    """Raised by the stub in place of a download."""


@pytest.fixture
def refuse_fetch(monkeypatch):
    """Make any download attempt raise, and any cache write do nothing."""

    def fetch(symbol):
        raise FetchRequestedError(symbol)

    monkeypatch.setattr(data_loader, "fetch_raw_chain", fetch)
    monkeypatch.setattr(data_loader, "save_parquet", lambda df, path=None: path)


# ---------------------------------------------------------------------------
# A fetch with no usable rows
# ---------------------------------------------------------------------------
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="when no fetched row survives cleaning, the empty chain is saved over the cached one",
)
def test_fetch_without_usable_rows_keeps_the_cache(cache_copy, stub_fetch):
    cached = data_loader.load_parquet(cache_copy)
    stub_fetch(make_raw_chain(expiry_in_30_days(), bid=0.0, ask=0.0))

    # The call may report the empty chain as an error; only the file matters here.
    with contextlib.suppress(ValueError, RuntimeError):
        data_loader.load_options("SPY", use_cache=False, cache_path=cache_copy)

    assert len(data_loader.load_parquet(cache_copy)) == len(cached)


def test_fetch_with_usable_rows_replaces_the_cache(cache_copy, stub_fetch):
    stub_fetch(make_raw_chain(expiry_in_30_days(), bid=1.0, ask=1.1))

    loaded = data_loader.load_options("SPY", use_cache=False, cache_path=cache_copy)

    assert loaded.spot == SPOT
    assert len(loaded.chains) == 18
    assert len(data_loader.load_parquet(cache_copy)) == 18


# ---------------------------------------------------------------------------
# A request for a symbol other than the cached one
# ---------------------------------------------------------------------------
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="the cached SPY chain is returned whatever symbol is asked for",
)
def test_other_symbol_does_not_get_the_cached_spy_chain(refuse_fetch):
    loaded = None
    with contextlib.suppress(FetchRequestedError, ValueError):
        loaded = data_loader.load_options("AAPL")

    cached = data_loader.load_parquet()
    assert loaded is None or not loaded.chains.equals(cached)


def test_spy_is_served_from_the_cache(refuse_fetch):
    loaded = data_loader.load_options("SPY")

    cached = data_loader.load_parquet()
    assert loaded.chains.equals(cached)
    assert loaded.spot == cached["S"].iloc[0]


# ---------------------------------------------------------------------------
# Days to expiry in the New York evening
# ---------------------------------------------------------------------------
def days_to_expiry_at(clock_time: str, freeze_clock) -> list[int]:
    """Days left, as cleaned at *clock_time*, for options expiring in 7 days."""
    now = pd.Timestamp(f"2026-03-05 {clock_time}", tz=NEW_YORK)
    raw = make_raw_chain(pd.Timestamp("2026-03-12"), bid=1.0, ask=1.1)
    freeze_clock(data_loader, now)
    cleaned = data_loader.clean_chain(raw, SPOT, 0.04, 0.0)
    return (cleaned["T"] * 365.25).round().astype(int).unique().tolist()


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="today is taken as the UTC date, so in the New York evening an option loses one day "
    "of maturity",
)
def test_days_to_expiry_in_the_new_york_evening(freeze_clock):
    assert days_to_expiry_at("19:30", freeze_clock) == [7]


def test_days_to_expiry_before_midnight_utc(freeze_clock):
    assert days_to_expiry_at("18:30", freeze_clock) == [7]
