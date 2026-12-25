"""Known defects in loading, caching and dating the options chain.

The network functions are replaced in every test, and the bundled Parquet file
is only read or copied.
"""

from __future__ import annotations

import contextlib

import pytest

from src import data_loader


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
