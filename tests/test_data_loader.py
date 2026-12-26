"""Tests for the Data Pipeline (Phase 1)."""

import shutil
from datetime import timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src import data_loader
from src.data_loader import (
    EmptyChainError,
    OptionsData,
    clean_chain,
    load_parquet,
    save_parquet,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_raw_chain(
    n_strikes: int = 10,
    spot: float = 500.0,
) -> pd.DataFrame:
    """Build a realistic-looking raw options chain DataFrame."""
    now = pd.Timestamp.now(tz=timezone.utc).normalize()

    expiries = [now + pd.Timedelta(days=d) for d in [1, 7, 30, 60, 90, 180]]

    rows = []
    for exp in expiries:
        for otype in ["call", "put"]:
            for i in range(n_strikes):
                K = spot * (0.85 + i * 0.03)
                mid = max(0.5, abs(spot - K) * 0.1 + np.random.uniform(0.1, 2.0))
                spread = mid * np.random.uniform(0.02, 0.30)
                rows.append(
                    {
                        "expiry": exp,
                        "strike": K,
                        "option_type": otype,
                        "bid": mid - spread / 2,
                        "ask": mid + spread / 2,
                        "volume": np.random.randint(0, 5000),
                        "openInterest": np.random.randint(0, 20000),
                    }
                )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# OptionsData dataclass
# ---------------------------------------------------------------------------
class TestOptionsData:
    def test_dataclass_fields(self):
        df = pd.DataFrame({"a": [1]})
        od = OptionsData(spot=500.0, risk_free=0.04, div_yield=0.01, chains=df)
        assert od.spot == 500.0
        assert od.risk_free == 0.04
        assert od.div_yield == 0.01
        assert len(od.chains) == 1


# ---------------------------------------------------------------------------
# clean_chain
# ---------------------------------------------------------------------------
class TestCleanChain:
    def test_filters_zero_volume(self):
        raw = _make_raw_chain()
        # Force all volume to zero → should be fully filtered out
        raw["volume"] = 0
        result = clean_chain(raw, 500.0, 0.04, 0.01)
        assert len(result) == 0

    def test_filters_near_expiry(self):
        raw = _make_raw_chain()
        result = clean_chain(raw, 500.0, 0.04, 0.01, min_dte_days=3)
        # The 1-day expiry rows should be removed
        min_T = result["T"].min()
        assert min_T >= 3 / 365.25

    def test_filters_deep_otm(self):
        raw = _make_raw_chain()
        raw["volume"] = 100
        raw["openInterest"] = 100
        raw.loc[raw.index[-1], "strike"] = 900.0
        result = clean_chain(raw, 500.0, 0.04, 0.01, max_log_moneyness=0.5)
        # The 20 rows of the 1-day expiry go as well
        assert len(result) == len(raw) - 21
        log_m = np.log(result["strike"] / 500.0)
        assert (log_m.abs() <= 0.5).all()

    def test_output_columns(self):
        raw = _make_raw_chain()
        # Ensure some rows survive
        raw["volume"] = 100
        raw["openInterest"] = 100
        result = clean_chain(raw, 500.0, 0.04, 0.01)
        expected_cols = {
            "expiry",
            "strike",
            "option_type",
            "mid_price",
            "bid",
            "ask",
            "volume",
            "open_interest",
            "S",
            "r",
            "q",
            "T",
            "low_confidence",
        }
        assert set(result.columns) == expected_cols

    def test_mid_price_positive(self):
        raw = _make_raw_chain()
        raw["volume"] = 100
        raw["openInterest"] = 100
        result = clean_chain(raw, 500.0, 0.04, 0.01)
        if len(result) > 0:
            assert (result["mid_price"] > 0).all()

    def test_low_confidence_flag(self):
        raw = _make_raw_chain(n_strikes=5)
        raw["volume"] = 100
        raw["openInterest"] = 100
        raw["ask"] = 1.05 * raw["bid"]
        # Make one row with a very wide spread
        raw.loc[raw.index[-1], "bid"] = 0.01
        raw.loc[raw.index[-1], "ask"] = 100.0
        result = clean_chain(raw, 500.0, 0.04, 0.01)
        assert result["low_confidence"].dtype == bool
        assert result.loc[result["low_confidence"], "ask"].tolist() == [100.0]

    def test_sorted_output(self):
        raw = _make_raw_chain()
        raw["volume"] = 100
        raw["openInterest"] = 100
        raw = raw.sample(frac=1.0, random_state=0)
        result = clean_chain(raw, 500.0, 0.04, 0.01)
        assert len(result) > 1
        # Should be sorted by expiry, option_type, strike
        is_sorted = (
            result[["expiry", "option_type", "strike"]].apply(tuple, axis=1).is_monotonic_increasing
        )
        assert is_sorted

    def test_S_r_q_columns(self):
        raw = _make_raw_chain()
        raw["volume"] = 100
        raw["openInterest"] = 100
        result = clean_chain(raw, 500.0, 0.04, 0.01)
        if len(result) > 0:
            assert (result["S"] == 500.0).all()
            assert (result["r"] == 0.04).all()
            assert (result["q"] == 0.01).all()

    def test_crossed_quotes_removed(self):
        """Rows where bid >= ask should be removed."""
        raw = _make_raw_chain(n_strikes=5)
        raw["volume"] = 100
        raw["openInterest"] = 100
        # Force crossed quote
        raw.loc[raw.index[-1], "bid"] = 10.0
        raw.loc[raw.index[-1], "ask"] = 5.0
        result = clean_chain(raw, 500.0, 0.04, 0.01)
        # The 10 rows of the 1-day expiry go as well
        assert len(result) == len(raw) - 11
        assert (result["bid"] < result["ask"]).all()


# ---------------------------------------------------------------------------
# Parquet I/O
# ---------------------------------------------------------------------------
class TestParquetIO:
    def test_roundtrip(self, tmp_path):
        df = pd.DataFrame(
            {
                "strike": [100.0, 110.0],
                "mid_price": [5.0, 3.0],
            }
        )
        path = tmp_path / "test.parquet"
        save_parquet(df, path)
        loaded = load_parquet(path)
        pd.testing.assert_frame_equal(df, loaded)

    def test_load_missing_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_parquet(tmp_path / "nonexistent.parquet")


# ---------------------------------------------------------------------------
# Loading, with the network functions replaced
# ---------------------------------------------------------------------------
NEW_YORK = "America/New_York"
SPOT = 205.0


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


# ---------------------------------------------------------------------------
# A fetch with no usable rows
# ---------------------------------------------------------------------------
def test_fetch_without_usable_rows_keeps_the_cache(cache_copy, stub_fetch):
    cached = data_loader.load_parquet(cache_copy)
    stub_fetch(make_raw_chain(expiry_in_30_days(), bid=0.0, ask=0.0))

    with pytest.raises(EmptyChainError, match="None of the 18 downloaded option rows for SPY"):
        data_loader.load_options("SPY", use_cache=False, cache_path=cache_copy)

    assert len(data_loader.load_parquet(cache_copy)) == len(cached)


def test_fetch_with_usable_rows_replaces_the_cache(cache_copy, stub_fetch):
    stub_fetch(make_raw_chain(expiry_in_30_days(), bid=1.0, ask=1.1))

    loaded = data_loader.load_options("SPY", use_cache=False, cache_path=cache_copy)

    assert loaded.spot == SPOT
    assert len(loaded.chains) == 18
    assert len(data_loader.load_parquet(cache_copy)) == 18


class FetchRequestedError(Exception):
    """Raised by the stub in place of a download."""


@pytest.fixture
def empty_cache(monkeypatch, tmp_path):
    """Point the download cache at an empty directory, and return it."""
    monkeypatch.setattr(data_loader, "CACHE_DIR", tmp_path / "cache")
    return tmp_path / "cache"


@pytest.fixture
def refuse_fetch(monkeypatch):
    """Make any download attempt raise."""

    def fetch(symbol):
        raise FetchRequestedError(symbol)

    monkeypatch.setattr(data_loader, "fetch_raw_chain", fetch)


# ---------------------------------------------------------------------------
# One cache file per symbol
# ---------------------------------------------------------------------------
def test_other_symbol_does_not_get_the_bundled_spy_chain(empty_cache, refuse_fetch):
    with pytest.raises(FetchRequestedError, match="AAPL"):
        data_loader.load_options("AAPL")


def test_spy_falls_back_to_the_bundled_chain(empty_cache, refuse_fetch):
    loaded = data_loader.load_options("SPY")

    bundled = data_loader.load_parquet()
    assert loaded.chains.equals(bundled)
    assert loaded.spot == bundled["S"].iloc[0]


@pytest.mark.parametrize("symbol", ["AAPL", "SPY"])
def test_download_is_cached_under_its_symbol(symbol, empty_cache, stub_fetch):
    bundled = data_loader.PARQUET_PATH.read_bytes()
    stub_fetch(make_raw_chain(expiry_in_30_days(), bid=1.0, ask=1.1))

    data_loader.load_options(symbol, use_cache=False)

    assert [path.name for path in empty_cache.iterdir()] == [f"{symbol}_options.parquet"]
    assert data_loader.load_options(symbol).spot == SPOT
    assert data_loader.PARQUET_PATH.read_bytes() == bundled


@pytest.mark.parametrize("symbol", ["spx", "../../spy", "BRK/B", ".."])
def test_cache_file_stays_in_the_cache_directory(symbol, empty_cache):
    assert data_loader.cache_path_for(symbol).resolve().parent == empty_cache.resolve()


def test_index_and_its_caret_form_share_a_cache_file():
    assert data_loader.cache_path_for("SPX") == data_loader.cache_path_for("^spx")


def test_bundled_chain_is_not_a_save_target(monkeypatch, tmp_path):
    bundled = tmp_path / "bundled.parquet"
    monkeypatch.setattr(data_loader, "PARQUET_PATH", bundled)

    with pytest.raises(ValueError, match="is the bundled chain"):
        save_parquet(pd.DataFrame({"strike": [100.0]}), bundled)
    assert not bundled.exists()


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


def test_days_to_expiry_in_the_new_york_evening(freeze_clock):
    assert days_to_expiry_at("19:30", freeze_clock) == [7]


def test_days_to_expiry_before_midnight_utc(freeze_clock):
    assert days_to_expiry_at("18:30", freeze_clock) == [7]


# ---------------------------------------------------------------------------
# Index symbols
# ---------------------------------------------------------------------------
# Spot price and one listed strike range per Yahoo symbol, read on 2026-12-25.
# The S&P 500 and the Dow Jones average also have a symbol without options.
INDEX_LISTINGS = {
    "^SPX": (7430.93, (2200.0, 7310.0, 10000.0)),
    "^GSPC": (7430.93, ()),
    "^NDX": (28003.51, (7000.0, 28075.0, 40000.0)),
    "^RUT": (2701.40, (1250.0, 2745.0, 3700.0)),
    "^DJX": (505.39, (475.0, 507.5, 530.0)),
    "^DJI": (50539.15, ()),
    "^VIX": (14.82, (10.0, 29.5, 200.0)),
}


@pytest.mark.parametrize("symbol", sorted(data_loader._TICKER_ALIASES))
def test_index_symbol_gives_a_spot_among_its_listed_strikes(monkeypatch, symbol):
    def ticker(yahoo_symbol):
        price, strikes = INDEX_LISTINGS[yahoo_symbol]
        quotes = pd.DataFrame({"strike": strikes})
        return SimpleNamespace(
            fast_info={"lastPrice": price},
            options=("2027-01-15",) if strikes else (),
            option_chain=lambda expiry: SimpleNamespace(calls=quotes, puts=quotes),
        )

    monkeypatch.setattr(data_loader.yf, "Ticker", ticker)

    _, chain, spot = data_loader.fetch_raw_chain(symbol)

    assert chain["strike"].min() < spot < chain["strike"].max()
