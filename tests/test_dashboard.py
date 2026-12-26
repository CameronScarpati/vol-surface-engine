"""Tests for the dashboard panels and the placeholder data.

Streamlit is replaced by a recorder where a panel is rendered, so the tests read
the table or figure the panel would show.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.components import (
    delta_smile,
    local_vol,
    term_structure,
)
from src import data_loader
from tests import conftest
from tests.conftest import DIV_YIELD, RISK_FREE, make_synthetic_chain

APP_PATH = Path(__file__).resolve().parent.parent / "dashboard" / "app.py"

SPOT = 100.0


def make_slices(days: list[int], levels: list[float], b: float, rho: float = 0.0) -> pd.DataFrame:
    """Slices with the given maturities, variance levels and skew."""
    return pd.DataFrame(
        {
            "expiry": [str(i) for i in range(len(days))],
            "T": np.array(days) / 365.25,
            "a": levels,
            "b": b,
            "rho": rho,
            "m": 0.0,
            "sigma": 0.1,
        }
    )


@pytest.fixture
def record(monkeypatch) -> Callable[..., MagicMock]:
    """Return a function that puts a recorder in place of Streamlit in one module.

    Selections take their first option, or *choice* when it is given.
    """

    def install(module, choice: str | None = None) -> MagicMock:
        def select(label, options, **kwargs):
            return choice or options[0]

        def columns(spec):
            return [recorder] * (spec if isinstance(spec, int) else len(spec))

        recorder = MagicMock()
        recorder.radio.side_effect = select
        recorder.selectbox.side_effect = select
        recorder.columns.side_effect = columns
        monkeypatch.setattr(module, "st", recorder)
        return recorder

    return install


# ---------------------------------------------------------------------------
# Mispricing table
# ---------------------------------------------------------------------------
def shown_mispricings(recorder: MagicMock, strikes: list[float], ivs: list[float]) -> pd.DataFrame:
    """The table shown for a 90-day put and call, given a flat 20% fit."""
    T = 90 / 365.25
    chain = pd.DataFrame(
        {
            "strike": strikes,
            "option_type": ["put", "call"],
            "iv": ivs,
            "bid": [1.0, 1.0],
            "ask": [1.1, 1.1],
            "S": SPOT,
            "r": 0.0,
            "q": 0.0,
            "T": T,
        }
    )
    slices = make_slices([90], [0.04 * T], b=1e-9)
    term_structure.render_mispricing_table(chain, slices, SPOT, 0.0, 0.0)
    return recorder.dataframe.call_args.args[0].data


@pytest.fixture
def mispricing_table(record) -> pd.DataFrame:
    """The table shown for one option above and one below the fit."""
    shown = shown_mispricings(record(term_structure), [95.0, 105.0], [0.23, 0.19])
    return shown.set_index("strike")


def test_option_above_the_fit_is_labelled_rich(mispricing_table):
    labels = mispricing_table["direction"].str.split().str[0]

    assert labels.to_dict() == {95.0: "RICH", 105.0: "CHEAP"}


def test_mispricing_table_ranks_signed_residuals_by_size(mispricing_table):
    assert mispricing_table.index.tolist() == [95.0, 105.0]
    assert mispricing_table["residual"].tolist() == pytest.approx([0.03, -0.01], abs=1e-6)


def test_call_and_put_at_the_money_have_opposite_deltas(record):
    shown = shown_mispricings(record(term_structure), [SPOT, SPOT], [0.23, 0.19])

    deltas = shown.set_index("option_type")["delta"].to_dict()
    assert deltas == pytest.approx({"call": 0.5, "put": -0.5}, abs=0.03)


# ---------------------------------------------------------------------------
# Delta-space smile
# ---------------------------------------------------------------------------
@pytest.fixture
def delta_markers(record) -> dict[str, float]:
    """Position on the call-delta axis of each labelled vertical line."""
    recorder = record(delta_smile)
    slices = make_slices([90], [0.01], b=0.01)
    delta_smile.render_delta_smile(pd.DataFrame(), slices, SPOT, 0.0, 0.0)
    figure = recorder.plotly_chart.call_args.args[0]
    assert figure.layout.xaxis.title.text == "Call Delta"
    return {note.text: note.x for note in figure.layout.annotations}


def test_25_delta_markers_sit_at_their_call_delta(delta_markers):
    # With no dividends a put delta of -0.25 is a call delta of 0.75.
    positions = {"put": delta_markers["25Δ Put"], "call": delta_markers["25Δ Call"]}

    assert positions == pytest.approx({"put": 0.75, "call": 0.25}, abs=0.02)


def test_at_the_money_marker_sits_at_half(delta_markers):
    assert delta_markers["ATM"] == pytest.approx(0.50, abs=0.02)


# ---------------------------------------------------------------------------
# Local volatility
# ---------------------------------------------------------------------------
def local_vol_grid(levels: list[float]) -> np.ndarray:
    """Local volatility on six maturities, one row per maturity."""
    slices = make_slices([30, 90, 180, 270, 365, 450], levels, b=1e-4)
    k_grid = np.linspace(-0.2, 0.2, 80)
    return local_vol._compute_local_vol(k_grid, slices["T"].to_numpy(), slices, SPOT, 0.0, 0.0)[2]


def test_local_vol_is_nan_where_total_variance_falls():
    # Total variance falls from 180 to 365 days, so the 270-day row has no value.
    row_270_days = local_vol_grid([0.01, 0.02, 0.03, 0.025, 0.02, 0.04])[3]

    assert np.isnan(row_270_days).all()


def test_local_vol_is_the_flat_volatility_where_total_variance_grows_evenly():
    levels = [0.04 * days / 365.25 for days in (30, 90, 180, 270, 365, 450)]

    assert local_vol_grid(levels) == pytest.approx(0.20, abs=0.005)


# ---------------------------------------------------------------------------
# Placeholder data
# ---------------------------------------------------------------------------
TODAY = pd.Timestamp("2026-03-05")


@pytest.fixture
def placeholder_chain(monkeypatch) -> Callable[[pd.Timestamp], pd.DataFrame]:
    """Return a function that gives the placeholder quotes of a date, unfitted."""
    from dashboard import app

    monkeypatch.setattr(app, "build_surface", lambda chain, *market: chain)
    return inspect.unwrap(app._generate_placeholder)


@pytest.fixture
def placeholder_days(placeholder_chain) -> list[int]:
    """Days from today to each placeholder expiry."""
    return [(expiry - TODAY).days for expiry in placeholder_chain(TODAY)["expiry"].unique()]


def test_short_placeholder_expiries_are_dated_their_stated_days_ahead(placeholder_days):
    assert placeholder_days[:2] == [7, 14]


def test_longer_placeholder_expiries_are_dated_their_stated_days_ahead(placeholder_days):
    assert placeholder_days[2:] == [30, 60, 90, 120, 180, 270, 365]


def test_placeholder_expiries_move_with_the_date(placeholder_chain):
    later = TODAY + pd.Timedelta(days=10)

    first = placeholder_chain(TODAY)["expiry"].unique()
    second = placeholder_chain(later)["expiry"].unique()

    assert [(b - a).days for a, b in zip(first, second, strict=True)] == [10] * 9


def test_placeholder_maturity_agrees_with_the_expiry_date(placeholder_chain):
    chain = placeholder_chain(TODAY)

    days = (chain["expiry"] - TODAY).dt.days
    assert (chain["T"] * 365.25).to_numpy() == pytest.approx(days.to_numpy())


def test_placeholder_mid_prices_lie_between_bid_and_ask(placeholder_chain):
    chain = placeholder_chain(TODAY)

    assert (chain["bid"] <= chain["mid_price"]).all()
    assert (chain["mid_price"] <= chain["ask"]).all()


# ---------------------------------------------------------------------------
# A live chain that cannot be loaded or fitted
# ---------------------------------------------------------------------------
def test_page_shows_the_demo_surface_when_the_download_fails(monkeypatch):
    def fail(*args, **kwargs):
        raise ConnectionError("no answer")

    monkeypatch.setattr(data_loader, "load_options", fail)
    app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()

    app.sidebar.radio[0].set_value("Live (yfinance)").run()

    assert app.error[0].value == "Failed to load live data: no answer"
    spot = next(metric for metric in app.metric if metric.label == "Spot")
    assert spot.value == "$585.00"


def test_live_chain_with_too_few_strikes_shows_the_named_error(monkeypatch):
    chain = make_synthetic_chain(dte_days=[30, 90], n_strikes=4)
    options = SimpleNamespace(
        chains=chain, spot=conftest.SPOT, risk_free=RISK_FREE, div_yield=DIV_YIELD
    )
    monkeypatch.setattr(data_loader, "load_options", lambda *args, **kwargs: options)
    app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()

    app.sidebar.radio[0].set_value("Live (yfinance)").run()

    assert not app.exception
    assert app.error[0].value.startswith("Failed to load live data: No SVI slice could be fitted: ")
