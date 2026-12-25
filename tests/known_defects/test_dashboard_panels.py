"""Known defects in the dashboard panels and the placeholder data.

Streamlit is replaced by a recorder where a panel is rendered, so the tests read
the table or figure the panel would show.
"""

from __future__ import annotations

import inspect
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from dashboard.components import delta_smile, local_vol, term_structure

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
# Mispricing table
# ---------------------------------------------------------------------------
@pytest.fixture
def mispricing_table(monkeypatch) -> pd.DataFrame:
    """The table shown for one option above and one below a flat 20% fit."""
    T = 90 / 365.25
    chain = pd.DataFrame(
        {
            "strike": [95.0, 105.0],
            "option_type": ["put", "call"],
            "iv": [0.23, 0.19],
            "bid": [1.0, 1.0],
            "ask": [1.1, 1.1],
            "S": SPOT,
            "r": 0.0,
            "q": 0.0,
            "T": T,
        }
    )
    recorder = MagicMock()
    monkeypatch.setattr(term_structure, "st", recorder)
    slices = make_slices([90], [0.04 * T], b=1e-9)
    term_structure.render_mispricing_table(chain, slices, SPOT, 0.0, 0.0)
    shown = recorder.dataframe.call_args.args[0]
    return shown.data.set_index("strike")


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="the mispricing table labels an option whose market volatility is above the fit CHEAP "
    "and one below the fit RICH",
)
def test_option_above_the_fit_is_labelled_rich(mispricing_table):
    labels = mispricing_table["direction"].str.split().str[0]

    assert labels.to_dict() == {95.0: "RICH", 105.0: "CHEAP"}


def test_mispricing_table_ranks_signed_residuals_by_size(mispricing_table):
    assert mispricing_table.index.tolist() == [95.0, 105.0]
    assert mispricing_table["residual"].tolist() == pytest.approx([0.03, -0.01], abs=1e-6)


# ---------------------------------------------------------------------------
# Delta-space smile
# ---------------------------------------------------------------------------
@pytest.fixture
def delta_markers(monkeypatch) -> dict[str, float]:
    """Position on the call-delta axis of each labelled vertical line."""
    recorder = MagicMock()
    monkeypatch.setattr(delta_smile, "st", recorder)
    slices = make_slices([90], [0.01], b=0.01)
    delta_smile.render_delta_smile(pd.DataFrame(), slices, SPOT, 0.0, 0.0)
    figure = recorder.plotly_chart.call_args.args[0]
    assert figure.layout.xaxis.title.text == "Call Delta"
    return {note.text: note.x for note in figure.layout.annotations}


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="on the call-delta axis the 25-delta put marker is drawn at 0.25 and the 25-delta "
    "call marker at 0.75, the reverse of where those options lie",
)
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


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="where total variance falls with maturity local volatility is undefined, but the "
    "smoother fills those cells from their neighbours and returns them as ordinary values",
)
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
