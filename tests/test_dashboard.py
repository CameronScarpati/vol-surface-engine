"""Tests for the dashboard panels and the placeholder data.

Streamlit is replaced by a recorder where a panel is rendered, so the tests read
the table or figure the panel would show.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterator
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from scipy.stats import norm
from streamlit.testing.v1 import AppTest

from dashboard.components import (
    arbitrage_diag,
    delta_smile,
    greeks,
    local_vol,
    residual_heatmap,
    smile_slice,
    surface_3d,
    term_structure,
)
from dashboard.components.helpers import quoted_k_range
from src import data_loader
from src.arbitrage import ArbitrageDiagnostics, durrleman_condition, generate_diagnostics
from src.svi_fitter import SVIParams, svi_total_variance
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


def make_skewed_slices(days: list[int]) -> pd.DataFrame:
    """Slices of one skewed smile, near 20% at the money, whose total variance grows evenly."""
    years = np.array(days) / 365.25
    slices = make_slices(days, list(0.03 * years), b=0.0, rho=-0.5)
    slices["b"] = 0.12 * years
    return slices


def make_quotes(slices: pd.DataFrame, k_max: float = 0.8) -> pd.DataFrame:
    """Two quotes per slice, at log-moneyness -*k_max* and *k_max*, without interest or dividends."""
    strikes = [SPOT * np.exp(-k_max), SPOT * np.exp(k_max)]
    return pd.concat(pd.DataFrame({"strike": strikes, "iv": 0.2, "T": T}) for T in slices["T"])


def fitted_iv(slices: pd.DataFrame, i: int, k: np.ndarray | float) -> np.ndarray:
    """Implied volatility of the i-th slice at log-moneyness *k*."""
    row = slices.iloc[i]
    w = svi_total_variance(k, row["a"], row["b"], row["rho"], row["m"], row["sigma"])
    return np.sqrt(w / row["T"])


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
        recorder.tabs.side_effect = columns
        monkeypatch.setattr(module, "st", recorder)
        return recorder

    return install


# ---------------------------------------------------------------------------
# Lines of the expiry charts
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n_lines", [2, 9, 20])
@pytest.mark.parametrize("module", [delta_smile, greeks, local_vol, arbitrage_diag])
def test_expiry_lines_differ_in_color_and_neighbours_in_dash(record, module, n_lines):
    slices = make_skewed_slices([30 * (i + 1) for i in range(n_lines)])
    recorder = record(module)
    if module is arbitrage_diag:
        diagnostics = SimpleNamespace(butterfly_free={}, butterfly_violations={})
        arbitrage_diag._render_butterfly(slices, diagnostics)
    else:
        render = {
            delta_smile: delta_smile.render_delta_smile,
            greeks: greeks.render_greeks,
            local_vol: local_vol.render_local_vol,
        }[module]
        render(make_quotes(slices), slices, SPOT, 0.0, 0.0)

    lines = [trace.line for trace in recorder.plotly_chart.call_args.args[0].data]

    # The local volatility chart shows eight expiries at most.
    assert len(lines) == (min(n_lines, 8) if module is local_vol else n_lines)
    assert len({line.color for line in lines}) == len(lines)
    dashes = [line.dash for line in lines]
    assert all(a != b for a, b in pairwise(dashes))


# ---------------------------------------------------------------------------
# 3D surface
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("view", ["SVI-fitted", "Market IV", "Residual (Market − Fitted)"])
def test_every_point_lies_inside_the_vertical_axis(record, view):
    slices = make_skewed_slices([30, 90, 180])
    k = np.linspace(-0.2, 0.2, 21)
    chain = pd.concat(
        pd.DataFrame({"strike": SPOT * np.exp(k), "iv": fitted_iv(slices, i, k), "T": T})
        for i, T in enumerate(slices["T"])
    ).reset_index(drop=True)
    chain.loc[0, "iv"] = 1.5
    recorder = record(surface_3d, choice=view)

    surface_3d.render_surface_3d(chain, slices, SPOT, 0.0, 0.0)

    figure = recorder.plotly_chart.call_args.args[0]
    lo, hi = figure.layout.scene.zaxis.range
    for trace in figure.data:
        z = np.asarray(trace.z, dtype=float)
        assert lo < np.nanmin(z) and np.nanmax(z) < hi


# ---------------------------------------------------------------------------
# Residual heatmap
# ---------------------------------------------------------------------------
def test_heatmap_cell_shows_its_largest_residual(record):
    T = 90 / 365.25
    chain = pd.DataFrame(
        {"strike": 100.0, "iv": [0.21, 0.17, 0.22], "S": SPOT, "r": 0.0, "q": 0.0, "T": T}
    )
    recorder = record(residual_heatmap)
    slices = make_slices([90], [0.04 * T], b=1e-9)

    residual_heatmap.render_residual_heatmap(chain, slices, SPOT, 0.0, 0.0)

    heatmap = recorder.plotly_chart.call_args.args[0].data[0]
    assert np.asarray(heatmap.z) == pytest.approx(np.array([[-0.03]]), abs=1e-6)
    assert "Largest residual" in heatmap.hovertemplate


# ---------------------------------------------------------------------------
# Smile slice
# ---------------------------------------------------------------------------
def test_undefined_r_squared_is_shown_as_a_dash(record):
    slices = make_skewed_slices([90]).assign(r_squared=np.nan, rmse=0.0, max_abs_error=0.0)
    chain = pd.DataFrame({"strike": [95.0, 105.0], "iv": 0.2, "T": slices["T"].iloc[0]})
    recorder = record(smile_slice)

    smile_slice.render_smile_slices(chain, slices, SPOT, 0.0, 0.0)

    assert "R² -  \n" in recorder.markdown.call_args.args[0]


# ---------------------------------------------------------------------------
# Term structure
# ---------------------------------------------------------------------------
def test_market_atm_markers_lie_on_the_line_of_an_exact_fit(record):
    r, q = 0.05, 0.0
    slices = make_skewed_slices([180, 365])
    strikes = np.arange(80.0, 121.0)
    chain = pd.concat(
        pd.DataFrame(
            {
                "strike": strikes,
                "iv": fitted_iv(slices, i, np.log(strikes / SPOT) - (r - q) * T),
                "S": SPOT,
                "r": r,
                "q": q,
                "T": T,
            }
        )
        for i, T in enumerate(slices["T"])
    )
    recorder = record(term_structure)

    term_structure.render_term_structure(chain, slices)

    line, markers = recorder.plotly_chart.call_args_list[0].args[0].data
    assert list(markers.y) == pytest.approx(list(line.y), abs=0.002)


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
    delta_smile.render_delta_smile(make_quotes(slices), slices, SPOT, 0.0, 0.0)
    figure = recorder.plotly_chart.call_args.args[0]
    assert figure.layout.xaxis.title.text == "Call Delta"
    return {note.text: note.x for note in figure.layout.annotations}


def test_25_delta_markers_sit_at_their_call_delta(delta_markers):
    # With no dividends a put delta of -0.25 is a call delta of 0.75.
    positions = {"put": delta_markers["25Δ Put"], "call": delta_markers["25Δ Call"]}

    assert positions == pytest.approx({"put": 0.75, "call": 0.25}, abs=0.02)


def test_at_the_money_marker_sits_at_half(delta_markers):
    assert delta_markers["ATM"] == pytest.approx(0.50, abs=0.02)


def test_25_delta_strikes_have_a_delta_of_a_quarter():
    r, q = 0.0435, 0.013
    slices = make_skewed_slices([7, 14, 30, 60, 90, 180, 365])

    for i, row in slices.iterrows():
        T = row["T"]
        k = np.array(delta_smile._delta_pillars(row, SPOT, r, q))
        total_vol = fitted_iv(slices, i, k) * np.sqrt(T)
        d1 = -k / total_vol + total_vol / 2.0
        put_delta = -np.exp(-q * T) * norm.cdf(-d1[0])
        call_delta = np.exp(-q * T) * norm.cdf(d1[1])

        assert k[0] < 0.0 < k[1]
        assert (put_delta, call_delta) == pytest.approx((-0.25, 0.25), abs=0.005)


def test_skew_table_agrees_with_the_plotted_smile(record):
    days = [7, 30, 90, 365]
    recorder = record(delta_smile)
    slices = make_skewed_slices(days)

    delta_smile.render_delta_smile(make_quotes(slices, k_max=0.4), slices, SPOT, 0.0, 0.0)

    table = recorder.dataframe.call_args.args[0]
    assert list(table) == ["DTE", "ATM IV", "25Δ RR", "25Δ BF", "25Δ Put IV", "25Δ Call IV"]
    assert table["DTE"].tolist() == days
    shown = table.drop(columns="DTE").apply(lambda column: column.str.rstrip("%").astype(float))
    lines = recorder.plotly_chart.call_args.args[0].data
    # Delta falls along each line; np.interp needs it rising.
    call_iv, put_iv = np.transpose(
        [100 * np.interp([0.25, 0.75], line.x[::-1], line.y[::-1]) for line in lines]
    )
    assert shown["25Δ Put IV"].tolist() == pytest.approx(put_iv, abs=0.02)
    assert shown["25Δ Call IV"].tolist() == pytest.approx(call_iv, abs=0.02)
    assert shown["25Δ RR"].tolist() == pytest.approx(call_iv - put_iv, abs=0.04)
    butterfly = (call_iv + put_iv) / 2 - shown["ATM IV"]
    assert shown["25Δ BF"].tolist() == pytest.approx(butterfly.tolist(), abs=0.04)


def test_expiry_that_never_reaches_25_delta_shows_dashes(record):
    # At a total variance of 2.5 the call delta is 0.79 at the forward and still
    # 0.56 at k = 1.
    recorder = record(delta_smile)
    slices = make_slices([365], [2.5], b=1e-9)

    delta_smile.render_delta_smile(make_quotes(slices), slices, SPOT, 0.0, 0.0)

    row = recorder.dataframe.call_args.args[0].iloc[0]
    assert row.filter(like="25Δ").tolist() == ["-"] * 4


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


def test_unsmoothed_local_variance_is_the_variance_growth_over_g(monkeypatch):
    monkeypatch.setattr(local_vol, "gaussian_filter", lambda values, sigma: values)
    days = [30, 90, 180, 270, 365]
    slices = make_skewed_slices(days)
    k = np.linspace(-0.2, 0.2, 80)

    shown = local_vol._compute_local_vol(k, slices["T"].to_numpy(), slices, SPOT, 0.0, 0.0)[2]

    # Total variance is proportional to maturity, so dw/dT is w / T.
    for i, row in slices.iterrows():
        params = SVIParams(**row[["a", "b", "rho", "m", "sigma"]].astype(float))
        expected = fitted_iv(slices, i, k) / np.sqrt(durrleman_condition(k, params))
        assert shown[i] == pytest.approx(expected, rel=1e-6)


# ---------------------------------------------------------------------------
# Strikes beyond the quotes
# ---------------------------------------------------------------------------
def make_steep_wing_slices() -> pd.DataFrame:
    """Slices whose call wing turns up beyond k = 0.15, so steeply that delta rises again."""
    slices = make_skewed_slices([30, 90, 180])
    return slices.assign(a=slices["a"] - 0.002, b=2.0, rho=0.99, m=0.25, sigma=0.02)


def test_a_quote_without_an_implied_volatility_does_not_widen_the_quoted_range():
    chain = pd.DataFrame({"T": 0.5, "strike": [90.0, 110.0, 150.0], "iv": [0.2, 0.2, np.nan]})

    assert quoted_k_range(chain, 0.5, 100.0) == pytest.approx((np.log(0.9), np.log(1.1)))


def test_delta_smile_is_drawn_over_the_quoted_strikes(record):
    recorder = record(delta_smile)
    slices = make_steep_wing_slices()

    delta_smile.render_delta_smile(make_quotes(slices, k_max=0.15), slices, SPOT, 0.0, 0.0)

    for line in recorder.plotly_chart.call_args.args[0].data:
        assert (np.diff(line.x) < 0.0).all()


@pytest.mark.parametrize(("far_quotes", "lines"), [(["30d"], 1), (["30d", "90d"], 0)])
def test_delta_smile_names_the_expiries_it_cannot_draw(record, far_quotes, lines):
    recorder = record(delta_smile)
    slices = make_skewed_slices([30, 90])
    chain = make_quotes(slices, k_max=0.15)
    for T in slices["T"].iloc[: len(far_quotes)]:
        chain.loc[chain["T"] == T, "strike"] = [SPOT * 0.55, SPOT * 0.65]

    delta_smile.render_delta_smile(chain, slices, SPOT, 0.0, 0.0)

    assert recorder.caption.call_args_list[0].args[0].endswith(f": {', '.join(far_quotes)}.")
    assert sum(len(call.args[0].data) for call in recorder.plotly_chart.call_args_list) == lines
    assert recorder.plotly_chart.called == bool(lines)


def test_greeks_are_drawn_over_the_quoted_strikes(record):
    recorder = record(greeks)
    slices = make_steep_wing_slices()
    chain = make_quotes(slices, k_max=0.15)
    chain.loc[chain["T"] == slices["T"].iloc[2], "strike"] = [SPOT * 0.7, SPOT * 1.4]

    greeks.render_greeks(chain, slices, SPOT, 0.0, 0.0)

    surface, lines = (call.args[0].data for call in recorder.plotly_chart.call_args_list)
    assert np.array_equal(surface[0].x, [line.x for line in lines])
    for line, (_, quotes) in zip(lines, chain.groupby("T"), strict=True):
        assert line.x == pytest.approx(np.linspace(*quotes["strike"].agg(["min", "max"]), 80))
        assert np.isfinite(line.y).all()
    for line in lines[:2]:
        assert (np.diff(line.y) < 0.0).all()


def test_local_vol_is_blank_beyond_the_quotes_it_is_computed_from(record):
    slices = make_skewed_slices([30, 90, 180, 365])
    chain = make_quotes(slices)
    chain.loc[chain["T"] == slices["T"].iloc[0], "strike"] = [
        SPOT * np.exp(-0.1),
        SPOT * np.exp(0.1),
    ]
    recorder = record(local_vol)

    local_vol.render_local_vol(chain, slices, SPOT, 0.0, 0.0)

    surface = recorder.plotly_chart.call_args_list[0].args[0].data[0]
    widest = [
        np.abs(np.log(x[np.isfinite(z)] / SPOT)).max()
        for x, z in zip(surface.x, surface.z, strict=True)
    ]
    # The 90-day row reads the 30-day slice for its slope in maturity.
    assert max(widest[:2]) <= 0.1
    assert widest[2:] == pytest.approx([0.2, 0.2])


def test_local_vol_warns_when_only_single_cells_are_left(record):
    recorder = record(local_vol)
    slices = make_skewed_slices([60, 120])
    chain = make_quotes(slices)
    # The grid has one point between these two quotes.
    chain.loc[chain["T"] == slices["T"].iloc[0], "strike"] = [SPOT * 1.001, SPOT * 1.004]

    local_vol.render_local_vol(chain, slices, SPOT, 0.0, 0.0)

    recorder.warning.assert_called_once()
    recorder.plotly_chart.assert_not_called()


def test_blanking_beyond_the_quotes_leaves_the_other_cells_as_they_are():
    slices = make_skewed_slices([30, 90, 180, 365])
    k = np.linspace(-0.2, 0.2, 80)
    args = (k, slices["T"].to_numpy(), slices, SPOT, 0.0, 0.0)
    everywhere = local_vol._compute_local_vol(*args)[2]

    quoted_k = np.array([[-0.2, 0.2], [-0.2, 0.2], [-0.1, 0.1], [-0.2, 0.2]])

    shown = local_vol._compute_local_vol(*args, quoted_k)[2]

    # The 90- and the 365-day row read the 180-day slice for their slope in maturity.
    drawn = np.isfinite(shown)
    assert drawn.sum(axis=1).tolist() == [80, 40, 40, 40]
    assert shown[drawn] == pytest.approx(everywhere[drawn], rel=1e-12)


def test_local_vol_line_has_a_gap_where_the_surface_has_one(record, monkeypatch):
    compute = local_vol._compute_local_vol

    def with_gap(*args):
        strikes, maturities, values = compute(*args)
        values[:, 40:45] = np.nan
        return strikes, maturities, values

    monkeypatch.setattr(local_vol, "_compute_local_vol", with_gap)
    slices = make_skewed_slices([30, 90, 180])
    recorder = record(local_vol)

    local_vol.render_local_vol(make_quotes(slices), slices, SPOT, 0.0, 0.0)

    for line in recorder.plotly_chart.call_args.args[0].data:
        assert np.flatnonzero(np.isnan(line.y)).tolist() == [40, 41, 42, 43, 44]


# ---------------------------------------------------------------------------
# Arbitrage diagnostics
# ---------------------------------------------------------------------------
def shown_diagnostics(
    recorder: MagicMock, slices: pd.DataFrame, diagnostics: Any
) -> tuple[str, str, pd.DataFrame]:
    """Kind and text of the only status line, and the table of the butterfly tab."""
    arbitrage_diag.render_arbitrage_diagnostics(slices, diagnostics)
    messages = [
        call for call in recorder.method_calls if call[0] in ("error", "success", "warning")
    ]
    # The calendar tab adds one line of its own. Any other line would stand next
    # to the status line and could contradict it.
    assert len(messages) == 2
    kind, (text,), _ = messages[0]
    return kind, text, recorder.dataframe.call_args_list[0].args[0]


def test_steep_wing_beyond_the_plotted_strikes_is_flagged(record):
    slices = make_slices([30, 90], [0.02, 0.5], b=0.1)
    # The right wing has slope 1.25 * 1.8 = 2.25 and g(k) < 0 only from k = 0.64.
    slices.loc[0, ["b", "rho", "m", "sigma"]] = [1.25, 0.8, 0.5, 0.2]

    kind, text, table = shown_diagnostics(
        record(arbitrage_diag), slices, generate_diagnostics(slices)
    )

    assert kind == "error"
    assert text.startswith("Violations flagged by the wing slope check;")
    assert table["Status"].tolist() == ["PASS", "PASS"]
    assert table["Wing status"].tolist() == ["FAIL", "PASS"]
    slopes = table["Wing slopes (left / right)"].tolist()
    assert slopes == ["0.2500 / 2.2500", "0.1000 / 0.1000"]


def test_success_is_shown_when_every_check_passes(record):
    slices = make_skewed_slices([30, 90])

    kind, text, table = shown_diagnostics(
        record(arbitrage_diag), slices, generate_diagnostics(slices)
    )

    assert kind == "success"
    assert text == "No arbitrage violations detected (butterfly + wing slopes + calendar)"
    assert table["Wing status"].tolist() == ["PASS", "PASS"]


def test_tab_and_caption_explain_the_wing_check(record):
    recorder = record(arbitrage_diag)
    slices = make_skewed_slices([30, 90])

    arbitrage_diag.render_arbitrage_diagnostics(slices, generate_diagnostics(slices))

    assert recorder.tabs.call_args.args[0][0] == "Butterfly (Durrleman + wing slopes)"
    caption = recorder.caption.call_args_list[0].args[0]
    assert "Status and the ✓ or ✗ in the legend cover the strikes shown." in caption
    assert "with a slope above 2 (Lee 2004), g(k) is negative far enough out" in caption


@pytest.mark.parametrize(
    ("butterfly", "wings", "calendar", "checks"),
    [
        (False, True, True, "butterfly check"),
        (True, False, True, "wing slope check"),
        (True, True, False, "calendar spread check"),
        (True, False, False, "wing slope and calendar spread checks"),
        (False, False, False, "butterfly, wing slope and calendar spread checks"),
    ],
)
def test_status_line_names_the_failing_checks(record, butterfly, wings, calendar, checks):
    diagnostics = ArbitrageDiagnostics(
        butterfly_free={"0": True, "1": butterfly},
        calendar_free=calendar,
        wings_within_bound={"0": True, "1": wings},
    )

    recorder = record(arbitrage_diag)

    kind, text, table = shown_diagnostics(recorder, make_skewed_slices([30, 90]), diagnostics)

    assert kind == "error"
    assert text == f"Violations flagged by the {checks}; details in the matching tab below"
    assert table["Status"].tolist() == ["PASS", "PASS" if butterfly else "FAIL"]
    assert table["Wing status"].tolist() == ["PASS", "PASS" if wings else "FAIL"]
    lines = recorder.plotly_chart.call_args_list[0].args[0].data
    assert [line.name for line in lines] == ["30d ✓", f"90d {'✓' if butterfly else '✗'}"]


@pytest.mark.parametrize(
    ("fields", "first_row"),
    [
        ({}, ["-", "-"]),
        ({"wing_slopes": {}, "wings_within_bound": {}}, ["-", "-"]),
        (
            {"wing_slopes": {"0": (0.25, 1.5)}, "wings_within_bound": {"0": True}},
            ["PASS", "0.2500 / 1.5000"],
        ),
    ],
)
def test_wing_check_that_did_not_run_is_not_shown_as_passed(record, fields, first_row):
    diagnostics = SimpleNamespace(
        butterfly_free={"0": True, "1": True},
        calendar_free=True,
        butterfly_violations={},
        calendar_violation_expiries=[],
        **fields,
    )

    kind, text, table = shown_diagnostics(
        record(arbitrage_diag), make_skewed_slices([30, 90]), diagnostics
    )

    assert kind == "warning"
    assert text.endswith("the wing slopes were not checked")
    wing_columns = table[["Wing status", "Wing slopes (left / right)"]]
    assert wing_columns.to_numpy().tolist() == [first_row, ["-", "-"]]


def test_empty_report_is_not_shown_as_passed(record):
    recorder = record(arbitrage_diag)

    arbitrage_diag.render_arbitrage_diagnostics(make_skewed_slices([30]), ArbitrageDiagnostics())

    recorder.warning.assert_called_once()
    # The calendar tab has a success line of its own.
    recorder.success.assert_called_once_with("No calendar-spread arbitrage detected")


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
# The page in demo mode
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def demo_page() -> AppTest:
    page = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
    assert not page.exception
    return page


def test_page_names_the_expiries_left_out_of_local_volatility(demo_page):
    assert any("7d, 14d" in caption.value for caption in demo_page.caption)


def test_fit_quality_names_its_unit(demo_page):
    texts = [text.value for text in demo_page.markdown if "RMSE" in text.value]

    assert len(texts) == 1
    assert texts[0].startswith("**Fit in total variance**  \nR² 0.9")


# ---------------------------------------------------------------------------
# Defaults behind a live chain
# ---------------------------------------------------------------------------
@pytest.fixture
def live_notes(monkeypatch, tmp_path) -> Iterator[Callable[..., list[str]]]:
    """Return a function that gives the notes of the live page.

    Only the requests are replaced: the option chain, the dividends, and FRED,
    which answers with *fred_rate* in percent or fails when it is None.
    """
    raw = make_synthetic_chain(dte_days=[30, 90]).rename(columns={"open_interest": "openInterest"})
    monkeypatch.setattr(data_loader, "CACHE_DIR", tmp_path)

    def run(api_key: str | None, fred_rate: float | None, dividend: float) -> list[str]:
        def get_series(name):
            if fred_rate is None:
                raise ConnectionError("no answer")
            return pd.Series([fred_rate])

        paid = pd.Series([dividend], index=[pd.Timestamp.now() - pd.Timedelta(days=30)])
        ticker = SimpleNamespace(dividends=paid)
        monkeypatch.setattr(
            data_loader, "fetch_raw_chain", lambda symbol: (ticker, raw, conftest.SPOT)
        )
        monkeypatch.setattr("fredapi.Fred", lambda api_key: SimpleNamespace(get_series=get_series))
        if api_key is None:
            monkeypatch.delenv("FRED_API_KEY", raising=False)
        else:
            monkeypatch.setenv("FRED_API_KEY", api_key)
        st.cache_data.clear()
        page = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
        page.sidebar.radio[0].set_value("Live (yfinance)").run()
        assert not page.exception
        assert not page.error or "Failed to load" not in page.error[0].value
        return [note.value for note in page.info]

    yield run
    st.cache_data.clear()


def test_default_rate_without_a_fred_key_is_noted(live_notes):
    (note,) = live_notes(api_key=None, fred_rate=None, dividend=7.0)

    assert "FRED" in note
    assert "4.35%" in note


def test_failed_fred_request_and_missing_dividend_are_noted(live_notes):
    rate_note, dividend_note = live_notes(api_key="key", fred_rate=None, dividend=0.0)

    assert "FRED" in rate_note
    assert "dividend yield is set to zero" in dividend_note


def test_rate_from_fred_equal_to_the_default_is_not_noted(live_notes):
    assert live_notes(api_key="key", fred_rate=4.35, dividend=7.0) == []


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
