"""
Numbers the README quotes for the committed chain, data/spy_options.parquet.

The other test modules build their own chains. This one reads the committed
file, runs the full pipeline on it and checks the README's figures: the
number of fitted slices, the mean R^2, the slices with negative total
variance with their minima, the slices with a parameter on its bound, the
slices the butterfly check flags, the slices with a wing above Lee's bound and
the slopes given for them, the quotes at the price floor, the distance of the
fits from the generator's formula and from the quotes, the at-the-money levels,
and the calls of Brent's method.

Each tolerance is half a unit in the last digit the README prints, so a test
fails when the fitted value would no longer round to the printed one.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from src import iv_engine
from src.arbitrage import wing_slopes
from src.surface import VolSurface
from src.svi_fitter import PARAM_BOUNDS, SVIParams, svi_min_total_variance, svi_total_variance
from tests.conftest import synthetic_iv

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def surface(committed_surface: VolSurface) -> VolSurface:
    return committed_surface


@pytest.fixture(scope="module")
def fitted_quotes(surface: VolSurface) -> pd.DataFrame:
    """The fitted quotes with their days to expiry and the generator's volatility."""
    quotes = surface.fitted_iv_for_chain().dropna(subset=["iv"])
    return quotes.assign(
        days=(quotes["T"] * 365.25).round().astype(int),
        formula_iv=[synthetic_iv(K, T) for K, T in zip(quotes["strike"], quotes["T"], strict=True)],
    )


@pytest.fixture(scope="module")
def negative_minima(surface: VolSurface) -> dict[int, float]:
    """Minimum total variance by days to expiry, for slices where it is < 0."""
    minima = {
        round(row["T"] * 365.25): svi_min_total_variance(
            row["a"], row["b"], row["rho"], row["sigma"]
        )
        for _, row in surface.slice_params.iterrows()
    }
    return {days: w_min for days, w_min in minima.items() if w_min < 0.0}


def test_slice_count(surface: VolSurface):
    assert len(surface.slice_params) == 8


def test_mean_r_squared(surface: VolSurface):
    assert surface.slice_params["r_squared"].mean() == pytest.approx(0.995, abs=5e-4)


def test_slices_with_negative_total_variance(negative_minima: dict[int, float]):
    assert sorted(negative_minima) == [180, 365]


@pytest.mark.parametrize(("days", "expected"), [(180, -0.0059), (365, -0.0023)])
def test_minimum_total_variance(negative_minima: dict[int, float], days: int, expected: float):
    assert negative_minima[days] == pytest.approx(expected, abs=5e-5)


def test_slices_with_a_parameter_on_its_bound(surface: VolSurface):
    names = ["a", "b", "rho", "m", "sigma"]
    lower, upper = np.array(PARAM_BOUNDS).T
    x = surface.slice_params[names].to_numpy()
    on_bound = ((x == lower) | (x == upper)).any(axis=1)
    days = (surface.slice_params["T"] * 365.25).round().astype(int)

    assert sorted(days[on_bound]) == [7, 60, 90, 180, 365]


def by_days(surface: VolSurface, results: dict[str, Any]) -> dict[int, Any]:
    """Key the results of a check by days to expiry instead of by expiry."""
    days = {
        str(row["expiry"]): round(row["T"] * 365.25) for _, row in surface.slice_params.iterrows()
    }
    return {days[expiry]: result for expiry, result in results.items()}


def days_failing(surface: VolSurface, passes: dict[str, bool]) -> list[int]:
    """Days to expiry of the slices that fail a check, given its result by expiry."""
    return sorted(days for days, passed in by_days(surface, passes).items() if not passed)


def test_slices_with_butterfly_violations(surface: VolSurface):
    assert days_failing(surface, surface.diagnostics.butterfly_free) == [7, 30, 60]


def test_slices_with_a_wing_above_the_bound(surface: VolSurface):
    # Rounding decides on which side of the bound the fit at 14 days ends, so
    # that slice fails on some processors and passes on others.
    failing = days_failing(surface, surface.diagnostics.wings_within_bound)

    assert failing in ([60], [14, 60])


def test_right_wing_slope_at_60_days(surface: VolSurface):
    _, right = by_days(surface, surface.diagnostics.wing_slopes)[60]

    assert right == pytest.approx(3.96, abs=0.005)


# The best curves for the quotes at 14 days with the right slope held.
@pytest.mark.parametrize(
    ("slope", "params"),
    [
        (1.5, SVIParams(a=-0.067192, b=0.783879, rho=0.913561, m=0.513106, sigma=0.214118)),
        (3.5, SVIParams(a=-0.074512, b=1.784734, rho=0.961076, m=0.565334, sigma=0.153283)),
    ],
)
def test_quotes_at_14_days_do_not_settle_the_right_slope(
    fitted_quotes: pd.DataFrame, slope: float, params: SVIParams
):
    quotes = fitted_quotes[fitted_quotes["days"] == 14]
    T = quotes["T"]
    k = np.log(quotes["strike"] / quotes["S"]) - (quotes["r"] - quotes["q"]) * T
    curve = svi_total_variance(k, params.a, params.b, params.rho, params.m, params.sigma)
    fit = quotes["fitted_iv"] ** 2 * T

    def error(w: pd.Series) -> float:
        """Distance from the quotes, weighted by open interest like the fit."""
        squares = (w - quotes["iv"] ** 2 * T) ** 2
        return float(np.sqrt(np.average(squares, weights=quotes["open_interest"])))

    assert wing_slopes(params)[1] == pytest.approx(slope, abs=1e-5)
    assert k.max() == pytest.approx(0.18, abs=0.005)
    assert error(curve) == pytest.approx(error(fit), rel=2e-3)


def test_quotes_at_the_price_floor(fitted_quotes: pd.DataFrame):
    at_floor = fitted_quotes["mid_price"] <= 0.05

    assert (at_floor.sum(), len(fitted_quotes)) == (46, 245)
    seven_days = fitted_quotes["days"] == 7
    assert (at_floor[seven_days].sum(), seven_days.sum()) == (20, 30)


def test_distance_of_the_fits_from_the_formula_and_the_quotes(fitted_quotes: pd.DataFrame):
    long_dated = fitted_quotes[fitted_quotes["days"] >= 90]
    assert (long_dated["fitted_iv"] - long_dated["formula_iv"]).abs().max() < 0.0055

    seven_days = fitted_quotes[fitted_quotes["days"] == 7]
    assert 0.055 < seven_days["residual"].abs().max() < 0.06


@pytest.mark.parametrize(("days", "expected"), [(7, 0.14), (30, 0.18), (365, 0.16)])
def test_at_the_money_level(surface: VolSurface, days: int, expected: float):
    T = days / 365.25
    forward = surface.spot * np.exp((surface.risk_free - surface.div_yield) * T)

    assert surface.iv(forward, T) == pytest.approx(expected, abs=0.005)


def test_quotes_solved_by_brent(surface: VolSurface, monkeypatch: pytest.MonkeyPatch):
    solve = iv_engine._brent_fallback
    calls = []

    def counted(*args):
        calls.append(args)
        return solve(*args)

    monkeypatch.setattr(iv_engine, "_brent_fallback", counted)
    quotes = surface.chain.dropna(subset=["iv"])
    iv_engine.compute_all_iv(quotes)

    assert (len(calls), len(quotes)) == (149, 245)
