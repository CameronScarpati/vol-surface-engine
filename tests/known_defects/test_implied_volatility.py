"""Known defect in inverting prices that carry no measurable time value."""

from __future__ import annotations

import numpy as np
import pytest

from src.iv_engine import bs_price, implied_volatility

SPOT = 100.0
MATURITY = 7 / 365.25
RATE = 0.05
DIV_YIELD = 0.02
TRUE_VOL = 0.20


def recovered_vol(strike: float, option_type: str) -> float:
    """Price an option at the true volatility, then invert the price."""
    price = bs_price(SPOT, strike, MATURITY, RATE, DIV_YIELD, TRUE_VOL, option_type)
    return implied_volatility(price, SPOT, strike, MATURITY, RATE, DIV_YIELD, option_type)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="for a price with no measurable time value the solver returns the point where its "
    "iteration stopped, which is neither NaN nor the true volatility",
)
def test_price_without_time_value_gives_nan_or_the_true_volatility():
    vols = np.array([recovered_vol(80.0, option_type) for option_type in ("call", "put")])

    assert np.all(np.isnan(vols) | (np.abs(vols - TRUE_VOL) <= 1e-3)), vols


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_price_with_time_value_gives_the_true_volatility(option_type):
    assert recovered_vol(100.0, option_type) == pytest.approx(TRUE_VOL, abs=1e-8)
