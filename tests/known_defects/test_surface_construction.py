"""Known defects in building and querying the fitted surface."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.arbitrage import ArbitrageDiagnostics
from src.iv_engine import bs_price
from src.surface import VolSurface, build_surface

SPOT = 560.0
MATURITY = 30 / 365.25


def steep_wing_iv(k: float) -> float:
    """Linear skew with an extra quadratic rise below k = -0.1."""
    wing = 6.0 * (k + 0.1) ** 2 if k <= -0.1 else 0.0
    return 0.15 - 0.3 * k + wing


def flat_iv(k: float) -> float:
    return 0.20


def make_chain(strikes, smile) -> pd.DataFrame:
    """One expiry of exact prices: puts below spot, calls at or above it."""
    rows = []
    for strike in strikes:
        option_type = "put" if strike < SPOT else "call"
        iv = smile(np.log(strike / SPOT))
        price = bs_price(SPOT, strike, MATURITY, 0.0, 0.0, iv, option_type)
        if price < 0.01:
            continue
        rows.append(
            {
                "expiry": pd.Timestamp("2026-01-30"),
                "strike": float(strike),
                "option_type": option_type,
                "mid_price": price,
                "open_interest": 100,
                "S": SPOT,
                "r": 0.0,
                "q": 0.0,
                "T": MATURITY,
            }
        )
    return pd.DataFrame(rows)


def flat_twenty_percent_surface() -> VolSurface:
    """Two slices, 30 days and 1 year, both with a flat 20% volatility."""
    slices = pd.DataFrame(
        [
            {"expiry": str(T), "T": T, "a": 0.04 * T, "b": 1e-9, "rho": 0.0, "m": 0.0, "sigma": 0.1}
            for T in (MATURITY, 1.0)
        ]
    )
    return VolSurface(pd.DataFrame(), slices, ArbitrageDiagnostics(), 100.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# Too few strikes to fit any expiry
# ---------------------------------------------------------------------------
@pytest.mark.xfail(
    strict=True,
    raises=KeyError,
    reason="building a surface raises KeyError('T') when no expiry has the five strikes a fit "
    "needs, instead of returning a surface with no slices",
)
def test_chain_with_too_few_strikes_gives_an_empty_surface():
    surface = build_surface(make_chain([550, 560, 570], flat_iv), SPOT, 0.0, 0.0)

    assert surface.slice_params.empty
    assert {"expiry", "T", "a", "b", "rho", "m", "sigma"} <= set(surface.slice_params.columns)


# ---------------------------------------------------------------------------
# Maturities outside the fitted range
# ---------------------------------------------------------------------------
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="outside the fitted maturities the total variance of the end slice is divided by the "
    "requested maturity, so a flat 20% surface reports volatilities far from 20%",
)
def test_flat_surface_outside_the_fitted_maturities():
    surface = flat_twenty_percent_surface()
    maturities = [1 / 365.25, 7 / 365.25, 2.0, 4.0]
    ivs = np.array([surface.iv(100.0, T) for T in maturities])

    assert np.all(np.isnan(ivs) | (np.abs(ivs - 0.20) <= 0.005)), ivs


@pytest.mark.parametrize("T", [MATURITY, 0.5, 1.0])
def test_flat_surface_inside_the_fitted_maturities(T):
    assert flat_twenty_percent_surface().iv(100.0, T) == pytest.approx(0.20, abs=1e-6)
