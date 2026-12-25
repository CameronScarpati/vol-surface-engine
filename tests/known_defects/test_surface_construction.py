"""Known defects in building and querying the fitted surface."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.iv_engine import bs_price
from src.surface import build_surface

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
