"""Tests for build_surface on chains where no expiry slice can be fitted."""

from __future__ import annotations

import pytest

from src.surface import NoFittedSliceError, build_surface
from tests.conftest import DIV_YIELD, RISK_FREE, SPOT, make_synthetic_chain


def test_every_iv_solve_fails():
    """A zero mid price has no implied volatility, so every solve returns NaN."""
    chain = make_synthetic_chain(dte_days=[30, 90], n_strikes=10)
    chain["mid_price"] = 0.0

    with pytest.raises(
        NoFittedSliceError,
        match=r"No SVI slice could be fitted: the implied-volatility solve failed for every",
    ):
        build_surface(chain, SPOT, RISK_FREE, DIV_YIELD)


def test_too_few_strikes_in_every_expiry():
    """Valid implied volatilities, but fewer than the 5 strikes a slice needs."""
    chain = make_synthetic_chain(dte_days=[30, 90], n_strikes=4)

    with pytest.raises(
        NoFittedSliceError,
        match=r"No SVI slice could be fitted: .* every expiry was skipped",
    ):
        build_surface(chain, SPOT, RISK_FREE, DIV_YIELD)


def test_one_fitted_slice_is_enough():
    """An expiry whose solves all fail is dropped while the other one is fitted."""
    chain = make_synthetic_chain(dte_days=[30, 90], n_strikes=10)
    short, long = sorted(chain["expiry"].unique())
    chain.loc[chain["expiry"] == short, "mid_price"] = 0.0

    surface = build_surface(chain, SPOT, RISK_FREE, DIV_YIELD)

    assert list(surface.slice_params["expiry"]) == [long]
