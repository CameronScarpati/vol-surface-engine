"""Tests for building the fitted surface and querying it."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.arbitrage import ArbitrageDiagnostics
from src.iv_engine import bs_price
from src.surface import NoFittedSliceError, VolSurface, _smile_outliers, build_surface
from src.svi_fitter import svi_total_variance
from tests.conftest import DIV_YIELD, RISK_FREE, SPOT, make_synthetic_chain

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
# Chains where some or every expiry cannot be fitted
# ---------------------------------------------------------------------------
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


def test_three_exact_quotes_are_too_few():
    """Exact prices at three strikes give valid volatilities but no slice."""
    with pytest.raises(NoFittedSliceError, match=r"3 implied volatilities over 1 expiries"):
        build_surface(make_chain([550, 560, 570], flat_iv), SPOT, 0.0, 0.0)


def test_one_fitted_slice_is_enough():
    """An expiry whose solves all fail is dropped while the other one is fitted."""
    chain = make_synthetic_chain(dte_days=[30, 90], n_strikes=10)
    short, long = sorted(chain["expiry"].unique())
    chain.loc[chain["expiry"] == short, "mid_price"] = 0.0

    surface = build_surface(chain, SPOT, RISK_FREE, DIV_YIELD)

    assert list(surface.slice_params["expiry"]) == [long]


def test_a_call_and_a_put_at_one_strike_count_once():
    """Three strikes near the money hold six options, too few to drop the far strikes."""
    near = [559, 560, 561]
    chain = make_chain([340, 370, *near, 800, 830, 860], lambda k: 0.80 - 0.1 * k)
    other_type = chain[chain["strike"].isin(near)].copy()
    other_type["option_type"] = other_type["option_type"].map({"call": "put", "put": "call"})
    other_type["mid_price"] = [
        bs_price(SPOT, K, MATURITY, 0.0, 0.0, 0.80 - 0.1 * np.log(K / SPOT), option_type)
        for K, option_type in zip(other_type["strike"], other_type["option_type"], strict=True)
    ]
    three_strikes = pd.concat([chain[chain["strike"].isin(near)], other_type])
    three_strikes = three_strikes.assign(expiry=pd.Timestamp("2026-03-01"), T=2 * MATURITY)

    surface = build_surface(pd.concat([chain, other_type, three_strikes]), SPOT, 0.0, 0.0)

    assert surface.slice_params["n_points"].tolist() == [8]


# ---------------------------------------------------------------------------
# Outlier filter
# ---------------------------------------------------------------------------
STEEP_STRIKES = [*range(400, 526, 5), *range(530, 591), *range(595, 661, 5)]


def test_steep_put_wing_is_fitted():
    chain = make_chain(STEEP_STRIKES, steep_wing_iv)
    surface = build_surface(chain, SPOT, 0.0, 0.0)

    assert surface.chain["iv"].notna().sum() == len(chain)
    true_iv = steep_wing_iv(np.log(400 / SPOT))
    assert surface.iv(400.0, MATURITY) == pytest.approx(true_iv, abs=0.02)


def test_flat_smile_is_fitted_with_every_quote():
    chain = make_chain(range(500, 621, 10), flat_iv)
    surface = build_surface(chain, SPOT, 0.0, 0.0)

    assert surface.chain["iv"].notna().sum() == len(chain)
    for strike in (500.0, 560.0, 620.0):
        assert surface.iv(strike, MATURITY) == pytest.approx(0.20, abs=0.005)


@pytest.mark.parametrize(
    ("bad_strike", "error"),
    [(K, e) for K in (400.0, 440.0, 560.0) for e in (-0.05, 0.05, 0.40)]
    + [(610.0, e) for e in (0.05, 0.40)],
)
def test_one_bad_quote_on_a_steep_smile_is_dropped(bad_strike, error):
    def smile(k: float) -> float:
        is_bad = np.isclose(k, np.log(bad_strike / SPOT))
        return steep_wing_iv(k) + (error if is_bad else 0.0)

    surface = build_surface(make_chain(STEEP_STRIKES, smile), SPOT, 0.0, 0.0)

    dropped = surface.chain.loc[surface.chain["iv"].isna(), "strike"]
    assert dropped.tolist() == [bad_strike]


@pytest.mark.parametrize("bad_strike", [530.0, 560.0, 590.0])
def test_one_bad_quote_among_seven_is_dropped(bad_strike):
    def smile(k: float) -> float:
        return 0.60 if np.isclose(k, np.log(bad_strike / SPOT)) else 0.20

    surface = build_surface(make_chain(range(530, 591, 10), smile), SPOT, 0.0, 0.0)

    dropped = surface.chain.loc[surface.chain["iv"].isna(), "strike"]
    assert dropped.tolist() == [bad_strike]


@pytest.mark.parametrize("per_strike", [1, 2])
def test_two_bad_neighbours_on_a_steep_smile_are_dropped(per_strike):
    """With two quotes per strike, every other pair stands at one strike."""
    k = np.repeat(np.log(np.arange(500, 621, 5) / SPOT), per_strike)
    smile = np.array([steep_wing_iv(x) for x in k])
    pairs = [[i, i + 1] for i in range(len(k) - 1)]
    assert len(pairs) == 25 * per_strike - 1

    dropped = []
    for pair in pairs:
        iv = smile.copy()
        iv[pair] += 0.10
        dropped.append(sorted(_smile_outliers(k, iv).tolist()))

    assert dropped == pairs


@pytest.mark.parametrize("error", [0.08, 0.20])
def test_two_bad_neighbours_among_twelve_strikes_are_dropped(error):
    """The strike at the money has a call and a put; both of its neighbours are tried."""
    strikes = np.array(sorted([*range(420, 641, 20), SPOT]))
    k = np.log(strikes / SPOT)
    smile = 0.18 - 0.45 * k + 1.2 * k**2

    pairs = [(low, low + 20) for low in range(420, 621, 20) if SPOT not in (low, low + 20)]
    dropped = [strikes[_smile_outliers(k, smile + error * np.isin(strikes, p))] for p in pairs]

    assert [tuple(sorted(quotes)) for quotes in dropped] == pairs


@pytest.mark.parametrize(("n_strikes", "rise"), [(6, 0.8), (8, 0.6)])
def test_two_quotes_at_each_of_few_strikes_are_kept(n_strikes, rise):
    """The put wing rises steeply, with noise of 0.2 volatility points."""
    k = np.repeat(np.linspace(-0.30, 0.15, n_strikes), 2)
    smile = 0.20 + np.where(k < 0, rise * (np.abs(k) / 0.35) ** 1.4, 0.25 * k)
    dropped = []
    for seed in range(20):
        noise = np.random.default_rng(seed).normal(0.0, 0.002, len(k))
        dropped += _smile_outliers(k, smile + noise).tolist()

    assert dropped == []


@pytest.mark.parametrize("per_strike", [1, 2, 4])
def test_quotes_at_one_strike_are_judged_against_the_other_strikes(per_strike):
    k = np.repeat(np.log(np.arange(540, 581) / SPOT), per_strike)
    iv = np.array([steep_wing_iv(x) for x in k])
    assert _smile_outliers(k, iv).tolist() == []

    for bad in (0, len(k) // 2, len(k) - 1):
        quotes = iv.copy()
        quotes[bad] += 0.05
        assert _smile_outliers(k, quotes).tolist() == [bad]


def curved_iv(k: np.ndarray) -> np.ndarray:
    """An SVI smile that turns sharply at the money."""
    return np.sqrt(svi_total_variance(k, 0.0008, 0.045, -0.7, 0.02, 0.05) / MATURITY)


@pytest.mark.parametrize("error", [-0.05, 0.10, 0.20])
def test_one_bad_quote_of_two_at_ten_uneven_strikes_is_dropped(error):
    """The correct quote at the same strike stays, and so do the quotes next to it."""
    k = np.repeat(np.log(np.array([510, 520, 565, 585, 610, 630, 640, 645, 650, 675]) / 600), 2)

    dropped = [_smile_outliers(k, curved_iv(k) + error * row).tolist() for row in np.eye(len(k))]

    assert dropped == [[bad] for bad in range(len(k))]


@pytest.mark.parametrize("n_strikes", [15, 20])
def test_a_bad_first_or_last_quote_is_dropped(n_strikes):
    """The strike at the money has a call and a put, the others have one quote."""
    strikes = np.linspace(-0.30, 0.12, n_strikes)
    k = np.sort(np.append(strikes, strikes[np.abs(strikes).argmin()]))
    dropped = []
    for seed in range(20):
        iv = curved_iv(k) + np.random.default_rng(seed).normal(0.0, 0.002, len(k))
        dropped += [_smile_outliers(k, iv + 0.10 * row).tolist() for row in np.eye(len(k))[[0, -1]]]

    assert dropped == [[0], [len(k) - 1]] * 20


def test_a_correct_quote_set_aside_beside_two_bad_ones_comes_back():
    """The curves around 590 and 600 miss the 650 quote until those two are gone."""
    strikes = [450, 460, 470, 480, 510, 520, 540, 560, 580, 590, 600, 620, 650, 690]
    k = np.log(np.array(strikes) / 600)
    iv = curved_iv(k) + 0.10 * np.isin(strikes, [590, 600])

    dropped = [strikes[quote] for quote in _smile_outliers(k, iv)]

    assert sorted(dropped) == [590, 600]


@pytest.mark.parametrize("per_strike", [1, 2])
def test_correct_quotes_at_uneven_strikes_are_kept(per_strike):
    """Some strikes lie five times as far apart as others, the last one included."""
    dropped = []
    for seed in range(100):
        rng = np.random.default_rng(seed)
        steps = np.cumsum(rng.choice([1, 1, 1, 2, 2, 5], int(rng.integers(12, 26))))
        k = np.repeat(-0.30 + 0.42 * steps / steps[-1], per_strike)
        dropped += [(seed, quote) for quote in _smile_outliers(k, curved_iv(k)).tolist()]

    assert dropped == []


def test_two_contract_roots_on_one_expiry_are_fitted():
    """SPX and SPXW on one date: two quotes per strike, four of them near the money."""
    calls_and_puts = [
        make_chain(range(530, 591), flat_iv).assign(
            option_type=option_type,
            mid_price=lambda c, side=option_type: [
                bs_price(SPOT, K, MATURITY, 0.0, 0.0, 0.20, side) for K in c["strike"]
            ],
        )
        for option_type in ("call", "put")
    ]

    surface = build_surface(pd.concat(calls_and_puts * 2), SPOT, 0.0, 0.0)

    assert surface.chain["iv"].notna().all()
    assert len(surface.chain) == 2 * (61 + 5)  # five strikes keep the call and the put
    assert surface.iv(SPOT, MATURITY) == pytest.approx(0.20, abs=1e-4)


def test_noisy_quotes_without_a_bad_one_are_kept():
    """One volatility point of noise costs less than one quote in a hundred."""
    k = np.linspace(-0.2, 0.15, 25)
    dropped = 0
    for seed in range(200):
        noise = np.random.default_rng(seed).normal(0.0, 0.01, len(k))
        dropped += len(_smile_outliers(k, 0.15 - 0.3 * k + noise))

    assert dropped < 50  # of 5000 quotes


def test_outlier_filter_keeps_five_strikes():
    """Six quotes at five strikes: the one that stands off is still needed."""
    strikes = [540, 550, 560, 570, 580]
    chain = make_chain(strikes, lambda k: 0.60 if k < np.log(545 / SPOT) else 0.20)
    at_the_money_put = chain[chain["strike"] == SPOT].assign(option_type="put")

    surface = build_surface(pd.concat([chain, at_the_money_put]), SPOT, 0.0, 0.0)

    assert surface.chain["iv"].notna().sum() == 6
    assert surface.slice_params["n_points"].tolist() == [5]


# ---------------------------------------------------------------------------
# Maturities outside the fitted range
# ---------------------------------------------------------------------------
def flat_twenty_percent_surface() -> VolSurface:
    """Two slices, 30 days and 1 year, both with a flat 20% volatility."""
    slices = pd.DataFrame(
        [
            {"expiry": str(T), "T": T, "a": 0.04 * T, "b": 1e-9, "rho": 0.0, "m": 0.0, "sigma": 0.1}
            for T in (MATURITY, 1.0)
        ]
    )
    return VolSurface(pd.DataFrame(), slices, ArbitrageDiagnostics(), 100.0, 0.0, 0.0)


def test_flat_surface_outside_the_fitted_maturities():
    surface = flat_twenty_percent_surface()
    maturities = [1 / 365.25, 7 / 365.25, 2.0, 4.0]
    ivs = np.array([surface.iv(100.0, T) for T in maturities])

    assert ivs == pytest.approx(0.20, abs=1e-6)


@pytest.mark.parametrize("T", [MATURITY, 0.5, 1.0])
def test_flat_surface_inside_the_fitted_maturities(T):
    assert flat_twenty_percent_surface().iv(100.0, T) == pytest.approx(0.20, abs=1e-6)


def test_chain_quotes_outside_the_fitted_maturities_get_the_same_volatility():
    """An expiry that was not fitted is compared with the constant extension."""
    surface = flat_twenty_percent_surface()
    surface.chain = pd.DataFrame(
        {"strike": 105.0, "S": 100.0, "r": 0.0, "q": 0.0, "T": [2 / 365.25, 3.0], "iv": 0.21}
    )

    fitted = surface.fitted_iv_for_chain()

    assert fitted["fitted_iv"].tolist() == pytest.approx([0.20, 0.20], abs=1e-6)
    assert fitted["residual"].tolist() == pytest.approx([0.01, 0.01], abs=1e-6)
