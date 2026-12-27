"""Tests for the Arbitrage module (Phase 4)."""

from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import pytest

from src.arbitrage import (
    ArbitrageDiagnostics,
    _butterfly_penalty,
    check_butterfly_arbitrage,
    check_calendar_arbitrage,
    check_wing_slopes,
    durrleman_condition,
    fit_svi_butterfly_penalized,
    generate_diagnostics,
    wing_slopes,
)
from src.svi_fitter import SVIParams, fit_svi_slice, svi_total_variance

# ---------------------------------------------------------------------------
# Known parameters with no butterfly violation on the test grid
# ---------------------------------------------------------------------------
# These satisfy two conditions that are necessary, not sufficient:
#   a + b * sigma * sqrt(1 - rho^2) >= 0   (lowest total variance >= 0)
#   b * (1 + |rho|) <= 2                    (Lee: total variance grows at most like 2|k|)
_AF_PARAMS = SVIParams(a=0.04, b=0.10, rho=-0.2, m=0.0, sigma=0.15)

# A well-behaved second slice with higher total variance (for calendar tests)
_AF_PARAMS_LONG = SVIParams(a=0.08, b=0.08, rho=-0.15, m=0.0, sigma=0.20)

# Pathological parameters that violate butterfly (extreme curvature)
_VIOLATING_PARAMS = SVIParams(a=0.001, b=1.5, rho=-0.9, m=0.0, sigma=0.01)

# Inside the fitter's parameter bounds, yet total variance is negative near
# the money: w(k) = -0.02 + 0.1 * sqrt(k^2 + 0.01) <= 0 for |k| <= sqrt(0.03).
_NEGATIVE_VARIANCE_PARAMS = SVIParams(a=-0.02, b=0.10, rho=0.0, m=0.0, sigma=0.10)
_NEGATIVE_VARIANCE_HALF_WIDTH = float(np.sqrt(0.03))

# The right wing has slope 1.25 * 1.8 = 2.25, but total variance bends upward
# only around m = 0.5, so g(k) stays positive up to k = 0.63.
_STEEP_WING_PARAMS = SVIParams(a=0.02, b=1.25, rho=0.8, m=0.5, sigma=0.2)


K_GRID = np.linspace(-0.5, 0.5, 500)


# ---------------------------------------------------------------------------
# Durrleman condition
# ---------------------------------------------------------------------------
class TestDurrlemanCondition:
    """Test the Durrleman function g(k)."""

    def test_returns_array(self):
        g = durrleman_condition(K_GRID, _AF_PARAMS)
        assert isinstance(g, np.ndarray)
        assert g.shape == K_GRID.shape

    def test_known_arb_free_positive(self):
        """Known good params should have g(k) >= 0 everywhere."""
        g = durrleman_condition(K_GRID, _AF_PARAMS)
        assert np.all(g >= -1e-10), f"Min g(k) = {g.min():.6e}"

    def test_violating_params_negative(self):
        """Pathological params should produce g(k) < 0 somewhere."""
        g = durrleman_condition(K_GRID, _VIOLATING_PARAMS)
        assert np.any(g < 0), "Expected butterfly violation not detected"

    def test_scalar_k(self):
        """Should handle scalar k input."""
        g = durrleman_condition(np.array([0.0]), _AF_PARAMS)
        assert g.shape == (1,)

    def test_undefined_where_total_variance_is_not_positive(self):
        """g(k) is NaN where w(k) <= 0 and finite where w(k) > 0."""
        g = durrleman_condition(K_GRID, _NEGATIVE_VARIANCE_PARAMS)
        inside = np.abs(K_GRID) < _NEGATIVE_VARIANCE_HALF_WIDTH
        assert inside.any() and not inside.all()
        assert np.all(np.isnan(g[inside]))
        assert np.all(np.isfinite(g[~inside]))


# ---------------------------------------------------------------------------
# Butterfly arbitrage check
# ---------------------------------------------------------------------------
class TestCheckButterflyArbitrage:
    def test_arb_free_passes(self):
        assert check_butterfly_arbitrage(K_GRID, _AF_PARAMS) is True

    def test_violating_fails(self):
        assert check_butterfly_arbitrage(K_GRID, _VIOLATING_PARAMS) is False

    def test_negative_total_variance_fails(self):
        """A slice whose total variance goes negative on the grid is not clean."""
        assert check_butterfly_arbitrage(K_GRID, _NEGATIVE_VARIANCE_PARAMS) is False

    def test_negative_total_variance_everywhere_fails(self):
        """Negative total variance at every grid point still fails the check."""
        params = SVIParams(a=-0.05, b=0.10, rho=0.0, m=0.0, sigma=0.10)
        grid = np.linspace(-0.3, 0.3, 121)
        assert np.all(svi_total_variance(grid, -0.05, 0.10, 0.0, 0.0, 0.10) < 0)
        assert check_butterfly_arbitrage(grid, params) is False

    def test_tolerance_handling(self):
        """The check passes down to the tolerance and fails below it."""
        lowest = durrleman_condition(K_GRID, _VIOLATING_PARAMS).min()
        assert lowest < 0
        assert check_butterfly_arbitrage(K_GRID, _VIOLATING_PARAMS, tol=lowest - 1e-6) is True
        assert check_butterfly_arbitrage(K_GRID, _VIOLATING_PARAMS, tol=lowest + 1e-6) is False


# ---------------------------------------------------------------------------
# Wing slopes
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("params", [_AF_PARAMS, _VIOLATING_PARAMS, _STEEP_WING_PARAMS])
class TestWingSlopes:
    """Test the slopes against w(k) and g(k) far from the money."""

    def test_slopes_are_the_growth_of_total_variance(self, params):
        """w(k)/|k| at k = -1e6 and 1e6 gives the left and the right slope."""
        k = np.array([-1e6, 1e6])
        w = svi_total_variance(k, params.a, params.b, params.rho, params.m, params.sigma)
        assert wing_slopes(params) == pytest.approx(tuple(w / np.abs(k)), abs=1e-5)

    def test_slopes_give_the_limit_of_g(self, params):
        """For a slope above 0, g(k) tends to (4 - slope^2)/16, which is negative above 2."""
        g = durrleman_condition(np.array([-1e6, 1e6]), params)
        limits = [(4.0 - slope**2) / 16.0 for slope in wing_slopes(params)]
        assert g == pytest.approx(limits, abs=1e-5)


class TestCheckWingSlopes:
    def test_arb_free_passes(self):
        assert check_wing_slopes(_AF_PARAMS) is True

    @pytest.mark.parametrize("excess", [1e-6, 1e-9])
    @pytest.mark.parametrize("rho", [-0.6, 0.6])
    def test_slope_of_two_passes_and_more_fails(self, rho, excess):
        """The steep wing, left for a negative rho, has slope 1.6 * b; the other 0.4 * b."""
        at_bound = SVIParams(a=0.04, b=2.0 / 1.6, rho=rho, m=0.0, sigma=0.15)
        above = replace(at_bound, b=(2.0 + excess) / 1.6)
        assert max(wing_slopes(at_bound)) == 2.0
        assert check_wing_slopes(at_bound) is True
        assert check_wing_slopes(above) is False

    def test_rounding_above_two_passes(self):
        """The next number above 2 is a slope of 2 with a rounding error."""
        params = SVIParams(a=0.04, b=float(np.nextafter(2.0, 3.0)), rho=0.0, m=0.0, sigma=0.15)
        assert max(wing_slopes(params)) > 2.0
        assert check_wing_slopes(params) is True

    @pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
    @pytest.mark.parametrize("name", ["a", "b", "rho", "m", "sigma"])
    def test_nan_or_infinite_parameter_fails(self, name, value):
        """Such a slice has no finite total variance, so it cannot pass."""
        assert check_wing_slopes(replace(_AF_PARAMS, **{name: value})) is False

    def test_steep_wing_passes_on_the_grid_and_fails_here(self):
        """g(k) turns negative beyond the default grid, at k = 0.64."""
        assert check_butterfly_arbitrage(K_GRID, _STEEP_WING_PARAMS) is True
        assert check_butterfly_arbitrage(2.0 * K_GRID, _STEEP_WING_PARAMS) is False
        assert check_wing_slopes(_STEEP_WING_PARAMS) is False


# ---------------------------------------------------------------------------
# Calendar-spread arbitrage
# ---------------------------------------------------------------------------
class TestCheckCalendarArbitrage:
    def test_increasing_variance_passes(self):
        """Total variance increasing across expiries → no calendar arb."""
        params = [_AF_PARAMS, _AF_PARAMS_LONG]
        T_values = np.array([0.25, 1.0])
        assert check_calendar_arbitrage(params, T_values, K_GRID) is True

    def test_reversed_variance_fails(self):
        """Longer expiry with lower variance → calendar arb detected."""
        # Swap order: long-dated params first (higher total variance at short T)
        params = [_AF_PARAMS_LONG, _AF_PARAMS]
        T_values = np.array([0.25, 1.0])
        assert check_calendar_arbitrage(params, T_values, K_GRID) is False

    def test_single_slice_passes(self):
        """A single slice trivially has no calendar arbitrage."""
        assert check_calendar_arbitrage([_AF_PARAMS], np.array([0.5]), K_GRID) is True

    def test_dataframe_input(self):
        """Accepts DataFrame from fit_all_slices."""
        df = pd.DataFrame(
            [
                {
                    "T": 0.25,
                    "a": _AF_PARAMS.a,
                    "b": _AF_PARAMS.b,
                    "rho": _AF_PARAMS.rho,
                    "m": _AF_PARAMS.m,
                    "sigma": _AF_PARAMS.sigma,
                },
                {
                    "T": 1.0,
                    "a": _AF_PARAMS_LONG.a,
                    "b": _AF_PARAMS_LONG.b,
                    "rho": _AF_PARAMS_LONG.rho,
                    "m": _AF_PARAMS_LONG.m,
                    "sigma": _AF_PARAMS_LONG.sigma,
                },
            ]
        )
        assert check_calendar_arbitrage(df) is True


# ---------------------------------------------------------------------------
# Butterfly-penalized fitting
# ---------------------------------------------------------------------------
class TestFitSVIButterflyPenalized:
    """Test the butterfly-penalized refit."""

    def _generate_smile(self, params: SVIParams, n: int = 40) -> tuple[np.ndarray, np.ndarray]:
        k = np.linspace(-0.4, 0.4, n)
        w = svi_total_variance(k, params.a, params.b, params.rho, params.m, params.sigma)
        return k, w

    def test_penalty_counts_negative_total_variance(self):
        """Where w < 0 everywhere, the penalty is the sum of w squared."""
        params = SVIParams(a=-0.05, b=0.10, rho=0.0, m=0.0, sigma=0.10)
        grid = np.linspace(-0.3, 0.3, 121)
        w = svi_total_variance(grid, -0.05, 0.10, 0.0, 0.0, 0.10)
        assert np.all(w < 0)
        assert _butterfly_penalty(params.to_array(), grid) == pytest.approx(np.sum(w**2))

    def test_penalty_is_zero_for_clean_slice(self):
        assert _butterfly_penalty(_AF_PARAMS.to_array(), K_GRID) == 0.0

    def test_clean_input_passes_butterfly_check(self):
        """Returns the unconstrained fit when it already passes the butterfly check."""
        k, w = self._generate_smile(_AF_PARAMS)
        fitted = fit_svi_butterfly_penalized(k, w)
        assert check_butterfly_arbitrage(K_GRID, fitted) is True
        assert fitted.rmse < 1e-4

    def test_refit_of_a_violating_slice_passes_butterfly_check(self):
        """The slice of Vogt violates the condition; its penalized refit does not."""
        k = np.linspace(-1.5, 1.5, 61)
        w = svi_total_variance(k, -0.0410, 0.1331, 0.3060, 0.3586, 0.4153)
        grid = np.linspace(-1.6, 1.6, 500)
        assert check_butterfly_arbitrage(grid, fit_svi_slice(k, w)) is False

        refit = fit_svi_butterfly_penalized(k, w)

        assert check_butterfly_arbitrage(grid, refit) is True
        assert refit.r_squared > 0.99

    def test_noisy_input_passes_butterfly_check(self):
        """Noisy data from butterfly-clean params still gives a fit that passes the check."""
        k, w = self._generate_smile(_AF_PARAMS)
        rng = np.random.default_rng(99)
        w_noisy = w + rng.normal(0, 5e-4, size=len(w))
        w_noisy = np.maximum(w_noisy, 1e-6)

        fitted = fit_svi_butterfly_penalized(k, w_noisy)
        assert check_butterfly_arbitrage(K_GRID, fitted) is True

    def test_returns_svi_params(self):
        k, w = self._generate_smile(_AF_PARAMS)
        fitted = fit_svi_butterfly_penalized(k, w)
        assert isinstance(fitted, SVIParams)
        assert fitted.n_points == len(k)


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------
class TestGenerateDiagnostics:
    def _make_slice_df(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "expiry": "2026-04-01",
                    "T": 0.25,
                    "a": _AF_PARAMS.a,
                    "b": _AF_PARAMS.b,
                    "rho": _AF_PARAMS.rho,
                    "m": _AF_PARAMS.m,
                    "sigma": _AF_PARAMS.sigma,
                },
                {
                    "expiry": "2027-01-01",
                    "T": 1.0,
                    "a": _AF_PARAMS_LONG.a,
                    "b": _AF_PARAMS_LONG.b,
                    "rho": _AF_PARAMS_LONG.rho,
                    "m": _AF_PARAMS_LONG.m,
                    "sigma": _AF_PARAMS_LONG.sigma,
                },
            ]
        )

    def test_clean_surface_all_pass(self):
        df = self._make_slice_df()
        diag = generate_diagnostics(df)
        assert all(diag.butterfly_free.values())
        assert diag.calendar_free is True
        assert len(diag.calendar_violation_expiries) == 0

    def test_returns_diagnostics_type(self):
        df = self._make_slice_df()
        diag = generate_diagnostics(df)
        assert isinstance(diag, ArbitrageDiagnostics)

    def test_detects_butterfly_violation(self):
        """Inject a violating slice and verify detection."""
        df = pd.DataFrame(
            [
                {
                    "expiry": "2026-04-01",
                    "T": 0.25,
                    "a": _VIOLATING_PARAMS.a,
                    "b": _VIOLATING_PARAMS.b,
                    "rho": _VIOLATING_PARAMS.rho,
                    "m": _VIOLATING_PARAMS.m,
                    "sigma": _VIOLATING_PARAMS.sigma,
                },
                {
                    "expiry": "2027-01-01",
                    "T": 1.0,
                    "a": _AF_PARAMS_LONG.a,
                    "b": _AF_PARAMS_LONG.b,
                    "rho": _AF_PARAMS_LONG.rho,
                    "m": _AF_PARAMS_LONG.m,
                    "sigma": _AF_PARAMS_LONG.sigma,
                },
            ]
        )
        diag = generate_diagnostics(df)
        assert not all(diag.butterfly_free.values())

    def test_detects_negative_total_variance(self):
        """A slice with negative total variance is reported as a violation."""
        df = pd.DataFrame(
            [
                {
                    "expiry": "2026-04-01",
                    "T": 0.25,
                    "a": _NEGATIVE_VARIANCE_PARAMS.a,
                    "b": _NEGATIVE_VARIANCE_PARAMS.b,
                    "rho": _NEGATIVE_VARIANCE_PARAMS.rho,
                    "m": _NEGATIVE_VARIANCE_PARAMS.m,
                    "sigma": _NEGATIVE_VARIANCE_PARAMS.sigma,
                },
            ]
        )
        diag = generate_diagnostics(df)
        assert diag.butterfly_free["2026-04-01"] is False
        assert "2026-04-01" in diag.butterfly_violations

    def test_detects_calendar_violation(self):
        """Reversed variance ordering should flag calendar arb."""
        df = pd.DataFrame(
            [
                {
                    "expiry": "2026-04-01",
                    "T": 0.25,
                    "a": _AF_PARAMS_LONG.a,
                    "b": _AF_PARAMS_LONG.b,
                    "rho": _AF_PARAMS_LONG.rho,
                    "m": _AF_PARAMS_LONG.m,
                    "sigma": _AF_PARAMS_LONG.sigma,
                },
                {
                    "expiry": "2027-01-01",
                    "T": 1.0,
                    "a": _AF_PARAMS.a,
                    "b": _AF_PARAMS.b,
                    "rho": _AF_PARAMS.rho,
                    "m": _AF_PARAMS.m,
                    "sigma": _AF_PARAMS.sigma,
                },
            ]
        )
        diag = generate_diagnostics(df)
        assert diag.calendar_free is False
        assert len(diag.calendar_violation_expiries) > 0

    def test_reports_the_wing_slopes_of_each_expiry(self):
        """Each expiry gets its own slopes, also when the rows are not in order."""
        df = pd.DataFrame(
            [
                {"expiry": "2027-01-01", "T": 1.0, **asdict(_AF_PARAMS_LONG)},
                {"expiry": "2026-04-01", "T": 0.25, **asdict(_STEEP_WING_PARAMS)},
            ]
        )
        diag = generate_diagnostics(df)
        assert diag.wing_slopes["2026-04-01"] == pytest.approx((0.25, 2.25))
        assert diag.wing_slopes["2027-01-01"] == pytest.approx((0.092, 0.068))
        assert diag.wings_within_bound == {"2026-04-01": False, "2027-01-01": True}

        # The result of the check on the grid does not change with the wings.
        assert diag.butterfly_free == {"2026-04-01": True, "2027-01-01": True}
        assert diag.butterfly_violations == {}

    def test_slice_with_nan_parameters_does_not_pass(self):
        df = self._make_slice_df()
        df.loc[0, ["a", "b", "rho", "m", "sigma"]] = np.nan
        diag = generate_diagnostics(df)
        assert diag.wings_within_bound == {"2026-04-01": False, "2027-01-01": True}
        assert diag.butterfly_free == {"2026-04-01": False, "2027-01-01": True}

    def test_report_without_wing_results_can_be_built(self):
        """The wing fields come last and have defaults."""
        diag = ArbitrageDiagnostics({"2026-04-01": True}, True, {}, [])
        assert (diag.wing_slopes, diag.wings_within_bound) == ({}, {})


# ---------------------------------------------------------------------------
# Integration: fit synthetic SPY data and check Durrleman
# ---------------------------------------------------------------------------
class TestSPYIntegration:
    """End-to-end test: generate synthetic SPY smiles, fit SVI,
    and verify the Durrleman condition holds."""

    @staticmethod
    def _synthetic_iv(k: float, T: float) -> float:
        """Same model as generate_synthetic_data.py."""
        atm = 0.16 + 0.03 * np.exp(-2.0 * T)
        skew_coeff = -0.12 * (1.0 + 0.5 / (T + 0.05))
        skew = skew_coeff * k
        smile = 0.15 * k**2
        return float(np.clip(atm + skew + smile, 0.05, 1.5))

    def test_fit_and_durrleman(self):
        """Fit SVI to realistic SPY smile and verify no butterfly arb."""
        S, r, q = 560.0, 0.0435, 0.013
        T = 90 / 365.25
        F = S * np.exp((r - q) * T)

        strikes = np.linspace(S * 0.85, S * 1.15, 40)
        k_arr = np.log(strikes / F)
        ivs = np.array([self._synthetic_iv(k, T) for k in k_arr])
        w_arr = ivs**2 * T

        fitted = fit_svi_butterfly_penalized(k_arr, w_arr)
        k_check = np.linspace(-0.5, 0.5, 500)

        assert check_butterfly_arbitrage(k_check, fitted), (
            f"Durrleman violation on SPY 90d smile: "
            f"min g(k) = {durrleman_condition(k_check, fitted).min():.6e}"
        )
        assert fitted.r_squared > 0.95, f"Poor fit: R² = {fitted.r_squared:.4f}"


# ---------------------------------------------------------------------------
# Calendar check on a table, with and without its maturities
# ---------------------------------------------------------------------------
def make_slices(maturities: tuple[float, float], levels: tuple[float, float]) -> pd.DataFrame:
    """Two slices that differ only in maturity and variance level."""
    return pd.DataFrame(
        {"T": maturities, "a": levels, "b": 0.1, "rho": -0.2, "m": 0.0, "sigma": 0.15}
    )


def test_unsorted_slices_give_the_same_answer_with_and_without_maturities():
    falling = make_slices((1.0, 0.5), (0.03, 0.06))
    rising = make_slices((1.0, 0.5), (0.06, 0.03))

    without_maturities = [check_calendar_arbitrage(s) for s in (falling, rising)]
    with_maturities = [
        check_calendar_arbitrage(s, T_values=s["T"].values) for s in (falling, rising)
    ]

    assert without_maturities == [False, True]
    assert with_maturities == [False, True]


@pytest.mark.parametrize(("levels", "passes"), [((0.03, 0.06), True), ((0.06, 0.03), False)])
def test_sorted_slices_give_the_same_answer_with_and_without_maturities(levels, passes):
    slices = make_slices((0.5, 1.0), levels)

    assert check_calendar_arbitrage(slices) is passes
    assert check_calendar_arbitrage(slices, T_values=slices["T"].values) is passes
