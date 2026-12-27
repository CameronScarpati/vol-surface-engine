"""
Phase 4: No-Arbitrage Constraints

Checks static no-arbitrage conditions on the fitted SVI surface (and provides
an optional penalized refit, `fit_svi_butterfly_penalized`, that is not used by the
default build pipeline):

1. **Butterfly arbitrage** (Durrleman 2004) — the risk-neutral density must
   be non-negative everywhere.  This is equivalent to:

       g(k) = (1 - k w'/(2w))^2 - (w')^2/4 (1/w + 1/4) + w''/2  >= 0

   for all log-moneyness k, where w = w(k) is total variance and primes
   denote derivatives w.r.t. k.

2. **Calendar-spread arbitrage** — total variance must be non-decreasing
   in time to expiry at every log-moneyness k = ln(K/F):  dw/dT >= 0.

3. **Vertical-spread arbitrage** — automatically satisfied when the
   density is non-negative (condition 1).

4. **Wing slopes** (Lee 2004) — far from the money, total variance may
   grow no faster than 2|k|.  A raw SVI slice grows like a straight line
   there, with slope b(1 - rho) on the left and b(1 + rho) on the right,
   so neither slope may exceed 2.  This follows from condition 1 too: in
   a wing with slope beta > 0

       g(k) -> (4 - beta^2)/16   as |k| -> infinity,

   which is negative for beta > 2.  But condition 1 is checked on a finite
   grid, and g(k) can turn negative beyond it.  The bound is necessary,
   not sufficient: a slice within it can still have g(k) < 0.

References
----------
Durrleman, V. (2004). From implied to spot volatilities. PhD thesis,
    Princeton University.
Gatheral, J. & Jacquier, A. (2014). Arbitrage-free SVI volatility
    surfaces. Quantitative Finance 14(1).
Lee, R. (2004). The moment formula for implied volatility at extreme
    strikes. Mathematical Finance 14(3), 469-480.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.svi_fitter import (
    SVIParams,
    fit_svi_slice,
    svi_first_derivative,
    svi_second_derivative,
    svi_total_variance,
)

logger = logging.getLogger(__name__)

__all__ = [
    "MAX_WING_SLOPE",
    "ArbitrageDiagnostics",
    "check_butterfly_arbitrage",
    "check_calendar_arbitrage",
    "check_wing_slopes",
    "durrleman_condition",
    "fit_svi_butterfly_penalized",
    "generate_diagnostics",
    "wing_slopes",
]

# Default grid for checking arbitrage conditions
_DEFAULT_K_MIN = -0.5
_DEFAULT_K_MAX = 0.5
_DEFAULT_K_POINTS = 500

# Lee (2004): total variance in an arbitrage-free slice grows at most like 2|k|
MAX_WING_SLOPE = 2.0


# ---------------------------------------------------------------------------
# Durrleman condition
# ---------------------------------------------------------------------------
def durrleman_condition(
    k: np.ndarray,
    svi_params: SVIParams,
) -> np.ndarray:
    """Evaluate the Durrleman function g(k) on a grid.

    g(k) is evaluated only at the points in ``k``. A negative value flags
    butterfly arbitrage at that point, but a check on a finite grid can
    miss violations between grid points or outside the grid range: the
    Vogt slice in ``tests/test_golden_values.py`` has g(k) < 0 for k
    between about 0.64 and 1.26, which the default [-0.5, 0.5] grid does
    not reach.

    g(k) divides by the total variance w(k), so it has no value where
    w(k) <= 0. Those points are returned as NaN. A slice with w(k) <= 0
    is not a valid smile, and ``check_butterfly_arbitrage`` counts a NaN
    as a failure.

    Parameters
    ----------
    k : np.ndarray
        Log-moneyness grid.
    svi_params : SVIParams
        Fitted SVI parameters for the slice.

    Returns
    -------
    np.ndarray
        Values of g(k).  Negative values indicate arbitrage, and NaN marks
        points where the total variance is not positive.
    """
    a, b, rho, m, sigma = (
        svi_params.a,
        svi_params.b,
        svi_params.rho,
        svi_params.m,
        svi_params.sigma,
    )

    w = svi_total_variance(k, a, b, rho, m, sigma)
    wp = svi_first_derivative(k, b, rho, m, sigma)
    wpp = svi_second_derivative(k, b, rho, m, sigma)

    # g(k) is undefined where w <= 0. Mark those points instead of clamping
    # w to a tiny positive number, which makes g(k) large and positive and
    # lets a negative-variance slice pass the check.
    defined = w > 0.0
    w_safe = np.where(defined, w, 1.0)

    term1 = (1.0 - k * wp / (2.0 * w_safe)) ** 2
    term2 = wp**2 / 4.0 * (1.0 / w_safe + 0.25)
    term3 = wpp / 2.0

    return np.where(defined, term1 - term2 + term3, np.nan)


def check_butterfly_arbitrage(
    k_grid: np.ndarray,
    svi_params: SVIParams,
    tol: float = -1e-10,
) -> bool:
    """Check whether a single slice is free of butterfly arbitrage.

    Parameters
    ----------
    k_grid : np.ndarray
        Log-moneyness grid to evaluate.
    svi_params : SVIParams
        Fitted SVI parameters.
    tol : float
        Tolerance for g(k) negativity (to handle floating-point noise).

    Returns
    -------
    bool
        ``True`` if g(k) >= ``tol`` at every grid point. A grid point with
        non-positive total variance, where g(k) is NaN, makes this ``False``.
    """
    g = durrleman_condition(k_grid, svi_params)
    return _passes_durrleman(g, tol)


def _passes_durrleman(g: np.ndarray, tol: float) -> bool:
    """True when every g value is defined (not NaN) and at least ``tol``."""
    return bool(np.all(~np.isnan(g) & (g >= tol)))


# ---------------------------------------------------------------------------
# Wing slopes
# ---------------------------------------------------------------------------
def wing_slopes(svi_params: SVIParams) -> tuple[float, float]:
    """Slopes of total variance far to the left and far to the right.

    w(k)/|k| tends to b(1 - rho) as k goes to minus infinity and to
    b(1 + rho) as k goes to plus infinity.

    Returns
    -------
    tuple[float, float]
        Left and right slope. Both count as positive where total variance
        rises away from the money.
    """
    b, rho = svi_params.b, svi_params.rho
    return float(b * (1.0 - rho)), float(b * (1.0 + rho))


def check_wing_slopes(
    svi_params: SVIParams,
    tol: float = 1e-10,
) -> bool:
    """Check whether both wing slopes of a slice are within Lee's bound.

    A wing steeper than ``MAX_WING_SLOPE`` has g(k) < 0 far enough out,
    whatever ``check_butterfly_arbitrage`` finds on its grid. A slice that
    passes here can still have g(k) < 0 somewhere, so neither check
    replaces the other.

    Parameters
    ----------
    svi_params : SVIParams
        Fitted SVI parameters.
    tol : float
        Tolerance above the bound (to handle floating-point noise).

    Returns
    -------
    bool
        ``True`` if neither slope is above ``MAX_WING_SLOPE`` + ``tol``. A
        slope of exactly 2 passes. A slice with a NaN or infinite parameter
        fails.
    """
    # The slopes use only b and rho. With a NaN or infinite value in another
    # parameter they look fine, but no strike has a finite total variance.
    if not np.isfinite(svi_params.to_array()).all():
        return False
    return max(wing_slopes(svi_params)) <= MAX_WING_SLOPE + tol


# ---------------------------------------------------------------------------
# Calendar-spread arbitrage
# ---------------------------------------------------------------------------
def check_calendar_arbitrage(
    slice_params_list: list[SVIParams] | pd.DataFrame,
    T_values: np.ndarray | None = None,
    k_grid: np.ndarray | None = None,
    tol: float = -1e-10,
) -> bool:
    """Check whether total variance is non-decreasing across expiries.

    For each k in the grid, verifies w(k, T_{i+1}) >= w(k, T_i).

    Parameters
    ----------
    slice_params_list : list[SVIParams] or pd.DataFrame
        Slices in any order if their expiry times are known, from *T_values*
        or the ``T`` column; otherwise a list sorted by increasing T.
    T_values : np.ndarray, optional
        Expiry time of each slice, in the order the slices are given.
        Defaults to the ``T`` column for a DataFrame.
    k_grid : np.ndarray, optional
        Log-moneyness grid; defaults to 500 points in [-0.5, 0.5].
    tol : float
        Tolerance for negativity.

    Returns
    -------
    bool
        ``True`` if no calendar-spread arbitrage is detected.
    """
    if k_grid is None:
        k_grid = np.linspace(_DEFAULT_K_MIN, _DEFAULT_K_MAX, _DEFAULT_K_POINTS)

    params_list = _to_params_list(slice_params_list)

    # The slices are still in the order given, so this is the only sort.
    if T_values is None and isinstance(slice_params_list, pd.DataFrame):
        T_values = slice_params_list["T"].to_numpy()
    if T_values is not None:
        sort_idx = np.argsort(T_values)
        params_list = [params_list[i] for i in sort_idx]

    for i in range(len(params_list) - 1):
        p_short = params_list[i]
        p_long = params_list[i + 1]

        w_short = svi_total_variance(
            k_grid, p_short.a, p_short.b, p_short.rho, p_short.m, p_short.sigma
        )
        w_long = svi_total_variance(k_grid, p_long.a, p_long.b, p_long.rho, p_long.m, p_long.sigma)

        if np.any((w_long - w_short) < tol):
            return False

    return True


def _to_params_list(
    source: list[SVIParams] | pd.DataFrame,
) -> list[SVIParams]:
    """Convert DataFrame rows to an SVIParams list if needed, keeping their order."""
    if isinstance(source, pd.DataFrame):
        params = []
        for _, row in source.iterrows():
            params.append(
                SVIParams(
                    a=row["a"],
                    b=row["b"],
                    rho=row["rho"],
                    m=row["m"],
                    sigma=row["sigma"],
                )
            )
        return params
    return list(source)


# ---------------------------------------------------------------------------
# Butterfly-penalized SVI fitting (penalty method)
# ---------------------------------------------------------------------------
def _butterfly_penalty(
    x: np.ndarray,
    k_grid: np.ndarray,
) -> float:
    """Sum of squared Durrleman and negative-variance violations on the grid.

    Returns sum( max(0, -g(k_i))^2 ) + sum( max(0, -w(k_i))^2 ). The first
    sum runs over grid points where g is defined (w > 0); the second is
    positive where the total variance is negative, so the penalized
    objective stays finite there and moves the fit toward positive
    variance. The result is zero when no grid point violates the Durrleman
    condition and none has negative total variance.
    """
    params = SVIParams.from_array(x)
    g = durrleman_condition(k_grid, params)
    w = svi_total_variance(k_grid, params.a, params.b, params.rho, params.m, params.sigma)
    g_violations = np.minimum(np.nan_to_num(g, nan=0.0), 0.0)
    w_violations = np.minimum(w, 0.0)
    return float(np.sum(g_violations**2) + np.sum(w_violations**2))


def fit_svi_butterfly_penalized(
    k: np.ndarray,
    w: np.ndarray,
    weights: np.ndarray | None = None,
    lambda_init: float = 1.0,
    lambda_max: float = 1e6,
    lambda_growth: float = 10.0,
    k_grid_points: int = _DEFAULT_K_POINTS,
    max_penalty_iters: int = 10,
) -> SVIParams:
    """Refit SVI with a growing penalty on Durrleman (butterfly) violations.

    Algorithm:
        1. Fit unconstrained SVI.
        2. If butterfly violations exist, re-fit with penalty
           lambda * (sum(max(0, -g(k_i))^2) + sum(max(0, -w(k_i))^2)).
        3. Increase lambda until the check grid shows no violation, lambda
           exceeds lambda_max, or max_penalty_iters rounds have run.

    The check grid is k_grid_points evenly spaced points from min(k) - 0.1
    to max(k) + 0.1, not the default [-0.5, 0.5] diagnostics grid. Only the
    butterfly condition is penalized, and only at those points, so a passing
    result has g(k) >= -1e-10 at the check-grid points; violations between
    or beyond them are not ruled out, and calendar spreads are not
    considered here.

    Parameters
    ----------
    k, w : np.ndarray
        Market data (log-moneyness, total variance).
    weights : np.ndarray, optional
        Per-point fitting weights.
    lambda_init : float
        Starting penalty multiplier.
    lambda_max : float
        Maximum penalty multiplier before giving up.
    lambda_growth : float
        Factor by which lambda increases each iteration.
    k_grid_points : int
        Number of check-grid points, spaced evenly from min(k) - 0.1 to
        max(k) + 0.1, at which the Durrleman condition is evaluated.
    max_penalty_iters : int
        Maximum number of penalty escalation rounds.

    Returns
    -------
    SVIParams
        Fitted parameters with no butterfly violation on the check grid,
        or the last penalized fit when lambda_max or max_penalty_iters stops
        the loop first.
    """
    k_check = np.linspace(
        float(np.min(k)) - 0.1,
        float(np.max(k)) + 0.1,
        k_grid_points,
    )

    # Step 1: unconstrained fit
    params = fit_svi_slice(k, w, weights=weights)

    if check_butterfly_arbitrage(k_check, params):
        logger.info("Unconstrained fit already passes the butterfly check")
        return params

    # Step 2: progressive penalty
    lam = lambda_init
    last_lam = lam
    rounds = 0
    for iteration in range(max_penalty_iters):
        penalty_fn = lambda x: _butterfly_penalty(x, k_check)  # noqa: E731

        params = fit_svi_slice(
            k,
            w,
            weights=weights,
            penalty_fn=penalty_fn,
            penalty_lambda=lam,
            n_restarts=12,
        )
        last_lam = lam
        rounds = iteration + 1

        if check_butterfly_arbitrage(k_check, params):
            logger.info(
                "Butterfly check passed at lambda=%.1f (iteration %d)",
                lam,
                iteration + 1,
            )
            return params

        lam *= lambda_growth
        if lam > lambda_max:
            break

    logger.warning(
        "Butterfly check still failing on the check grid after %d rounds "
        "(last lambda=%.1e); returning the last penalized fit",
        rounds,
        last_lam,
    )
    return params


# ---------------------------------------------------------------------------
# Diagnostics report
# ---------------------------------------------------------------------------
@dataclass
class ArbitrageDiagnostics:
    """Summary of arbitrage conditions for the full surface.

    ``butterfly_free`` is the result of the Durrleman check on the grid. A
    slice can pass it and still have a wing steeper than Lee's bound, which
    ``wings_within_bound`` reports. ``wing_slopes`` holds the left and the
    right slope of each slice.
    """

    butterfly_free: dict[str, bool] = field(default_factory=dict)
    calendar_free: bool = True
    butterfly_violations: dict[str, np.ndarray] = field(default_factory=dict)
    calendar_violation_expiries: list[tuple[str, str]] = field(default_factory=list)
    wing_slopes: dict[str, tuple[float, float]] = field(default_factory=dict)
    wings_within_bound: dict[str, bool] = field(default_factory=dict)


def generate_diagnostics(
    slice_params: pd.DataFrame,
    k_grid: np.ndarray | None = None,
) -> ArbitrageDiagnostics:
    """Run all arbitrage checks and return a structured report.

    Parameters
    ----------
    slice_params : pd.DataFrame
        Output of ``fit_all_slices`` (must include ``expiry``, ``T``,
        and SVI parameter columns).
    k_grid : np.ndarray, optional
        Log-moneyness grid; defaults to 500 points in [-0.5, 0.5].

    Returns
    -------
    ArbitrageDiagnostics
    """
    if k_grid is None:
        k_grid = np.linspace(_DEFAULT_K_MIN, _DEFAULT_K_MAX, _DEFAULT_K_POINTS)

    diag = ArbitrageDiagnostics()
    df = slice_params.sort_values("T").reset_index(drop=True)

    # --- Butterfly and wing slopes (per slice) ---
    for _, row in df.iterrows():
        label = str(row["expiry"])
        params = SVIParams(
            a=row["a"],
            b=row["b"],
            rho=row["rho"],
            m=row["m"],
            sigma=row["sigma"],
        )
        g = durrleman_condition(k_grid, params)
        is_free = _passes_durrleman(g, -1e-10)
        diag.butterfly_free[label] = is_free
        if not is_free:
            diag.butterfly_violations[label] = g
        diag.wing_slopes[label] = wing_slopes(params)
        diag.wings_within_bound[label] = check_wing_slopes(params)

    # --- Calendar spread ---
    params_list = _to_params_list(df)

    for i in range(len(params_list) - 1):
        p_short = params_list[i]
        p_long = params_list[i + 1]

        w_short = svi_total_variance(
            k_grid, p_short.a, p_short.b, p_short.rho, p_short.m, p_short.sigma
        )
        w_long = svi_total_variance(k_grid, p_long.a, p_long.b, p_long.rho, p_long.m, p_long.sigma)

        if np.any((w_long - w_short) < -1e-10):
            label_short = str(df.iloc[i]["expiry"])
            label_long = str(df.iloc[i + 1]["expiry"])
            diag.calendar_violation_expiries.append((label_short, label_long))

    diag.calendar_free = len(diag.calendar_violation_expiries) == 0
    return diag
