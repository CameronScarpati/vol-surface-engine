"""
Surface construction and query layer.

Provides a unified ``VolSurface`` object that wraps the full pipeline:
data loading → IV extraction → SVI calibration → arbitrage diagnostics.

This module is the primary entry point for the dashboard and for
programmatic access to the fitted volatility surface.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from itertools import combinations

import numpy as np
import pandas as pd

from src.arbitrage import ArbitrageDiagnostics, generate_diagnostics
from src.iv_engine import compute_all_iv
from src.svi_fitter import (
    fit_all_slices,
    interpolate_surface,
    svi_total_variance,
)

logger = logging.getLogger(__name__)

__all__ = [
    "NoFittedSliceError",
    "VolSurface",
    "build_surface",
]


class NoFittedSliceError(ValueError):
    """Raised by ``build_surface`` when no expiry slice can be fitted."""


@dataclass
class VolSurface:
    """Fully calibrated volatility surface with diagnostics."""

    chain: pd.DataFrame  # options chain with 'iv' column
    slice_params: pd.DataFrame  # SVI params per expiry
    diagnostics: ArbitrageDiagnostics
    spot: float
    risk_free: float
    div_yield: float

    def iv(self, strike: float, T: float) -> float:
        """Query interpolated implied volatility at (strike, T).

        Between two fitted expiries, total variance is linear in T at fixed
        log-moneyness. Before the first and after the last fitted expiry, the
        volatility of that expiry at the same log-moneyness is held constant.
        """
        F = self.spot * np.exp((self.risk_free - self.div_yield) * T)
        return self._fitted_iv(float(np.log(strike / F)), T)

    def _fitted_iv(self, k: float, T: float) -> float:
        """Implied volatility at log-moneyness *k*, constant beyond each end."""
        if T <= 0:
            return np.nan
        fitted = self.slice_params["T"]
        T_inside = float(np.clip(T, fitted.min(), fitted.max()))
        w = float(np.squeeze(interpolate_surface(k, T_inside, self.slice_params)))
        return float(np.sqrt(max(w, 0.0) / T_inside))

    def fitted_iv_for_chain(self) -> pd.DataFrame:
        """Add ``fitted_iv`` and ``residual`` columns to the chain."""
        df = self.chain.copy()
        fitted = np.empty(len(df))

        for i, (_, row) in enumerate(df.iterrows()):
            T = row["T"]
            S = row["S"]
            r = row["r"]
            q = row["q"]
            K = row["strike"]
            F = S * np.exp((r - q) * T)
            k = np.log(K / F)

            # Find the matching expiry slice
            mask = np.isclose(self.slice_params["T"].values, T, atol=1e-6)
            if mask.any():
                sp = self.slice_params[mask].iloc[0]
                w = svi_total_variance(k, sp["a"], sp["b"], sp["rho"], sp["m"], sp["sigma"])
                w_val = float(np.squeeze(w))
                fitted[i] = float(np.sqrt(max(w_val, 0.0) / T)) if T > 0 else np.nan
            else:
                fitted[i] = self._fitted_iv(k, T)

        df["fitted_iv"] = fitted
        df["residual"] = df["iv"] - df["fitted_iv"]
        return df

    @property
    def expiries(self) -> np.ndarray:
        return self.slice_params["T"].values

    @property
    def expiry_dates(self) -> list:
        if "expiry" in self.slice_params.columns:
            return sorted(self.slice_params["expiry"].unique())
        return []


# Outlier filter: a quote is compared with a quadratic through the quotes around it,
# and dropped when it stands off by more than _OUTLIER_MULTIPLE times the typical
# deviation of the other quotes.
_WINDOW_QUOTES = 7
_WINDOW_STRIKES = 5  # a quadratic passes through any three strikes, and two quotes may be bad
_OUTLIER_MULTIPLE = 5.0
_OUTLIER_MIN_SCALE = 0.004  # 0.4 volatility points, so exact quotes are not over-filtered
_MIN_STRIKES = 5  # the fewest strikes an SVI slice can be fitted to
# Two bad quotes per window are allowed for from this many quotes and strikes on:
_TRIM_MIN_QUOTES = 10
_TRIM_MIN_STRIKES = 9


def _windows(k: np.ndarray, iv: np.ndarray) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """The quotes around each quote: its row, their quadratic basis and their volatilities.

    *k* must be sorted. A window takes the nearest strikes, from both sides in turn,
    until it holds ``_WINDOW_QUOTES`` quotes and ``_WINDOW_STRIKES`` strikes. A call
    and a put, or two contract roots, at one strike support each other in it, but
    cannot fill it. The basis is centred on the quote.
    """
    strikes, first, inverse = np.unique(k, return_index=True, return_inverse=True)
    edges = np.append(first, len(k))
    last = len(strikes) - 1
    for quote, strike in enumerate(inverse):
        low = high = int(strike)
        while (low > 0 or high < last) and (
            edges[high + 1] - edges[low] < _WINDOW_QUOTES or high - low + 1 < _WINDOW_STRIKES
        ):
            if low > 0 and (high == last or strike - low <= high - strike):
                low -= 1
            else:
                high += 1
        window = slice(edges[low], edges[high + 1])
        x = k[window] - k[quote]
        yield quote - int(edges[low]), np.vander(x / (np.abs(x).max() or 1.0), 3), iv[window]


def _local_deviations(k: np.ndarray, iv: np.ndarray) -> np.ndarray:
    """Absolute deviation of each quote from a quadratic through its window.

    Each residual is divided by sqrt(1 - leverage), so a single bad quote has the
    largest deviation in its window, ahead of the correct quotes it pulls on.
    """
    deviations = np.zeros(len(k))
    for i, (row, basis, y) in enumerate(_windows(k, iv)):
        q, _ = np.linalg.qr(basis)
        freedom = 1.0 - q[row] @ q[row]
        if freedom > 1e-6:
            deviations[i] = abs(y[row] - q[row] @ (q.T @ y)) / np.sqrt(freedom)
    return deviations


@cache
def _all_but_two(n: int) -> np.ndarray:
    """Every choice of n - 2 of n rows, one per line."""
    return np.array(list(combinations(range(n), n - 2)))


def _trimmed_deviations(k: np.ndarray, iv: np.ndarray) -> np.ndarray:
    """Absolute deviation of each quote from a quadratic through its window without two quotes.

    The two are chosen to leave the curve closest to the whole window. A distance
    counts only up to the smallest one that can make a quote an outlier, so two bad
    quotes side by side do not pull the curve to themselves.
    """
    limit = _OUTLIER_MULTIPLE * _OUTLIER_MIN_SCALE
    deviations = np.zeros(len(k))
    for i, (row, basis, y) in enumerate(_windows(k, iv)):
        choices = _all_but_two(len(y))
        q, r = np.linalg.qr(basis[choices])
        fits = np.linalg.solve(r, np.einsum("sij,si->sj", q, y[choices])[..., None])[..., 0]
        distances = np.abs(y - fits @ basis.T)
        best = int(np.argmin(np.sum(np.minimum(distances, limit) ** 2, axis=1)))
        deviations[i] = distances[best, row]
    return deviations


def _deviations(k: np.ndarray, iv: np.ndarray) -> np.ndarray:
    """Trimmed deviations if there are enough quotes and strikes, local ones if not."""
    enough = len(k) >= _TRIM_MIN_QUOTES and len(np.unique(k)) >= _TRIM_MIN_STRIKES
    return _trimmed_deviations(k, iv) if enough else _local_deviations(k, iv)


def _typical(deviations: np.ndarray) -> float:
    """The median of *deviations*, at least ``_OUTLIER_MIN_SCALE``."""
    return max(float(np.median(deviations)), _OUTLIER_MIN_SCALE)


def _smile_outliers(k: np.ndarray, iv: np.ndarray) -> np.ndarray:
    """Positions of the quotes of one expiry that stand off the smile around them.

    The quote with the largest deviation is removed while that deviation is more
    than ``_OUTLIER_MULTIPLE`` times the typical deviation of the quotes that would
    remain. The comparison is local, so the level of a steep wing does not count
    against its quotes. At least ``_MIN_STRIKES`` distinct strikes are always kept.

    From ``_TRIM_MIN_QUOTES`` quotes at ``_TRIM_MIN_STRIKES`` strikes on, the
    deviations allow for two bad quotes side by side. Three bad neighbours can
    still be missed. On an expiry with few strikes, so can two, and a correct quote
    at the end of a sharply curved smile can be dropped.
    """
    order = np.argsort(k, kind="stable")
    if len(np.unique(k)) < _MIN_STRIKES:
        return np.array([], dtype=int)
    kept, deviations = order, _deviations(k[order], iv[order])
    outliers: list[int] = []
    while True:
        worst = int(np.argmax(deviations))
        rest = np.delete(kept, worst)
        if len(np.unique(k[rest])) < _MIN_STRIKES:
            break
        remaining = _deviations(k[rest], iv[rest])
        if deviations[worst] <= _OUTLIER_MULTIPLE * _typical(remaining):
            break
        outliers.append(int(kept[worst]))
        kept, deviations = rest, remaining

    # The trimmed curve also sets some correct quotes aside. One comes back when it
    # lies near the curve through all the quotes that are left around it.
    for quote in outliers[::-1]:
        trial = order[np.isin(order, [*kept, quote])]
        deviation = _local_deviations(k[trial], iv[trial])[trial == quote].item()
        if deviation <= _OUTLIER_MULTIPLE * _typical(_local_deviations(k[kept], iv[kept])):
            outliers.remove(quote)
            kept = trial
    return np.array(outliers, dtype=int)


def build_surface(
    chain: pd.DataFrame,
    spot: float,
    risk_free: float,
    div_yield: float,
) -> VolSurface:
    """Full pipeline: IV extraction → SVI fit → arbitrage diagnostics.

    Parameters
    ----------
    chain : pd.DataFrame
        Clean options chain from ``data_loader``.
    spot, risk_free, div_yield : float
        Market parameters.

    Returns
    -------
    VolSurface

    Raises
    ------
    NoFittedSliceError
        If no implied volatility could be extracted, or if every expiry was
        skipped by the SVI fit. One fitted slice is enough to return.
    """
    logger.info("Building volatility surface (%d options)", len(chain))

    # Step 0: Select OTM options only (calls K > F, puts K < F).
    # An OTM price holds no intrinsic value, so it determines the IV more reliably.
    # At-the-money options (|k| < 0.005) are kept for both types.
    F = chain["S"] * np.exp((chain["r"] - chain["q"]) * chain["T"])
    k = np.log(chain["strike"] / F)
    is_call = chain["option_type"] == "call"
    atm_band = k.abs() < 0.005
    otm_mask = (is_call & (k >= 0)) | (~is_call & (k <= 0)) | atm_band
    chain = chain[otm_mask].copy()
    n_otm = otm_mask.sum()
    logger.info("OTM filter: kept %d / %d options", n_otm, len(otm_mask))

    # Step 1: extract implied volatilities
    chain_iv = compute_all_iv(chain)
    n_valid = chain_iv["iv"].notna().sum()
    logger.info("IV extraction complete: %d / %d valid", n_valid, len(chain_iv))
    if n_valid == 0:
        raise NoFittedSliceError(
            "No SVI slice could be fitted: the implied-volatility solve failed for every "
            f"out-of-the-money or at-the-money option in the chain ({len(chain_iv)} tried)"
        )

    # Step 1b: discard IVs that would poison the SVI fit.
    #
    # Two filters applied in sequence:
    # (a) Moneyness filter — remove deep ITM and far OTM options where IV
    #     extraction is unreliable.  Adaptive bounds ensure we keep at least
    #     5 valid IVs per slice for SVI fitting.
    # (b) Per-slice outlier removal — drops stale quotes and data errors, which
    #     stand off the curve through the strikes around them.
    has_iv = chain_iv["iv"].notna()
    F = chain_iv["S"] * np.exp((chain_iv["r"] - chain_iv["q"]) * chain_iv["T"])
    k = np.log(chain_iv["strike"] / F)

    # (a) Moneyness filter: discard far OTM and deep ITM.
    #     Uses asymmetric bounds per option type.  If the initial bounds
    #     would leave fewer than 5 strikes in a slice, skip them there.
    is_call = chain_iv["option_type"] == "call"

    # Start with standard bounds but adapt per slice
    k_call_lo, k_call_hi = -0.20, 0.35
    k_put_lo, k_put_hi = -0.35, 0.20

    too_far = has_iv & (
        (is_call & ((k < k_call_lo) | (k > k_call_hi)))
        | (~is_call & ((k > k_put_hi) | (k < k_put_lo)))
    )

    # Check per-slice survival: if fewer than 5 strikes survive in a slice,
    # don't apply the moneyness filter for that slice.
    n_far_adjusted = 0
    for T_val in chain_iv["T"].unique():
        slice_mask = chain_iv["T"] == T_val
        slice_has_iv = slice_mask & has_iv
        slice_too_far = slice_mask & too_far
        n_surviving = chain_iv.loc[slice_has_iv & ~slice_too_far, "strike"].nunique()
        if n_surviving < 5:
            # Keep all IVs for this slice — not enough survive the filter
            too_far = too_far & ~slice_mask
        else:
            n_far_adjusted += slice_too_far.sum()

    n_far = too_far.sum()
    if n_far > 0:
        chain_iv.loc[too_far, "iv"] = np.nan
        logger.info("Discarded %d far-from-ATM / deep-ITM IVs", n_far)

    # (b) Per-slice outlier removal against the neighbouring strikes.
    n_outlier = 0
    for T_val in chain_iv["T"].unique():
        in_slice = np.flatnonzero((chain_iv["T"] == T_val) & chain_iv["iv"].notna())
        outlier = in_slice[
            _smile_outliers(k.to_numpy()[in_slice], chain_iv["iv"].to_numpy()[in_slice])
        ]
        chain_iv.iloc[outlier, chain_iv.columns.get_loc("iv")] = np.nan
        n_outlier += len(outlier)
    if n_outlier > 0:
        logger.info("Discarded %d per-slice outlier IVs", n_outlier)

    # Step 2: fit SVI per slice
    slice_params = fit_all_slices(chain_iv)
    logger.info("SVI calibration complete: %d slices", len(slice_params))
    if slice_params.empty:
        raise NoFittedSliceError(
            f"No SVI slice could be fitted: {chain_iv['iv'].notna().sum()} implied volatilities "
            f"over {chain_iv['expiry'].nunique()} expiries, but every expiry was skipped for "
            "having fewer than 5 unique strikes or a failed fit (see the logged warnings)"
        )

    # Step 3: arbitrage diagnostics
    diag = generate_diagnostics(slice_params)

    return VolSurface(
        chain=chain_iv,
        slice_params=slice_params,
        diagnostics=diag,
        spot=spot,
        risk_free=risk_free,
        div_yield=div_yield,
    )
