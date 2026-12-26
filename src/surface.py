"""
Surface construction and query layer.

Provides a unified ``VolSurface`` object that wraps the full pipeline:
data loading → IV extraction → SVI calibration → arbitrage diagnostics.

This module is the primary entry point for the dashboard and for
programmatic access to the fitted volatility surface.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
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


# Outlier filter: a quote is compared with a quadratic through a window of
# consecutive strikes, and dropped when it stands off by more than
# _OUTLIER_MULTIPLE times the typical deviation of the other quotes.
_OUTLIER_WINDOW = 7
_OUTLIER_MULTIPLE = 5.0
_OUTLIER_MIN_SCALE = 0.005  # half a volatility point, so exact quotes are not over-filtered
_MIN_STRIKES = 5  # the fewest strikes an SVI slice can be fitted to
_TRIM_MIN_QUOTES = 10  # from this many quotes on, two bad ones per window are allowed for
_TRIM_SUBSETS = np.array(list(combinations(range(_OUTLIER_WINDOW), _OUTLIER_WINDOW - 2)))


def _local_deviations(k: np.ndarray, iv: np.ndarray) -> np.ndarray:
    """Absolute deviation of each quote from a quadratic through its neighbours.

    *k* must be sorted. The window has up to ``_OUTLIER_WINDOW`` consecutive
    quotes, centred on the quote except near the ends of the smile. Each
    residual is divided by sqrt(1 - leverage), so a single bad quote has the
    largest deviation in its window, ahead of the correct quotes it pulls on.
    """
    n = len(k)
    size = min(_OUTLIER_WINDOW, n)
    deviations = np.zeros(n)
    for i in range(n):
        start = min(max(i - size // 2, 0), n - size)
        window = slice(start, start + size)
        x = k[window] - k[i]
        x = x / (np.abs(x).max() or 1.0)
        q, _ = np.linalg.qr(np.vander(x, 3))
        residual = iv[i] - q[i - start] @ (q.T @ iv[window])
        freedom = 1.0 - q[i - start] @ q[i - start]
        if freedom > 1e-6:
            deviations[i] = abs(residual) / np.sqrt(freedom)
    return deviations


def _trimmed_deviations(k: np.ndarray, iv: np.ndarray) -> np.ndarray:
    """Deviation of each quote from a quadratic through the best five of its window.

    The five of the seven quotes that lie closest to a common quadratic are
    used, so two bad quotes side by side do not pull the curve to themselves.
    """
    n = len(k)
    deviations = np.zeros(n)
    for i in range(n):
        start = min(max(i - _OUTLIER_WINDOW // 2, 0), n - _OUTLIER_WINDOW)
        window = slice(start, start + _OUTLIER_WINDOW)
        x = k[window] - k[i]
        basis = np.vander(x / (np.abs(x).max() or 1.0), 3)
        q, r = np.linalg.qr(basis[_TRIM_SUBSETS])
        y = iv[window][_TRIM_SUBSETS]
        proj = np.einsum("sij,si->sj", q, y)
        cost = np.sum((y - np.einsum("sij,sj->si", q, proj)) ** 2, axis=1)
        cost[np.abs(r[:, 2, 2]) < 1e-6] = np.inf
        best = int(np.argmin(cost))
        deviations[i] = abs(iv[i] - np.linalg.solve(r[best].T, basis[i - start]) @ proj[best])
    return deviations


def _smile_outliers(k: np.ndarray, iv: np.ndarray) -> np.ndarray:
    """Positions of the quotes of one expiry that stand off the smile around them.

    The quote with the largest local deviation is removed while that deviation
    is more than ``_OUTLIER_MULTIPLE`` times the median deviation of the quotes
    that would remain (at least ``_OUTLIER_MIN_SCALE``). The comparison is
    local, so the level of a steep wing does not count against its quotes. At
    least ``_MIN_STRIKES`` distinct strikes are always kept.

    From ``_TRIM_MIN_QUOTES`` quotes on, the deviations allow for two bad quotes
    side by side. Three bad neighbours can still be missed.
    """
    order = np.argsort(k, kind="stable")
    kept = order
    outliers: list[int] = []
    while len(kept) > _MIN_STRIKES:
        measure = _trimmed_deviations if len(kept) >= _TRIM_MIN_QUOTES else _local_deviations
        deviations = measure(k[kept], iv[kept])
        worst = int(np.argmax(deviations))
        rest = np.delete(kept, worst)
        if len(np.unique(k[rest])) < _MIN_STRIKES:
            break
        if len(rest) < _TRIM_MIN_QUOTES:
            measure = _local_deviations
        scale = max(float(np.median(measure(k[rest], iv[rest]))), _OUTLIER_MIN_SCALE)
        if deviations[worst] <= _OUTLIER_MULTIPLE * scale:
            break
        outliers.append(int(kept[worst]))
        kept = rest

    # The trimmed curve also sets some correct quotes aside. One comes back when it
    # lies near the curve through all the quotes that are left around it.
    for quote in outliers[::-1]:
        scale = max(float(np.median(_local_deviations(k[kept], iv[kept]))), _OUTLIER_MIN_SCALE)
        trial = order[np.isin(order, [*kept, quote])]
        deviation = _local_deviations(k[trial], iv[trial])[trial == quote].item()
        if deviation <= _OUTLIER_MULTIPLE * scale:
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
