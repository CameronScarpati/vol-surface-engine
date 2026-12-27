"""
Streamlit dashboard for the Volatility Surface Engine

Run with:
    streamlit run dashboard/app.py

The dashboard supports two modes:
1. **Live mode**: downloads the options chain of the chosen ticker via
   yfinance and runs the full pipeline (data → IV → SVI → arbitrage diagnostics).
2. **Placeholder mode**: uses synthetic data to demonstrate visualisations
   without any network dependency.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

if sys.version_info < (3, 10):  # noqa: UP036 - intentional guard for clear error message
    raise RuntimeError(
        f"Python ≥ 3.10 is required (running {sys.version}). "
        "Please recreate your virtualenv with Python 3.10+."
    )

# The matrices here are small, so extra OpenBLAS threads only compete for the
# processor. numpy reads the limit when it is first imported; a value the user
# has set is kept.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import streamlit as st

# Ensure the project root is on sys.path so `src.*` imports work when
# Streamlit is launched from the repo root.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dashboard.components import (  # noqa: E402
    render_arbitrage_diagnostics,
    render_delta_smile,
    render_greeks,
    render_local_vol,
    render_mispricing_table,
    render_residual_heatmap,
    render_smile_slices,
    render_surface_3d,
    render_term_structure,
)
from src.iv_engine import bs_price  # noqa: E402
from src.surface import VolSurface, build_surface  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════
# Page config
# ═══════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Vol Surface Engine",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════════════════════════════
# Sidebar
# ═══════════════════════════════════════════════════════════════════════════

st.sidebar.title("Volatility Surface Engine")
st.sidebar.markdown("**Implied Volatility Surface with Arbitrage Diagnostics**")

data_source = st.sidebar.radio(
    "Data source",
    ["Placeholder (synthetic)", "Live (yfinance)"],
    index=0,
    help="Placeholder uses synthetic BS prices; Live downloads the ticker's chain.",
)

if data_source == "Live (yfinance)":
    symbol = st.sidebar.text_input("Ticker", value="SPY")
else:
    symbol = "SPY"

st.sidebar.markdown("---")

st.sidebar.markdown("### Pipeline")
st.sidebar.markdown(
    "1. **Data**: options chain ingestion and cleaning\n"
    "2. **IV engine**: Newton-Raphson with Brent fallback\n"
    "3. **SVI fit**: multi-start L-BFGS-B, then least squares\n"
    "4. **Arbitrage checks**: Durrleman, wing-slope and calendar diagnostics\n"
    "5. **Greeks**: BS sensitivities from the fitted surface\n"
    "6. **Local vol**: Dupire's formula"
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Author:** Cameron Scarpati\n\nVanderbilt CS + Mathematics")
st.sidebar.markdown(
    "Gatheral (2004) · "
    "[Gatheral & Jacquier (2014)](https://doi.org/10.1080/14697688.2013.819986) · "
    "[Durrleman (2010)](https://doi.org/10.1007/s00780-009-0112-1) · "
    "[Lee (2004)](https://doi.org/10.1111/j.0960-1627.2004.00200.x) · "
    "Dupire (1994)"
)


# ═══════════════════════════════════════════════════════════════════════════
# Placeholder data generator
# ═══════════════════════════════════════════════════════════════════════════


@st.cache_data(show_spinner="Generating synthetic surface \u2026", max_entries=1)
def _generate_placeholder(today: pd.Timestamp) -> VolSurface:
    """Build a synthetic volatility surface from a known smile formula.

    The expiries are dated from *today*, which is also the cache key, so a
    server that keeps running does not show expiries in the past.

    Mirrors scripts/generate_synthetic_data.py: an inverted ATM term
    structure, a maturity-dependent negative skew, and a smile term.
    That formula produces realistic SPY-like levels (roughly 19% ATM at 7
    days easing to 16% at one year) and is known to admit clean SVI fits,
    so the demo surface looks like the real pipeline output without any
    network dependency.
    """
    spot = 585.0
    r = 0.0435
    q = 0.013

    T_values = np.array([7, 14, 30, 60, 90, 120, 180, 270, 365]) / 365.25

    def synthetic_iv(k: np.ndarray, T: float) -> np.ndarray:
        atm = 0.16 + 0.03 * np.exp(-2.0 * T)
        skew = -0.12 * (1.0 + 0.5 / (T + 0.05)) * k
        smile = 0.15 * k**2
        return np.clip(atm + skew + smile, 0.05, 1.5)

    rng = np.random.default_rng(42)
    rows: list[dict] = []

    for T in T_values:
        expiry_date = today + pd.Timedelta(days=round(float(T) * 365.25))
        # Quote strikes inside a maturity-appropriate band
        moneyness_range = min(0.05 + 0.25 * np.sqrt(T), 0.35)
        n_strikes = max(15, int(40 * np.sqrt(T)))
        k_values = np.linspace(-moneyness_range, moneyness_range, n_strikes)
        strikes = spot * np.exp(k_values)

        iv_true = synthetic_iv(k_values, float(T))

        for K, iv in zip(strikes, iv_true, strict=True):
            # Small quote noise, slightly wider for short expiries
            noise = rng.normal(0, 0.0015 + 0.0008 / np.sqrt(T))
            iv_noisy = max(iv + noise, 0.03)

            for otype in ["call", "put"]:
                price = bs_price(spot, K, T, r, q, iv_noisy, otype)
                if price < 0.01:  # under one cent, the bid would exceed the mid
                    continue
                spread = max(0.02, price * rng.uniform(0.02, 0.08))
                bid = max(0.01, price - spread / 2)
                ask = price + spread / 2

                rows.append(
                    {
                        "expiry": expiry_date,
                        "strike": K,
                        "option_type": otype,
                        "mid_price": price,
                        "bid": bid,
                        "ask": ask,
                        "volume": int(rng.integers(10, 5000)),
                        "open_interest": int(rng.integers(100, 50000)),
                        "S": spot,
                        "r": r,
                        "q": q,
                        "T": T,
                        "low_confidence": spread / price > 0.20 if price > 0 else True,
                    }
                )

    chain = pd.DataFrame(rows)
    return build_surface(chain, spot, r, q)


# ═══════════════════════════════════════════════════════════════════════════
# Live data loader
# ═══════════════════════════════════════════════════════════════════════════


@st.cache_data(show_spinner="Fetching live options data …", ttl=300)
def _load_live(symbol: str) -> tuple[VolSurface, bool]:
    """Surface of the live chain, and whether its risk-free rate is the default."""
    from src.data_loader import load_options

    opts = load_options(symbol, use_cache=False)
    surface = build_surface(opts.chains, opts.spot, opts.risk_free, opts.div_yield)
    return surface, opts.rate_is_default


# ═══════════════════════════════════════════════════════════════════════════
# Main layout
# ═══════════════════════════════════════════════════════════════════════════


def main() -> None:
    st.title("Volatility Surface Engine")

    # Methodology overview
    st.markdown(
        "Constructs an implied volatility surface by fitting the "
        "**SVI parameterization** (Gatheral 2004) to market options data, then "
        "checks **no-butterfly arbitrage** via the Durrleman (2004) condition and "
        "Lee's (2004) bound on the wing slopes, checks **no-calendar-spread arbitrage** "
        "via total-variance monotonicity, and reports any violations as diagnostics. "
        "The fitted surface is then used to derive "
        "**Black-Scholes Greeks** and **Dupire local volatility**. This is a learning "
        "project, not production pricing infrastructure."
    )

    # Load data
    today = pd.Timestamp.now().normalize()
    if data_source == "Live (yfinance)":
        try:
            surface, rate_is_default = _load_live(symbol)
        except Exception as exc:
            st.error(f"Failed to load live data: {exc}")
            st.info("Falling back to placeholder data.")
            surface = _generate_placeholder(today)
        else:
            if rate_is_default:
                st.info(
                    f"The risk-free rate of {surface.risk_free:.2%} is a built-in default: "
                    "FRED_API_KEY is not set or the request to FRED failed."
                )
            if surface.div_yield == 0.0:
                st.info(
                    "The dividend yield is set to zero: the dividend request failed or "
                    "returned no dividend in the last 12 months."
                )
    else:
        surface = _generate_placeholder(today)

    chain = surface.chain
    sp = surface.slice_params

    # ── Summary metrics ──────────────────────────────────────────────────
    col1, col2, col3, col4, col5, col6 = st.columns(6)
    col1.metric("Spot", f"${surface.spot:.2f}")
    col2.metric("Risk-Free Rate", f"{surface.risk_free:.2%}")
    col3.metric("Div Yield", f"{surface.div_yield:.3%}")
    col4.metric("Expiry Slices", f"{len(sp)}")

    # Aggregate fit quality
    if not sp.empty:
        avg_r2 = sp["r_squared"].mean()
        avg_rmse = sp["rmse"].mean()
        col5.metric("Avg R²", f"{avg_r2:.4f}")
        col6.metric("Avg RMSE", f"{avg_rmse:.1e}")

    st.markdown("---")

    # ── Tab-based navigation for clean organization ──────────────────────
    tab_surface, tab_smiles, tab_greeks, tab_localvol, tab_arb, tab_term = st.tabs(
        [
            "Volatility Surface",
            "Smile Analysis",
            "Greeks",
            "Local Volatility",
            "Arbitrage Diagnostics",
            "Term Structure",
        ]
    )

    # ── Tab 1: Volatility Surface ────────────────────────────────────────
    with tab_surface:
        left, right = st.columns([3, 2])
        with left:
            st.caption(
                "**3-D volatility surface.** Implied volatility plotted against "
                "strike (moneyness) and time to expiry. The surface is built by "
                "fitting a Stochastic Volatility Inspired (SVI) model to each "
                "expiry slice, then interpolating across tenors. A smooth, "
                "well-behaved surface indicates a consistent fit across strikes and tenors."
            )
            render_surface_3d(chain, sp, surface.spot, surface.risk_free, surface.div_yield)

        with right:
            st.caption(
                "**Volatility smile per expiry.** Each curve shows the SVI fit "
                "for a single expiry overlaid on market-observed IVs. The "
                "characteristic 'smile' or 'skew' shape reflects how out-of-the-"
                "money puts trade at higher implied vols than ATM options, driven "
                "by demand for downside protection and the leverage effect."
            )
            render_smile_slices(chain, sp, surface.spot, surface.risk_free, surface.div_yield)

        st.markdown("---")

        st.caption(
            "**Residual heatmap.** Difference between market-observed IV and "
            "the SVI model fit, mapped across strike and expiry. Large residuals "
            "highlight options where the model deviates from the market: "
            "potential mispricings or areas where the SVI parameterization "
            "struggles (e.g. deep OTM wings, illiquid strikes)."
        )
        render_residual_heatmap(chain, sp, surface.spot, surface.risk_free, surface.div_yield)

    # ── Tab 2: Smile Analysis (delta-space + mispricing) ─────────────────
    with tab_smiles:
        left2, right2 = st.columns([3, 2])
        with left2:
            st.caption(
                "**Delta-space smile.** IV plotted against Black-Scholes "
                "delta, a standard delta-space quoting convention. "
                "Normalises across expiries so skew and convexity are directly "
                "comparable. The 25Δ risk-reversal and butterfly are read where "
                "the fitted slice first reaches 25Δ, the put below the forward "
                "and the call above it, also where the quotes end sooner. A dash "
                "marks an expiry whose fitted slice does not reach it there "
                "within a log-moneyness of 1."
            )
            render_delta_smile(chain, sp, surface.spot, surface.risk_free, surface.div_yield)
        with right2:
            st.caption(
                "**Mispricing table.** Options with the largest absolute "
                "residuals between market IV and the SVI fit. These are the "
                "options that diverge most from the SVI fit, typically "
                "indicating data quality issues or strikes the model fits "
                "poorly."
            )
            render_mispricing_table(
                chain,
                sp,
                surface.spot,
                surface.risk_free,
                surface.div_yield,
            )

    # ── Tab 3: Greeks ────────────────────────────────────────────────────
    with tab_greeks:
        st.caption(
            "**Greeks surface.** Black-Scholes sensitivities (Δ, Γ, ν, Θ, call "
            "convention) computed from the fitted SVI total variance at 80 strikes "
            "across the quoted range of each fitted expiry slice. These are the "
            "quantities that drive hedging and risk management once a surface has been fit."
        )
        render_greeks(chain, sp, surface.spot, surface.risk_free, surface.div_yield)

    # ── Tab 4: Local Volatility ──────────────────────────────────────────
    with tab_localvol:
        st.caption(
            "**Local volatility (Dupire).** σ_loc(K, T) computed from the fitted "
            "implied volatility surface via Dupire's formula. A cell is blank where "
            "total variance falls with maturity, where the Durrleman g(k) is at most 0.01, "
            "where the value lies outside 0.02 to 0.80, where these rules blank at least "
            "three quarters of the cells around it, or where its log-moneyness lies beyond "
            "the quotes of its expiry or of the one before or after it. The result is "
            "Gaussian-smoothed, so this is a display estimate of the "
            "instantaneous volatility the fitted surface implies."
        )
        render_local_vol(chain, sp, surface.spot, surface.risk_free, surface.div_yield)

    # ── Tab 5: Arbitrage Diagnostics ─────────────────────────────────────
    with tab_arb:
        st.caption(
            "**Arbitrage diagnostics.** Static no-arbitrage conditions checked "
            "across the surface. *Butterfly arbitrage* is checked via the "
            "Durrleman (2004) condition, which requires the risk-neutral density "
            "to be non-negative at every strike, and via Lee's (2004) bound on the wing "
            "slopes: far from the money, total variance may grow no faster than 2|k|. "
            "*Calendar-spread arbitrage* is checked by requiring that total variance does "
            "not fall with time to expiry."
        )
        render_arbitrage_diagnostics(sp, surface.diagnostics)

    # ── Tab 6: Term Structure ────────────────────────────────────────────
    with tab_term:
        st.caption(
            "**ATM term structure.** At-the-money implied volatility as a "
            "function of time to expiry. An upward-sloping curve is typical "
            "in calm markets (mean-reversion expectation), while inversion "
            "signals near-term event risk or elevated short-dated demand."
        )
        render_term_structure(chain, sp)


if __name__ == "__main__":
    main()
