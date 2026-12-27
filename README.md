# Volatility Surface Engine

[![CI](https://github.com/CameronScarpati/vol-surface-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/CameronScarpati/vol-surface-engine/actions/workflows/ci.yml)

A learning project: an end-to-end volatility surface tool that fetches live equity options data, extracts implied volatility with Newton-Raphson and Brent root-finding, calibrates per-expiry SVI parameterizations (Gatheral 2004), checks no-arbitrage conditions (Durrleman's butterfly condition, Lee's bound on the wing slopes, and calendar-spread monotonicity) and reports violations as diagnostics, and exposes the full surface, including Dupire local vol, Greeks, and residual diagnostics, through an interactive Streamlit dashboard.

The Python code is split across a modular numerical engine, an interactive Streamlit dashboard, and a pytest suite. Built from scratch with a focus on numerical robustness and clean architecture. It is exploratory rather than production pricing infrastructure; see [Scope and Limitations](#scope-and-limitations).

---

## What It Does

```mermaid
flowchart LR
    data["<b>Market data</b><br/>yfinance options chains<br/>FRED 3M T-bill rate<br/>dividend yield estimate"]
    clean["<b>Data pipeline</b><br/>volume and OI filters<br/>moneyness bounds<br/>bid-ask validation"]
    iv["<b>IV extraction</b><br/>Newton-Raphson<br/>Brent fallback<br/>local outlier removal"]
    svi["<b>SVI calibration</b><br/>multi-start L-BFGS-B<br/>and least squares<br/>per expiry slice"]
    arb["<b>Arbitrage checks</b><br/>Durrleman butterfly<br/>Lee wing slopes<br/>calendar monotonicity"]
    dash["<b>Dashboard</b><br/>3D surface and smiles<br/>Greeks and local vol<br/>residuals and diagnostics"]
    data --> clean --> iv --> svi --> arb --> dash
```

---

## Results

The figures below come from running the full pipeline on the bundled synthetic options chain (`data/spy_options.parquet`), so anyone can redraw them with one command, run in the clone and virtual environment of the [Quick Start](#quick-start); its install step needs a network connection, the script does not:

```bash
pip install -e ".[dev]" && python scripts/generate_readme_figures.py
```

The script rewrites the three tracked PNG files in `docs/`, and their bytes can differ from the committed ones: the processor moves the fitted curves slightly, the local matplotlib font changes the lettering, and the matplotlib version is written into each file. To restore the committed figures, run `git checkout -- docs/`.

The chain is generated from known smile and term-structure formulas with a fixed seed, which makes it a controlled testbed: the fits below can be compared with a known formula, and the numbers say nothing about fit quality on live market data. The generator keeps prices at 5 cents or more, which sets 46 of the 245 fitted quotes (20 of 30 at 7 days), and those quotes no longer carry the volatility of the formula. From 90 days on, each fit stays within about half a volatility point of the formula at the fitted quotes. The 7-day curve misses quotes by almost 6 points, and the at-the-money level of the fits rises from 14% at 7 days to 18% at 30 days and falls to 16% at 365 days, while the formula falls throughout.

![Scatter of extracted implied volatilities with fitted SVI curves for the 7, 30, 180, and 365 day expiries. Short-dated smiles are steep and convex; long-dated smiles flatten out. The 180 and 365 day curves track their scatter closely, the 30 day curve misses some quotes, and the 7 day curve misses quotes by almost 6 volatility points.](docs/smile_fits.png)

*Per-expiry SVI fits over extracted implied volatilities. Average R² across the 8 slices is 0.995 on this chain.*

![Heatmap of the fitted implied volatility surface over log-moneyness and days to expiry. Volatility is highest for short-dated wings, and the at-the-money level rises from 14% at 7 days to 18% at 30 days and falls to 16% at 365 days.](docs/surface_heatmap.png)

*The fitted surface, interpolated linearly in total variance between expiry slices. The color scale clips the extreme short-dated wings at the 97th percentile so the smile shape stays visible.*

![Line chart of the Durrleman condition g of k for four fitted slices. The 180 and 365 day curves stay above zero. The 30 day slice dips slightly below zero near k equal to 0.3 and the 7 day slice falls just below zero at the left end of the grid, and the butterfly check flags both.](docs/durrleman_diagnostic.png)

*The butterfly diagnostic in action: g(k) for the 30-day slice dips below zero, and the check reports that violation rather than repairing the fit. On this synthetic chain the diagnostics flag butterfly violations on three of the four shortest slices (7, 30 and 60 days), a wing slope above Lee's bound at 60 days (at 14 days the result depends on the processor) and calendar-ordering violations on several adjacent pairs.*

---

## Technical Highlights

| Component | Implementation | Why It Matters |
|-----------|---------------|----------------|
| **IV Extraction** | Newton-Raphson with Brenner-Subrahmanyam seed + Brent fallback; price error below $10^{-8}$ or volatility step below $10^{-10}$ | Robust convergence even in low-vega regions where naïve solvers fail |
| **SVI Calibration** | 5-parameter raw SVI per slice; multi-start L-BFGS-B (9 starts: 1 heuristic plus 8 random, one RNG with fixed seed 42), the best three finished by least squares; OI-weighted objective | Captures smile shape with low total-variance RMSE (< 0.01 on synthetic round-trip data) while avoiding local minima |
| **Arbitrage Diagnostics** | Durrleman butterfly condition $g(k) \geq 0$; Lee's bound on the wing slopes, $b(1 \pm \rho) \leq 2$; calendar-spread $\partial w / \partial T \geq 0$ | Detects static-arbitrage violations and flags them; a butterfly-penalized refit is implemented but is not enabled in the default build (the surface is arbitrage-checked, not guaranteed arbitrage-free) |
| **Local Volatility** | Dupire (1994) via analytic SVI derivatives + finite-difference $\partial w / \partial T$; Gaussian-smoothed output | Estimates the instantaneous volatility implied by the fitted surface, masked to 0.02 to 0.80 and smoothed for display |
| **Greeks** | Black-Scholes $\Delta$, $\Gamma$, $\nu$, $\Theta$ (call convention) at 80 strikes across the quoted range of each fitted expiry slice | Greeks profiles across strike for every fitted expiry, rather than per-contract point estimates |
| **Data Pipeline** | Adaptive multi-stage filtering: volume/OI, moneyness bounds, bid-ask validation, and, after IV extraction, removal of quotes that stand off a curve through the neighbouring strikes (two side by side from about ten strikes on) | Handles noisy real-world data: wide spreads flagged, stale quotes removed |
| **Dashboard** | 8 interactive Plotly panels in Streamlit; live + synthetic modes | Full analytical toolkit: 3D surface, smile slices, delta-space, residual heatmap, arbitrage diagnostics |
| **Testing** | pytest; unit tests per module, golden values pinned to external references, end-to-end integration; CI on Python 3.10 to 3.13 | Round-trip IV recovery plus values computed outside the codebase (textbook Black-Scholes cases, high-precision recomputation, a known arbitrage-violating SVI slice from the literature) |

---

## Methodology

<details>
<summary><strong>Implied Volatility Extraction</strong></summary>

IV is extracted from market mid-prices by root-finding on the Black-Scholes pricing function with continuous dividend yield, with Newton-Raphson first and Brent's method where it fails:

$$C = S e^{-qT} N(d_1) - K e^{-rT} N(d_2)$$

$$d_1 = \frac{\ln(S/K) + (r - q + \sigma^2/2)T}{\sigma\sqrt{T}}, \quad d_2 = d_1 - \sigma\sqrt{T}$$

The solver uses a Brenner-Subrahmanyam initial guess ($\sigma_0 \approx \sqrt{2\pi/T} \cdot C/S$) and stops at a price error below $10^{-8}$ or a volatility step below $10^{-10}$. Brent's method takes over where a Newton step reaches near-zero vega or the iteration does not converge, as for 149 of the 245 quotes fitted on the bundled chain.
</details>

<details>
<summary><strong>SVI Parameterization</strong></summary>

Each expiry slice is fit to the raw SVI model (Gatheral 2004), which parameterizes total implied variance as a function of log-moneyness $k = \ln(K/F)$:

$$w(k) = a + b\left[\rho(k - m) + \sqrt{(k - m)^2 + \sigma^2}\right]$$

Five parameters per slice: $a$ (variance level), $b$ (average wing slope), $\rho$ (skew), $m$ (translation), $\sigma$ (curvature). Calibrated via multi-start L-BFGS-B with 8 random restarts to escape local minima. The best three results are then finished by bounded least squares, because the total variances of short expiries are so small that L-BFGS-B stops before the minimum.
</details>

<details>
<summary><strong>No-Arbitrage Diagnostics</strong></summary>

The surface is checked for static arbitrage via:

**Butterfly arbitrage.** The Durrleman (2004) condition requires the risk-neutral density to be non-negative:

$$g(k) = \left(1 - \frac{k w'}{2w}\right)^2 - \frac{(w')^2}{4}\left(\frac{1}{w} + \frac{1}{4}\right) + \frac{w''}{2} \geq 0 \quad \forall k$$

**Wing slopes.** Far from the money, total variance may grow no faster than $2|k|$ (Lee 2004). A fitted slice grows there like a straight line, with slope $b(1 - \rho)$ on the left and $b(1 + \rho)$ on the right, so neither may exceed 2. With wing slope $\beta > 0$, $g(k)$ tends to $(4 - \beta^2)/16$, which is negative for $\beta > 2$. The butterfly check can miss this, because its grid ends at $k = \pm 0.5$. On the bundled chain the wing check flags the 60-day slice, whose right slope is 3.96. The 14-day slice passes the butterfly check, and its wing result depends on the processor: the quotes end at $k = 0.18$, curves with right slopes of 1.5 and 3.5 match them equally well, and rounding decides on which side of 2 the fit ends. A steep wing is reported and never repaired, and a slice within the bound can still have $g(k) < 0$ beyond the grid.

**Calendar-spread arbitrage.** Total variance must be non-decreasing in time: $\partial w / \partial T \geq 0$.

A penalized refit that escalates $\lambda$ to push $g(k) \geq 0$ is implemented (`fit_svi_butterfly_penalized` in `arbitrage.py`), but the default `build_surface` pipeline only detects and reports violations through `generate_diagnostics`; it does not invoke the penalized refit. The surface is therefore arbitrage-checked, not guaranteed arbitrage-free.
</details>

<details>
<summary><strong>Local Volatility (Dupire)</strong></summary>

The fitted SVI surface is used to extract Dupire (1994) local volatility. In theory it is the unique diffusion coefficient consistent with a complete, arbitrage-free set of European option prices; here it is computed from the fitted slices, so it inherits their fit error:

$$\sigma_{\text{loc}}^2(K,T) = \frac{\partial w / \partial T}{\left(1 - \frac{k w'}{2w}\right)^2 - \frac{(w')^2}{4}\left(\frac{1}{w} + \frac{1}{4}\right) + \frac{w''}{2}}$$

where the numerator uses finite differences across SVI slices and the denominator uses analytical SVI derivatives. The dashboard leaves a cell blank under any of five rules: total variance falls with maturity there, $g(k)$ is at most 0.01, the local volatility lies outside 0.02 to 0.80, the first three rules blank at least three quarters of the cells around it, or its log-moneyness lies beyond the quotes of its expiry or of the one before or after it. Expiries that are too short or too close together are left out and named on the page. The values are Gaussian-smoothed, so the plotted surface is a display estimate rather than the exact Dupire solution.
</details>

<details>
<summary><strong>Greeks & Delta-Space Analysis</strong></summary>

Black-Scholes Greeks ($\Delta$, $\Gamma$, $\nu$, $\Theta$, call convention) are computed from the fitted SVI total variance at 80 strikes across the quoted range of each fitted expiry slice. Greeks are not computed between expiries; the 3D view connects the fitted slices. The dashboard includes delta-space smile views with 25$\Delta$ risk-reversal and butterfly metrics, whose 25$\Delta$ strikes are solved on the fitted curve.
</details>

---

## Quick Start

```bash
git clone https://github.com/CameronScarpati/vol-surface-engine.git
cd vol-surface-engine

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Launch dashboard (synthetic mode works offline, live mode fetches delayed yfinance quotes)
streamlit run dashboard/app.py

# Run tests
python -m pytest tests/ -v
```

To fetch and cache live options data for any ticker:

```bash
python data/download.py              # default: SPY
python data/download.py --symbol AAPL
```

A successful download, from this script or from the dashboard's live mode, is saved under `data/cache/` in a file named after the symbol, which git ignores. `load_options("AAPL")` then reads that file; `load_options("SPY")` falls back to the bundled chain when no SPY download exists. The bundled chain `data/spy_options.parquet` changes only when you run `scripts/generate_synthetic_data.py` (or `data/download.py --synthetic`), which dates a new one from today. The tests that read the bundled chain then stop on a file digest check until you restore it with `git checkout -- data/spy_options.parquet`.

---

## Project Structure

```
vol-surface-engine/
├── .github/
│   └── workflows/ci.yml           # GitHub Actions CI (lint, format, types + test matrix)
├── data/
│   ├── download.py                # CLI: fetch real options data
│   └── spy_options.parquet        # Bundled synthetic chain (downloads go to data/cache/)
├── docs/
│   ├── smile_fits.png             # README figure: per-expiry SVI fits
│   ├── surface_heatmap.png        # README figure: fitted surface
│   └── durrleman_diagnostic.png   # README figure: butterfly diagnostic
├── src/
│   ├── __init__.py                # Public API: VolSurface, build_surface, …
│   ├── data_loader.py             # Options chain fetching + cleaning
│   ├── iv_engine.py               # Black-Scholes + Newton-Raphson and Brent IV solver
│   ├── svi_fitter.py              # SVI calibration per expiry slice
│   ├── arbitrage.py               # Durrleman, wing-slope + calendar-spread checks
│   └── surface.py                 # Pipeline orchestrator (VolSurface)
├── dashboard/
│   ├── app.py                     # Streamlit main app
│   └── components/
│       ├── helpers.py             # Shared computation helpers
│       ├── surface_3d.py          # 3D volatility surface (Plotly)
│       ├── smile_slice.py         # Per-expiry smile with bid-ask bands
│       ├── delta_smile.py         # Delta-space smile (25Δ RR/BF metrics)
│       ├── greeks.py              # Greeks surface (Δ, Γ, ν, Θ)
│       ├── local_vol.py           # Local volatility via Dupire's formula
│       ├── residual_heatmap.py    # Strike × expiry mispricing heatmap
│       ├── arbitrage_diag.py      # Durrleman g(k), wing-slope + calendar diagnostics
│       └── term_structure.py      # ATM term structure + mispricing table
├── scripts/
│   ├── generate_synthetic_data.py # Synthetic data generator
│   ├── generate_readme_figures.py # Renders the README figures offline
│   └── plot_iv_smiles.py          # Quick IV smile visualization
├── tests/
│   ├── conftest.py                # Shared fixtures + synthetic data helpers
│   ├── test_data_loader.py        # Data layer unit tests
│   ├── test_iv_engine.py          # IV engine unit tests
│   ├── test_svi_fitter.py         # SVI fitter unit tests
│   ├── test_arbitrage.py          # Arbitrage diagnostics unit tests
│   ├── test_golden_values.py      # Golden values pinned to external references
│   ├── test_surface.py            # Surface construction and queries
│   ├── test_dashboard.py          # Dashboard panels and error messages
│   ├── test_download.py           # Summary printed by data/download.py
│   ├── test_plot_iv_smiles.py     # Title and messages of the smile plot
│   ├── test_committed_chain.py    # README figures for the bundled chain
│   ├── test_readme_figures.py     # Colors of the README figures
│   └── test_integration.py        # End-to-end pipeline tests
├── LICENSE
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Tech Stack

| Layer | Technologies |
|-------|-------------|
| **Numerical Engine** | Python, NumPy, SciPy (L-BFGS-B, least squares, Brent root-finding), Pandas |
| **Visualization** | Plotly (3D surfaces, interactive charts), Streamlit |
| **Market Data** | yfinance (options chains, spot prices), FRED API (risk-free rate) |
| **Testing & CI** | pytest, GitHub Actions (Python 3.10 to 3.13 matrix) |
| **Code Quality** | Ruff (linting + formatting), mypy (type checking), pyproject.toml configuration |

---

## Scope and Limitations

This is a personal learning project for working through the mechanics of volatility surface construction. It is exploratory rather than production pricing infrastructure, and a few things are worth stating plainly:

- **Arbitrage is checked, not enforced.** The default `build_surface` pipeline fits SVI per slice and then runs `generate_diagnostics` to detect butterfly, wing-slope and calendar-spread violations. A butterfly-penalized refit (`fit_svi_butterfly_penalized`) exists but is not wired into the default build, so the surface is arbitrage-checked, not guaranteed arbitrage-free.
- **Non-negative total variance is reported, not enforced.** `fit_svi_slice` evaluates the minimum of each fitted slice, $a + b\sigma\sqrt{1 - \rho^2}$ (Gatheral and Jacquier 2014, section 3.1), and logs a warning when it is negative; the fit is still returned. On the committed synthetic chain two of the eight slices (180 and 365 days) fail this condition: $\rho$ is on its lower bound of $-0.999$ for both, with minimum total variance $-0.0059$ and $-0.0023$ reached between $k = 10$ and $k = 11$. The fitted quotes span $k$ from $-0.25$ to $0.18$ and the butterfly check runs on $[-0.5, 0.5]$, so both slices pass that check and the negative region lies far outside the data. `fit_svi_slice` also logs a warning when a fitted parameter stops on one of its bounds, which happens on this chain at 7, 60, 90, 180 and 365 days.
- **Accuracy numbers are on synthetic data.** The reported fit quality (R² and RMSE) comes from round-trip tests on synthetic Black-Scholes prices. RMSE is measured in total-variance space, not implied-vol points. Live yfinance chains are noisier, and fit quality on real data varies with liquidity and quote staleness.
- **Test scope.** The integration round-trip validates the IV engine (price to IV and back), and the golden-value suite pins module-level results (Black-Scholes prices, SVI values, Durrleman diagnostics) against references computed outside the codebase. There is still no end-to-end validation of SVI calibration, interpolation, Greeks, or local vol against an independent full-pipeline ground truth.
- **Delta-space metrics rest on the fit.** The 25-delta strikes of the risk-reversal and butterfly are solved on the fitted curve, so both metrics inherit its fit error. Where the quotes end before 25 delta, they are read on its extrapolation.
- **Data dependence.** Live mode depends on yfinance option chains and a FRED risk-free rate; both can be incomplete or delayed, and the dashboard falls back to synthetic data when a fetch fails. Without a `FRED_API_KEY`, or when FRED does not answer, the page uses a risk-free rate of 4.35% and says so.

---

## References

1. Gatheral, J. (2004). *A Parsimonious Arbitrage-Free Implied Volatility Parameterization.* Global Derivatives & Risk Management.
2. Gatheral, J. & Jacquier, A. (2014). *Arbitrage-Free SVI Volatility Surfaces.* Quantitative Finance, 14(1), 59-71.
3. Durrleman, V. (2004). *From Implied to Spot Volatilities.* PhD Thesis, Princeton University.
4. Black, F. & Scholes, M. (1973). *The Pricing of Options and Corporate Liabilities.* Journal of Political Economy, 81(3), 637-654.
5. Brenner, M. & Subrahmanyam, M.G. (1988). *A Simple Formula to Compute the Implied Standard Deviation.* Financial Analysts Journal, 44(5), 80-83.
6. Dupire, B. (1994). *Pricing with a Smile.* Risk Magazine, 7(1), 18-20.
7. Lee, R. (2004). *The Moment Formula for Implied Volatility at Extreme Strikes.* Mathematical Finance, 14(3), 469-480.

---

## License

MIT. See [LICENSE](LICENSE).
