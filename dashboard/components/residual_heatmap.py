"""
Residual heatmap: (Market IV - Fitted IV) across the strike x expiry grid.

Highlights statistically significant mispricings using a diverging
blue-white-red colour scale.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.helpers import compute_chain_fitted_iv


def render_residual_heatmap(
    chain: pd.DataFrame,
    slice_params: pd.DataFrame,
    spot: float,
    risk_free: float,
    div_yield: float,
) -> None:
    """Render the residual heatmap in Streamlit."""
    st.subheader("Residual Heatmap (Market IV - Fitted IV)")

    df = compute_chain_fitted_iv(chain, slice_params)
    df = df.dropna(subset=["residual"])

    if df.empty:
        st.warning("No residuals to display: no valid market IV / fitted IV pairs found.")
        return

    # Compute significance threshold (2 sigma of residuals)
    sigma_resid = df["residual"].std()

    # Create pivot for heatmap
    df["DTE"] = (df["T"] * 365.25).round().astype(int)

    # Adaptive bucket size based on the number of unique strikes.
    # For sparse data, use fewer buckets to avoid gaps.
    n_unique_strikes = df["strike"].nunique()
    n_buckets = min(40, max(8, n_unique_strikes))
    strike_range = df["strike"].max() - df["strike"].min()
    bucket_size = max(1.0, round(strike_range / n_buckets))
    df["strike_bucket"] = (df["strike"] / bucket_size).round() * bucket_size

    # A mean would let residuals of opposite sign in one cell cancel, so each
    # cell shows its largest residual, with its sign.
    pivot = df.pivot_table(
        values="residual",
        index="DTE",
        columns="strike_bucket",
        aggfunc=lambda residuals: residuals.loc[residuals.abs().idxmax()],
    )

    pivot = pivot.sort_index(ascending=False)

    if pivot.empty or pivot.values.size == 0:
        st.warning("Not enough residual data to form a heatmap.")
        return

    # Color bounds symmetric around zero
    finite_vals = pivot.values[np.isfinite(pivot.values)]
    if len(finite_vals) == 0:
        st.warning("All residual values are NaN.")
        return

    abs_max = max(float(np.max(np.abs(finite_vals))), 0.005)

    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=pivot.columns,
            y=pivot.index,
            colorscale="RdBu_r",
            zmin=-abs_max,
            zmax=abs_max,
            colorbar=dict(title="Residual IV"),
            hovertemplate=(
                "Strike: %{x:.0f}<br>DTE: %{y}d<br>Largest residual: %{z:.4f}<extra></extra>"
            ),
            connectgaps=False,
        )
    )

    fig.update_layout(
        xaxis_title="Strike",
        yaxis_title="Days to Expiry",
        height=450,
        margin=dict(l=50, r=20, t=30, b=40),
    )

    st.plotly_chart(fig, width="stretch")

    # Significance summary
    n_sig = (df["residual"].abs() > 2 * sigma_resid).sum()
    st.caption(
        f"Residual sigma = {sigma_resid:.4f} | "
        f"**{n_sig}** / {len(df)} points exceed 2 sigma threshold "
        f"(|residual| > {2 * sigma_resid:.4f})"
    )
