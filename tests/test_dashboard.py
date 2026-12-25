"""Tests for the dashboard panels and the placeholder data.

Streamlit is replaced by a recorder where a panel is rendered, so the tests read
the table or figure the panel would show.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from dashboard.components import term_structure

SPOT = 100.0


def make_slices(days: list[int], levels: list[float], b: float) -> pd.DataFrame:
    """Symmetric slices with the given maturities and variance levels."""
    return pd.DataFrame(
        {
            "expiry": [str(i) for i in range(len(days))],
            "T": np.array(days) / 365.25,
            "a": levels,
            "b": b,
            "rho": 0.0,
            "m": 0.0,
            "sigma": 0.1,
        }
    )


# ---------------------------------------------------------------------------
# Mispricing table
# ---------------------------------------------------------------------------
@pytest.fixture
def mispricing_table(monkeypatch) -> pd.DataFrame:
    """The table shown for one option above and one below a flat 20% fit."""
    T = 90 / 365.25
    chain = pd.DataFrame(
        {
            "strike": [95.0, 105.0],
            "option_type": ["put", "call"],
            "iv": [0.23, 0.19],
            "bid": [1.0, 1.0],
            "ask": [1.1, 1.1],
            "S": SPOT,
            "r": 0.0,
            "q": 0.0,
            "T": T,
        }
    )
    recorder = MagicMock()
    monkeypatch.setattr(term_structure, "st", recorder)
    slices = make_slices([90], [0.04 * T], b=1e-9)
    term_structure.render_mispricing_table(chain, slices, SPOT, 0.0, 0.0)
    shown = recorder.dataframe.call_args.args[0]
    return shown.data.set_index("strike")


def test_option_above_the_fit_is_labelled_rich(mispricing_table):
    labels = mispricing_table["direction"].str.split().str[0]

    assert labels.to_dict() == {95.0: "RICH", 105.0: "CHEAP"}


def test_mispricing_table_ranks_signed_residuals_by_size(mispricing_table):
    assert mispricing_table.index.tolist() == [95.0, 105.0]
    assert mispricing_table["residual"].tolist() == pytest.approx([0.03, -0.01], abs=1e-6)
