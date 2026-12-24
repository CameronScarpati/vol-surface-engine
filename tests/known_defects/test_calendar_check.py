"""Known defect in the calendar-spread check for unsorted slices."""

from __future__ import annotations

import pandas as pd
import pytest

from src.arbitrage import check_calendar_arbitrage


def make_slices(maturities: tuple[float, float], levels: tuple[float, float]) -> pd.DataFrame:
    """Two slices that differ only in maturity and variance level."""
    return pd.DataFrame(
        {"T": maturities, "a": levels, "b": 0.1, "rho": -0.2, "m": 0.0, "sigma": 0.15}
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="an unsorted table passed together with its maturities is sorted twice, which "
    "reverses the slices and flips the answer",
)
def test_unsorted_slices_give_the_same_answer_with_and_without_maturities():
    falling = make_slices((1.0, 0.5), (0.03, 0.06))
    rising = make_slices((1.0, 0.5), (0.06, 0.03))

    without_maturities = [check_calendar_arbitrage(s) for s in (falling, rising)]
    with_maturities = [
        check_calendar_arbitrage(s, T_values=s["T"].values) for s in (falling, rising)
    ]

    assert with_maturities == without_maturities


@pytest.mark.parametrize(("levels", "passes"), [((0.03, 0.06), True), ((0.06, 0.03), False)])
def test_sorted_slices_give_the_same_answer_with_and_without_maturities(levels, passes):
    slices = make_slices((0.5, 1.0), levels)

    assert check_calendar_arbitrage(slices) is passes
    assert check_calendar_arbitrage(slices, T_values=slices["T"].values) is passes
