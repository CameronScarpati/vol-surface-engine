"""Tests for the summary printed by data/download.py."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from data import download
from src.arbitrage import ArbitrageDiagnostics
from src.data_loader import OptionsData
from tests.conftest import DIV_YIELD, RISK_FREE, SPOT, make_synthetic_chain


def test_summary_prints_the_date_of_each_expiry(monkeypatch, capsys):
    chain = make_synthetic_chain(dte_days=[30, 90])
    options = OptionsData(spot=SPOT, risk_free=RISK_FREE, div_yield=DIV_YIELD, chains=chain)
    monkeypatch.setattr(download, "load_options", lambda *args, **kwargs: options)
    monkeypatch.setattr("sys.argv", ["download.py"])

    download.main()

    rows = [line.split() for line in capsys.readouterr().out.splitlines()]
    for expiry, dte in zip(chain["expiry"].unique(), ["30d", "90d"], strict=True):
        assert [str(expiry.date()), dte] in [row[:2] for row in rows]


@pytest.mark.parametrize(("is_default", "source"), [(True, "built-in default"), (False, "FRED)")])
def test_summary_names_the_source_of_the_rate(monkeypatch, capsys, is_default, source):
    options = OptionsData(
        spot=SPOT,
        risk_free=RISK_FREE,
        div_yield=DIV_YIELD,
        chains=make_synthetic_chain(dte_days=[30, 90]),
        rate_is_default=is_default,
    )
    monkeypatch.setattr(download, "load_options", lambda *args, **kwargs: options)
    monkeypatch.setattr("sys.argv", ["download.py"])

    download.main()

    lines = capsys.readouterr().out.splitlines()
    assert source in next(line for line in lines if "Risk-free rate" in line)


def test_summary_counts_the_slices_that_pass_each_check(monkeypatch, capsys):
    chain = make_synthetic_chain(dte_days=[30, 60, 90])
    options = OptionsData(spot=SPOT, risk_free=RISK_FREE, div_yield=DIV_YIELD, chains=chain)
    diagnostics = ArbitrageDiagnostics(
        butterfly_free={"30d": True, "60d": False, "90d": False},
        wings_within_bound={"30d": True, "60d": False, "90d": True},
    )
    surface = SimpleNamespace(
        chain=chain.assign(iv=0.2), slice_params=pd.DataFrame(), diagnostics=diagnostics
    )
    monkeypatch.setattr(download, "load_options", lambda *args, **kwargs: options)
    monkeypatch.setattr(download, "build_surface", lambda *args: surface)
    monkeypatch.setattr("sys.argv", ["download.py"])

    download.main()

    lines = capsys.readouterr().out.splitlines()
    first = next(i for i, line in enumerate(lines) if "Butterfly-free" in line)
    assert lines[first : first + 3] == [
        "  Butterfly-free:  1/3 slices",
        "  Wings in bound:  2/3 slices",
        "  Calendar-free:   PASS",
    ]
