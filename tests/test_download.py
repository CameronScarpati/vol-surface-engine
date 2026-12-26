"""Tests for the summary printed by data/download.py."""

from __future__ import annotations

import pytest

from data import download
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
