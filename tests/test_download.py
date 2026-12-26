"""Tests for the summary printed by data/download.py."""

from __future__ import annotations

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
