"""Tests for the title and the messages of scripts/plot_iv_smiles.py."""

from __future__ import annotations

import errno

import plotly.graph_objects as go
import pytest

from scripts import plot_iv_smiles
from src import data_loader


@pytest.fixture
def titles(monkeypatch, tmp_path) -> list[str]:
    """Titles of the figures written, with no file written and an empty cache."""
    written: list[str] = []
    monkeypatch.setattr(data_loader, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(plot_iv_smiles, "PLOT_DIR", tmp_path / "plots")
    monkeypatch.setattr(
        go.Figure, "write_html", lambda figure, path: written.append(figure.layout.title.text)
    )
    monkeypatch.setattr(go.Figure, "write_image", lambda figure, path, scale: None)
    return written


def test_failure_to_write_the_png_is_logged_with_its_reason(titles, monkeypatch, caplog):
    def fail(figure, path, scale):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(go.Figure, "write_image", fail)

    plot_iv_smiles.main()

    assert "[Errno 28] No space left on device" in caplog.text


def test_title_names_the_bundled_chain(titles):
    plot_iv_smiles.main()

    assert "bundled synthetic chain" in titles[0]
    assert "SPY" not in titles[0]


def test_title_names_spy_for_a_downloaded_chain(titles):
    data_loader.save_parquet(data_loader.load_parquet(), data_loader.cache_path_for("SPY"))

    plot_iv_smiles.main()

    assert "SPY" in titles[0]
