"""
Numbers the README quotes for the committed chain, data/spy_options.parquet.

The other test modules build their own chains. This one reads the committed
file, runs the full pipeline on it and checks the README's figures: the
number of fitted slices, the mean R^2, and the slices with negative total
variance with their minima, and the slices the butterfly check flags.

scripts/generate_synthetic_data.py and data/download.py overwrite the same
path, so the fixture first compares the file's SHA-256 digest with that of
the committed version.

Each tolerance is half a unit in the last digit the README prints, so a test
fails when the fitted value would no longer round to the printed one.
"""

from __future__ import annotations

import hashlib

import pytest

from src.data_loader import PARQUET_PATH, load_options
from src.surface import VolSurface, build_surface
from src.svi_fitter import svi_min_total_variance

pytestmark = pytest.mark.slow

COMMITTED_SHA256 = "e780c8e72ad84b5190e82f1646f3a49ce38fc83235efd8925e6279353900f4ea"


@pytest.fixture(scope="module")
def surface() -> VolSurface:
    digest = hashlib.sha256(PARQUET_PATH.read_bytes()).hexdigest()
    assert digest == COMMITTED_SHA256, (
        "data/spy_options.parquet is not the committed chain; restore it with "
        "`git checkout -- data/spy_options.parquet`, or update this module and "
        "the README if the committed chain changed"
    )
    data = load_options(use_cache=True)
    return build_surface(data.chains, data.spot, data.risk_free, data.div_yield)


@pytest.fixture(scope="module")
def negative_minima(surface: VolSurface) -> dict[int, float]:
    """Minimum total variance by days to expiry, for slices where it is < 0."""
    minima = {
        round(row["T"] * 365.25): svi_min_total_variance(
            row["a"], row["b"], row["rho"], row["sigma"]
        )
        for _, row in surface.slice_params.iterrows()
    }
    return {days: w_min for days, w_min in minima.items() if w_min < 0.0}


def test_slice_count(surface: VolSurface):
    assert len(surface.slice_params) == 8


def test_mean_r_squared(surface: VolSurface):
    assert surface.slice_params["r_squared"].mean() == pytest.approx(0.995, abs=5e-4)


def test_slices_with_negative_total_variance(negative_minima: dict[int, float]):
    assert sorted(negative_minima) == [180, 365]


@pytest.mark.parametrize(("days", "expected"), [(180, -0.0052), (365, -0.0023)])
def test_minimum_total_variance(negative_minima: dict[int, float], days: int, expected: float):
    assert negative_minima[days] == pytest.approx(expected, abs=5e-5)


def test_slices_with_butterfly_violations(surface: VolSurface):
    days = {
        str(row["expiry"]): round(row["T"] * 365.25) for _, row in surface.slice_params.iterrows()
    }
    passes = surface.diagnostics.butterfly_free

    assert sorted(days[expiry] for expiry in passes if not passes[expiry]) == [7, 30, 60]
