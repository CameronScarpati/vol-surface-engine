"""Shared fixtures for the known-defect tests."""

from __future__ import annotations

import types
from collections.abc import Callable
from typing import Any

import pandas as pd
import pytest


@pytest.fixture
def freeze_clock(monkeypatch: pytest.MonkeyPatch) -> Callable[[Any, pd.Timestamp], None]:
    """Return a function that fixes ``pd.Timestamp.now()`` as seen by one module.

    The module's ``pd`` name is replaced by a copy of the pandas namespace whose
    ``Timestamp.now`` returns a fixed instant, so pandas itself is left alone.
    The instant must be timezone-aware; its own zone plays the part of the
    machine's local zone when ``now()`` is called without one.
    """

    def freeze(module: Any, instant: pd.Timestamp) -> None:
        class FrozenTimestamp(pd.Timestamp):
            @classmethod
            def now(cls, tz: Any = None) -> pd.Timestamp:
                return instant.tz_localize(None) if tz is None else instant.tz_convert(tz)

        frozen_pandas = types.ModuleType("pandas")
        frozen_pandas.__dict__.update(vars(pd))
        frozen_pandas.__dict__["Timestamp"] = FrozenTimestamp
        monkeypatch.setattr(module, "pd", frozen_pandas)

    return freeze
