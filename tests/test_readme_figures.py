"""Tests for the colours of the README figures."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "generate_readme_figures.py"


def series_colors() -> list[str]:
    """SERIES, read from the source because importing the script needs matplotlib."""
    for node in ast.parse(SCRIPT.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "SERIES":
            return ast.literal_eval(node.value)
    raise AssertionError("SERIES is not defined in the script")


def contrast_on_white(color: str) -> float:
    """WCAG 2 contrast ratio of a #rrggbb color against white."""
    channels = np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)]) / 255.0
    linear = np.where(channels <= 0.04045, channels / 12.92, ((channels + 0.055) / 1.055) ** 2.4)
    return 1.05 / (float(linear @ [0.2126, 0.7152, 0.0722]) + 0.05)


@pytest.mark.parametrize("color", series_colors())
def test_series_color_has_enough_contrast_on_white(color: str):
    assert contrast_on_white(color) >= 3.0
