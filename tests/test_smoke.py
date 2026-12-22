"""Smoke test: every src module must import cleanly (Step 0)."""

from __future__ import annotations

import importlib

import pytest

MODULES = [
    "src",
    "src.config",
    "src.data",
    "src.features",
    "src.baselines",
    "src.model",
    "src.uncertainty",
    "src.decision",
    "src.screening",
    "src.metrics",
    "src.plots",
    "src.sequence_model",
]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name: str) -> None:
    """Importing any project module must not raise."""
    importlib.import_module(name)


def test_config_constants() -> None:
    """The core thresholds in config must be internally consistent."""
    from src import config

    assert config.INPUT_MIN_TCA > config.FINAL_MAX_TCA
    assert config.HIGH_RISK == -6.0
    assert config.CLIP_LOW < config.HIGH_RISK
    assert config.PLAN_THRESHOLD > config.MONITOR_THRESHOLD
    assert 0.0 < config.ALPHA < 1.0
    assert config.RANDOM_STATE == 42
