"""Tests for the helpers in scripts/reproduce_results.py."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "reproduce_results.py"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("reproduce_results", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_segment_figures_recover_gross_from_net_and_costs(script):
    bars_per_year = 365.0 * 24 * 3600 * 1e6 / script.SAMPLE_INTERVAL_US
    stats = {
        "total_pnl": -0.02,
        "total_costs": 0.03,
        "n_trades": 10,
        "sharpe_ratio_gross": 2.0 * np.sqrt(bars_per_year / 400),
    }
    figures = script.segment_figures(stats, n_bars=400)
    assert figures["gross"] == pytest.approx(0.01)
    assert figures["gross_bps_per_trade"] == pytest.approx(10.0)
    assert figures["gross_t"] == pytest.approx(2.0)


def test_segment_figures_without_trades(script):
    stats = {"total_pnl": 0.0, "total_costs": 0.0, "n_trades": 0, "sharpe_ratio_gross": 0.0}
    assert script.segment_figures(stats, n_bars=100)["gross_bps_per_trade"] == 0.0


def test_agreement_separates_renamed_labels_from_a_different_grouping(script):
    reference = np.array([0, 0, 1, 1, 2, 2])
    renamed = np.array([2, 2, 0, 0, 1, 1])
    assert script.agreement(renamed, reference) == 0.0
    assert script.relabelled_agreement(renamed, reference) == 1.0
    assert script.relabelled_agreement(np.zeros(6, dtype=int), reference) == pytest.approx(1 / 3)
