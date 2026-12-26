"""Tests for the helpers in scripts/reproduce_results.py."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "reproduce_results.py"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("reproduce_results", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_segment_figures_recover_gross_from_net_and_costs(script):
    bars_per_year = 365.0 * 24 * 3600 / 5
    stats = {
        "total_pnl": -0.02,
        "total_costs": 0.03,
        "n_trades": 10,
        "sharpe_ratio_gross": 2.0 * np.sqrt(bars_per_year / 400),
    }
    figures = script.segment_figures(stats, n_bars=400, bars_per_year=bars_per_year)
    assert figures["gross"] == pytest.approx(0.01)
    assert figures["gross_bps_per_trade"] == pytest.approx(10.0)
    assert figures["gross_t"] == pytest.approx(2.0)


def test_segment_figures_without_trades(script):
    stats = {"total_pnl": 0.0, "total_costs": 0.0, "n_trades": 0, "sharpe_ratio_gross": 0.0}
    figures = script.segment_figures(stats, n_bars=100, bars_per_year=1000.0)
    assert figures["gross_bps_per_trade"] == 0.0


def test_agreement_separates_renamed_labels_from_a_different_grouping(script):
    reference = np.array([0, 0, 1, 1, 2, 2])
    renamed = np.array([2, 2, 0, 0, 1, 1])
    assert script.agreement(renamed, reference) == 0.0
    assert script.relabelled_agreement(renamed, reference) == 1.0
    assert script.relabelled_agreement(np.zeros(6, dtype=int), reference) == pytest.approx(1 / 3)


@pytest.mark.parametrize("t_stat", [0.39, -0.73, 1.95, -1.95])
def test_small_t_statistics_are_not_distinguishable_from_zero(script, t_stat):
    assert script.significance(t_stat) == "not distinguishable from zero at 5%"


@pytest.mark.parametrize("t_stat", [1.96, -1.96, 4.0])
def test_large_t_statistics_are_distinguishable_from_zero(script, t_stat):
    assert script.significance(t_stat) == "distinguishable from zero at 5%"


def test_selection_lines_state_search_restarts_and_holdout(script, capsys):
    script.print_selection()
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Parameter sets run: 1 (the repository defaults, no parameter search)"
    assert lines[1] == "HMM restarts: 10, best one chosen on training likelihood only"
    assert lines[2].startswith("Held out: the last 30% of bars, not used by")
    for step in ("scaler", "VPIN bucket size", "HMM fit", "restart choice"):
        assert step in lines[2]


def test_backtest_table_puts_the_verdict_beside_each_t_statistic(script, capsys):
    bars_per_year = 365.0 * 24 * 3600 / 5
    scale = np.sqrt(bars_per_year / 500)

    def segment(t_stat):
        return {
            "total_pnl": -0.02,
            "total_costs": 0.03,
            "n_trades": 10,
            "sharpe_ratio_gross": t_stat * scale,
        }

    stats = {
        "split_index": 500,
        "bars_per_year": bars_per_year,
        "in_sample": segment(3.0),
        "out_of_sample": segment(0.39),
    }
    script.print_backtest(stats, n_rows=1000)
    in_sample, held_out = capsys.readouterr().out.splitlines()[-2:]
    assert in_sample.startswith("in-sample") and "+3.00  distinguishable" in in_sample
    assert held_out.startswith("held-out") and "+0.39  not distinguishable" in held_out


def test_regime_table_keeps_the_segments_apart(script, capsys):
    features = pd.DataFrame({column: np.arange(8.0) for column, _, _ in script.REGIME_COLUMNS})
    states = np.array([0, 0, 1, 1, 2, 2, 2, 2])
    script.print_regimes(features, states, split=4)
    rows = [line.split() for line in capsys.readouterr().out.splitlines()[2:]]
    assert [row[:3] for row in rows] == [
        ["in-sample", "Quiet", "2"],
        ["in-sample", "Trending", "2"],
        ["in-sample", "Toxic", "0"],
        ["held-out", "Quiet", "0"],
        ["held-out", "Trending", "0"],
        ["held-out", "Toxic", "4"],
    ]
    assert rows[0][3:5] == ["10", "0.5000"]  # two 5 s bars; mean of 0 and 1
    assert rows[5][3:5] == ["20", "5.5000"]  # four 5 s bars; mean of 4 to 7


def test_spread_table_splits_basis_points_into_price_and_dollars(script, capsys):
    mid = np.array([100.0, 102.0, 90.0, 90.0, 80.0, 82.0])
    spread = np.array([0.2, 0.4, 0.3, 0.3, 0.1, 0.3])
    snapshots = pd.DataFrame({"bid_price_1": mid - spread / 2, "ask_price_1": mid + spread / 2})
    script.print_spreads(snapshots, np.array([0, 0, 1, 1, 2, 2]), split=4)
    rows = [line.split() for line in capsys.readouterr().out.splitlines()[2:]]
    assert rows == [
        ["in-sample", "Quiet", "101", "0.3000", "0.1000"],
        ["in-sample", "Trending", "90", "0.3000", "0.0000"],
        ["held-out", "Toxic", "81", "0.2000", "0.1000"],
    ]


def test_a_restart_is_fitted_on_the_training_rows_alone(script):
    rng = np.random.default_rng(3)
    split = 210
    level = rng.choice([0.0, 4.0, 8.0], size=300)
    features = pd.DataFrame({name: level + rng.normal(size=300) for name in ("a", "b")})
    changed = features.copy()
    changed.iloc[split:] *= 50

    before, after = (script.fit_restart(frame, split, seed=42) for frame in (features, changed))

    assert after["n_rows"] == before["n_rows"] == split
    assert after["log_likelihood"] == before["log_likelihood"]
    np.testing.assert_array_equal(after["states"][:split], before["states"][:split])
    assert set(before["states"][:split]) == {0, 1, 2}
