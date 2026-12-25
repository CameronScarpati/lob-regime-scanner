"""Statistics and labels that depend on the time between bars."""

import numpy as np
import pytest

from dashboard import app as app_mod
from dashboard.pipeline import run_pipeline

BAR_SECONDS = 5
SECONDS_PER_YEAR = 365.0 * 24 * 3600


@pytest.fixture
def run_at(raw_dir, write_rows, generated_rows, alternating_regimes):
    """Run the pipeline on the same 300 bars with a chosen minimum spacing."""
    write_rows(raw_dir, generated_rows.head(300))
    return lambda interval_us: run_pipeline("BTCUSDT", sample_interval_us=interval_us)


def test_sharpe_uses_the_bar_spacing_when_it_equals_the_sample_interval(run_at):
    result = run_at(BAR_SECONDS * 1_000_000)
    stats = result["backtest_stats"]
    split = stats["split_index"]
    pnl = np.diff(result["cumulative_pnl"][split - 1 :])

    expected = pnl.mean() / pnl.std() * np.sqrt(SECONDS_PER_YEAR / BAR_SECONDS)

    assert stats["n_trades"] > 0
    assert stats["sharpe_ratio"] == pytest.approx(expected, abs=0.01)


def test_a_smaller_sample_interval_keeps_the_same_bars_and_pnl(run_at):
    fine, exact = run_at(1_000_000), run_at(BAR_SECONDS * 1_000_000)

    assert fine["snapshots"]["timestamp"].equals(exact["snapshots"]["timestamp"])
    np.testing.assert_allclose(fine["cumulative_pnl"], exact["cumulative_pnl"])


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="the Sharpe ratio is annualized from the requested minimum spacing, "
    "so the same bars give a different Sharpe for each sample interval",
)
def test_same_bars_give_the_same_sharpe_at_any_sample_interval(run_at):
    fine, exact = run_at(1_000_000), run_at(BAR_SECONDS * 1_000_000)

    assert fine["backtest_stats"]["sharpe_ratio"] == pytest.approx(
        exact["backtest_stats"]["sharpe_ratio"]
    )


def _components(node):
    """Yield every component below *node* in a Dash layout."""
    if isinstance(node, (list, tuple)):
        for child in node:
            yield from _components(child)
    elif hasattr(node, "to_plotly_json"):
        yield node
        yield from _components(getattr(node, "children", None))


def _shown_durations(layout) -> list[float]:
    """The numbers printed above the "Avg <regime>" captions, in regime order."""
    shown = {}
    for component in _components(layout):
        children = getattr(component, "children", None)
        if isinstance(children, list) and len(children) == 2:
            value, caption = (getattr(child, "children", None) for child in children)
            if isinstance(caption, str) and caption.startswith("Avg "):
                shown[caption.removeprefix("Avg ")] = float(value.removesuffix("s"))
    return [shown[name] for _, name in sorted(app_mod.REGIME_NAMES.items())]


@pytest.fixture
def durations(raw_dir, write_rows, generated_rows, alternating_regimes, monkeypatch):
    """Build the app on bars of a given spacing; return the shown and true durations in seconds."""

    def build(bar_seconds: int) -> tuple[list[float], list[float]]:
        rows = generated_rows.head(300).copy()
        rows["timestamp"] = rows["timestamp"].iloc[0] + np.arange(300) * bar_seconds * 1_000_000
        write_rows(raw_dir, rows)
        args = app_mod.parse_args([])
        data = app_mod.load_data(args)
        monkeypatch.setattr(app_mod, "load_data", lambda _args: data)
        shown = _shown_durations(app_mod.create_app(args).layout)
        bars = app_mod._compute_regime_durations(data["hmm"]["states"])
        return shown, [bars[regime] * bar_seconds for regime in range(3)]

    return build


def test_regime_durations_are_in_seconds_for_one_second_bars(durations):
    shown, true_seconds = durations(1)

    assert max(true_seconds) > 0
    assert shown == pytest.approx(true_seconds, abs=0.5)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="average regime durations are bar counts printed with an s for seconds, "
    "which is wrong whenever bars are not one second apart",
)
def test_regime_durations_are_in_seconds_for_five_second_bars(durations):
    shown, true_seconds = durations(BAR_SECONDS)

    assert shown == pytest.approx(true_seconds, abs=0.5)
