"""Tests for the Plotly Dash dashboard components, mock data, and pipeline."""

import dash_mantine_components as dmc
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import pytest

from dashboard import app as app_mod
from dashboard._constants import REGIME_COLORS, REGIME_NAMES
from dashboard._mock_data import (
    generate_all,
    generate_backtest_stats,
    generate_cumulative_pnl,
    generate_features,
    generate_hmm_output,
    generate_snapshots,
    generate_transition_matrix,
)
from dashboard.components.depth_surface import _build_depth_grid, create_depth_surface_figure
from dashboard.components.diagnostics import create_diagnostics_figure
from dashboard.components.heatmap import _build_volume_matrix, create_heatmap_figure
from dashboard.components.regime_probs import create_regime_probs_figure

# ---------------------------------------------------------------------------
# Mock data tests
# ---------------------------------------------------------------------------


class TestMockData:
    def test_transition_matrix_shape_and_rows_sum_to_one(self):
        tm = generate_transition_matrix()
        assert tm.shape == (3, 3)
        np.testing.assert_allclose(tm.sum(axis=1), [1.0, 1.0, 1.0], atol=1e-10)

    def test_snapshots_schema(self):
        df = generate_snapshots(n_timestamps=50)
        assert len(df) == 50
        assert "timestamp" in df.columns
        assert "mid_price" in df.columns
        assert "spread" in df.columns
        for i in range(1, 11):
            assert f"bid_price_{i}" in df.columns
            assert f"bid_qty_{i}" in df.columns
            assert f"ask_price_{i}" in df.columns
            assert f"ask_qty_{i}" in df.columns
        assert "last_trade_price" in df.columns
        assert "last_trade_qty" in df.columns
        assert "last_trade_side" in df.columns
        assert set(df["last_trade_side"].unique()).issubset({"buy", "sell"})

    def test_snapshots_prices_ordered(self):
        df = generate_snapshots(n_timestamps=100)
        # bid_price_1 should be below mid, ask_price_1 above mid
        assert (df["bid_price_1"] < df["mid_price"]).all()
        assert (df["ask_price_1"] > df["mid_price"]).all()

    def test_features_schema(self):
        df = generate_features(n_timestamps=50)
        assert len(df) == 50
        expected_cols = [
            "timestamp",
            "OFI_1",
            "OFI_5",
            "OFI_10",
            "OFI_velocity",
            "VPIN",
            "book_imbalance",
            "weighted_mid",
            "spread_bps",
            "kyle_lambda",
            "trade_aggression",
            "cancel_ratio",
            "realized_vol_1s",
            "realized_vol_10s",
            "realized_vol_60s",
            "realized_vol_300s",
        ]
        for col in expected_cols:
            assert col in df.columns, f"Missing column: {col}"

    def test_features_vpin_in_range(self):
        df = generate_features(n_timestamps=200)
        assert (df["VPIN"] >= 0).all()
        assert (df["VPIN"] <= 1).all()

    def test_hmm_output_shapes(self):
        hmm = generate_hmm_output(n_timestamps=100)
        assert hmm["states"].shape == (100,)
        assert hmm["state_probs"].shape == (100, 3)
        assert hmm["transition_matrix"].shape == (3, 3)
        assert set(np.unique(hmm["states"])).issubset({0, 1, 2})

    def test_hmm_probs_sum_to_one(self):
        hmm = generate_hmm_output(n_timestamps=100)
        row_sums = hmm["state_probs"].sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-6)

    def test_cumulative_pnl_shape(self):
        pnl = generate_cumulative_pnl(n_timestamps=100)
        assert pnl.shape == (100,)

    def test_backtest_stats_keys(self):
        pnl = generate_cumulative_pnl(n_timestamps=100)
        stats = generate_backtest_stats(pnl)
        assert "sharpe_ratio" in stats
        assert "max_drawdown" in stats
        assert "n_trades" in stats
        assert "hit_rate" in stats
        assert "total_pnl" in stats

    def test_generate_all_keys(self):
        data = generate_all(n_timestamps=50)
        assert "snapshots" in data
        assert "features" in data
        assert "hmm" in data
        assert "cumulative_pnl" in data
        assert "backtest_stats" in data
        assert len(data["snapshots"]) == 50
        assert len(data["features"]) == 50

    def test_regime_constants(self):
        assert len(REGIME_NAMES) == 3
        assert len(REGIME_COLORS) == 3
        for i in range(3):
            assert i in REGIME_NAMES
            assert i in REGIME_COLORS


# ---------------------------------------------------------------------------
# Component figure tests
# ---------------------------------------------------------------------------


class TestHeatmapPanel:
    @pytest.fixture()
    def data(self):
        return generate_all(n_timestamps=100)

    def test_strip_marks_the_bars_of_each_regime(self, data):
        states = data["hmm"]["states"]
        fig = create_heatmap_figure(data["snapshots"], states)
        for regime, name in REGIME_NAMES.items():
            (strip,) = [trace for trace in fig.data if trace.name == name]
            np.testing.assert_array_equal(strip.y, states == regime)

    def test_mid_price_line_is_the_mid_price(self, data):
        fig = create_heatmap_figure(data["snapshots"], data["hmm"]["states"])
        (line,) = [trace for trace in fig.data if trace.name == "Mid Price"]
        np.testing.assert_array_equal(line.y, data["snapshots"]["mid_price"])

    @pytest.mark.parametrize("side", ["bid", "ask"])
    def test_an_order_is_drawn_at_its_price(self, side):
        snapshots = generate_snapshots(n_timestamps=200)
        # A steady mid keeps the best price of every row on the price axis
        prices = [c for c in snapshots.columns if c.startswith(("bid_price_", "ask_price_"))]
        snapshots[prices] = snapshots[prices].sub(snapshots["mid_price"] - 42_000.0, axis=0)
        snapshots[f"{side}_qty_1"] = 1e6
        price_axis, _, volume = _build_volume_matrix(snapshots)

        drawn_at = price_axis[volume.argmax(axis=0)]

        half_bin = (price_axis[1] - price_axis[0]) / 2
        assert np.abs(drawn_at - snapshots[f"{side}_price_1"]).max() <= half_bin * (1 + 1e-9)

    def test_hover_text_of_a_large_trade_gives_its_size(self, data):
        fig = create_heatmap_figure(data["snapshots"], data["hmm"]["states"])
        (trades,) = [trace for trace in fig.data if trace.name == "Large Trades"]
        sizes = data["snapshots"]["last_trade_qty"]

        np.testing.assert_array_equal(trades.customdata, sizes[sizes > np.percentile(sizes, 90)])
        assert "%{customdata:.3f}" in trades.hovertemplate

    def test_dark_template(self, data):
        fig = create_heatmap_figure(data["snapshots"], data["hmm"]["states"])
        assert fig.layout.template == pio.templates["plotly_dark"]


class TestRegimeProbsPanel:
    @pytest.fixture()
    def data(self):
        return generate_all(n_timestamps=100)

    def test_returns_figure(self, data):
        fig = create_regime_probs_figure(
            data["features"]["timestamp"].values,
            data["hmm"]["state_probs"],
            data["hmm"]["transition_matrix"],
        )
        assert isinstance(fig, go.Figure)

    def test_has_stacked_and_matrix(self, data):
        fig = create_regime_probs_figure(
            data["features"]["timestamp"].values,
            data["hmm"]["state_probs"],
            data["hmm"]["transition_matrix"],
        )
        # 3 stacked area traces + 1 heatmap for transition matrix
        assert len(fig.data) == 4


class TestDepthSurfacePanel:
    @pytest.fixture()
    def data(self):
        return generate_all(n_timestamps=100)

    def test_returns_figure(self, data):
        fig = create_depth_surface_figure(data["snapshots"], data["hmm"]["states"])
        assert isinstance(fig, go.Figure)

    def test_has_surface_trace(self, data):
        fig = create_depth_surface_figure(data["snapshots"], data["hmm"]["states"])
        assert len(fig.data) == 1
        assert isinstance(fig.data[0], go.Surface)

    def test_time_axis_shows_the_times_of_the_thinned_rows(self):
        snapshots = generate_snapshots(n_timestamps=1000, freq="100ms")
        fig = create_depth_surface_figure(snapshots, np.zeros(1000, dtype=int))
        shown = pd.DatetimeIndex(list(fig.data[0].y))
        axis = fig.layout.scene.yaxis

        assert shown.equals(pd.DatetimeIndex(snapshots["timestamp"].iloc[::5]))
        assert axis.type == "category"
        assert len(axis.tickvals) == 6
        assert list(axis.ticktext) == [
            pd.Timestamp(value).strftime("%m-%d %H:%M") for value in axis.tickvals
        ]


class TestDiagnosticsPanel:
    @pytest.fixture()
    def data(self):
        return generate_all(n_timestamps=100)

    def test_returns_figure(self, data):
        fig = create_diagnostics_figure(
            data["features"], data["hmm"]["states"], data["cumulative_pnl"]
        )
        assert isinstance(fig, go.Figure)

    def test_has_five_traces_with_kyle(self, data):
        fig = create_diagnostics_figure(
            data["features"], data["hmm"]["states"], data["cumulative_pnl"]
        )
        # VPIN + OFI + Kyle's λ + Spread + PnL = 5 scatter traces
        assert len(fig.data) == 5

    def test_four_traces_without_kyle(self, data):
        features = data["features"].drop(columns=["kyle_lambda"])
        fig = create_diagnostics_figure(features, data["hmm"]["states"], data["cumulative_pnl"])
        # VPIN + OFI + Spread + PnL = 4 scatter traces
        assert len(fig.data) == 4


# ---------------------------------------------------------------------------
# Dates without data
# ---------------------------------------------------------------------------


def _time_axes(data: dict) -> list:
    """The time axes of the three figures that are drawn over time."""
    states, timestamps = data["hmm"]["states"], data["features"]["timestamp"].values
    heatmap = create_heatmap_figure(data["snapshots"], states)
    probs = create_regime_probs_figure(
        timestamps, data["hmm"]["state_probs"], data["hmm"]["transition_matrix"]
    )
    diagnostics = create_diagnostics_figure(data["features"], states, data["cumulative_pnl"])
    axes = [*heatmap.select_xaxes(), *probs.select_xaxes(col=1), *diagnostics.select_xaxes()]
    assert len(axes) == 8
    return axes


@pytest.mark.parametrize("n_bars", [200, 5000])
def test_dates_without_data_are_cut_from_every_time_axis(n_bars):
    data = generate_all(n_timestamps=n_bars, start="2025-01-01")
    for frame in (data["snapshots"], data["features"]):
        frame.loc[n_bars // 2 + 1 :, "timestamp"] += pd.Timedelta(days=31)
    times = data["features"]["timestamp"]

    for axis in _time_axes(data):
        (gap,) = axis.rangebreaks
        assert [pd.Timestamp(bound) for bound in gap.bounds] == [
            times[n_bars // 2],
            times[n_bars // 2 + 1],
        ]


def test_contiguous_days_have_no_axis_break():
    data = generate_all(n_timestamps=200, start="2025-01-01 23:00", freq="1min")

    assert all(not axis.rangebreaks for axis in _time_axes(data))


# ---------------------------------------------------------------------------
# App and CLI tests
# ---------------------------------------------------------------------------


class TestAppCLI:
    def test_parse_args_defaults(self):
        from dashboard.app import parse_args

        args = parse_args([])
        assert args.symbol == "BTCUSDT"
        assert args.start is None
        assert args.end is None
        assert args.demo is False

    def test_parse_args_demo(self):
        from dashboard.app import parse_args

        args = parse_args(["--demo"])
        assert args.demo is True

    def test_parse_args_full(self):
        from dashboard.app import parse_args

        args = parse_args(
            [
                "--symbol",
                "ETHUSDT",
                "--start",
                "2025-01-01",
                "--end",
                "2025-01-14",
            ]
        )
        assert args.symbol == "ETHUSDT"
        assert args.start == "2025-01-01"
        assert args.end == "2025-01-14"

    def test_create_app_demo_mode(self):
        from dashboard.app import create_app, parse_args

        args = parse_args(["--demo"])
        app = create_app(args)
        assert app is not None
        assert app.title == "LOB Regime Scanner"

    def test_load_data_demo(self):
        from dashboard.app import load_data, parse_args

        args = parse_args(["--demo"])
        data = load_data(args)
        assert "snapshots" in data
        assert "features" in data
        assert "hmm" in data
        assert "cumulative_pnl" in data
        assert "backtest_stats" in data


# ---------------------------------------------------------------------------
# Pipeline tests
# ---------------------------------------------------------------------------


class TestPipeline:
    def test_no_data_error_when_no_files(self):
        from dashboard.pipeline import NoDataError, _find_data_files

        with pytest.raises(NoDataError):
            _find_data_files("NONEXISTENT_SYMBOL_XYZ")

    def test_no_data_error_is_exception(self):
        from dashboard.pipeline import NoDataError

        assert issubclass(NoDataError, Exception)


# ---------------------------------------------------------------------------
# Header and summary labels
# ---------------------------------------------------------------------------


class TestLabelsDescribeTheLoadedData:
    @staticmethod
    def _page_text(monkeypatch, exchanges, freq="5s") -> str:
        """Render the layout for a pipeline result with the given provenance."""
        import json

        from plotly.utils import PlotlyJSONEncoder

        from dashboard import app as app_mod

        data = generate_all(n_timestamps=60, freq=freq)
        # Two Quiet runs of 20 bars, one Trending run of 10, one Toxic run of 10
        data["hmm"]["states"] = np.repeat([0, 1, 0, 2], [20, 10, 20, 10])
        data["exchanges"] = exchanges
        monkeypatch.setattr(app_mod, "load_data", lambda args: data)
        args = app_mod.parse_args(["--symbol", "BTCUSDT"])
        return json.dumps(app_mod.create_app(args).layout, cls=PlotlyJSONEncoder)

    def test_generated_files_are_not_labelled_tardis(self, monkeypatch):
        page = self._page_text(monkeypatch, ["synthetic"])
        assert '"Synthetic generator (BTCUSDT)"' in page
        assert "Tardis (" not in page

    def test_downloaded_files_name_the_exchange(self, monkeypatch):
        assert '"Tardis, bybit (BTCUSDT)"' in self._page_text(monkeypatch, ["bybit"])

    def test_files_without_provenance_are_not_given_one(self, monkeypatch):
        assert '"Unlabelled files (BTCUSDT)"' in self._page_text(monkeypatch, [])

    def test_mixed_files_name_every_source(self, monkeypatch):
        page = self._page_text(monkeypatch, ["bybit", "synthetic"])
        assert '"Tardis, bybit + Synthetic generator (BTCUSDT)"' in page

    def test_durations_are_seconds(self, monkeypatch):
        """20 bars of 5 s are 100 s, and 10 bars are 50 s."""
        page = self._page_text(monkeypatch, ["synthetic"])
        assert '"100s"' in page
        assert page.count('"50s"') == 2

    def test_interval_is_the_bar_spacing(self, monkeypatch):
        page = self._page_text(monkeypatch, ["synthetic"])
        assert '"5000ms"' in page
        assert '"1000ms"' not in page


class TestDatesOfTheLoadedBars:
    @staticmethod
    def _page(monkeypatch, start: str) -> tuple[str, list[str]]:
        """Header date and slider marks for 61 minutes from *start*, with other dates typed."""
        data = generate_all(n_timestamps=61, start=start, freq="1min")
        monkeypatch.setattr(app_mod, "load_data", lambda args: data)
        args = app_mod.parse_args(["--start", "2024-12-01", "--end", "2025-03-01"])
        components = list(_components(app_mod.create_app(args).layout))
        (date,) = [
            group.children[1].children
            for group in components
            if isinstance(group, dmc.Group)
            and isinstance(group.children[0], dmc.Badge)
            and group.children[0].children == "Date"
        ]
        (slider,) = [c for c in components if isinstance(c, dmc.RangeSlider)]
        return date, [mark["label"] for mark in slider.marks]

    def test_one_day(self, monkeypatch):
        date, marks = self._page(monkeypatch, "2025-02-01 09:00")
        assert date == "2025-02-01 09:00 - 2025-02-01 10:00"
        assert marks[0] == "09:00:00"
        assert marks[-1] == "10:00:00"

    def test_two_days(self, monkeypatch):
        date, marks = self._page(monkeypatch, "2025-02-01 23:30")
        assert date == "2025-02-01 23:30 - 2025-02-02 00:30"
        assert marks[0] == "02-01 23:30"
        assert marks[-1] == "02-02 00:30"


class TestSourceTravelsWithTheFiles:
    def test_generated_files_are_marked_synthetic(self, tmp_path, monkeypatch):
        from data import generate_realistic
        from src.data_loader import load_snapshots_directory

        monkeypatch.setattr(generate_realistic, "SNAPSHOT_INTERVAL_S", 600)
        generate_realistic.generate_realistic_data(n_days=1, output_dir=tmp_path)
        snapshots = load_snapshots_directory(tmp_path, symbol="BTCUSDT")
        assert set(snapshots["exchange"]) == {"synthetic"}


class TestReactVersion:
    def test_served_page_loads_react_19(self):
        """dash-mantine-components 3 shows only a notice on Dash's default React 18."""
        from dashboard.app import server

        page = server.test_client().get("/").get_data(as_text=True)
        assert "react@19." in page
        assert "react-dom@19." in page
        assert "react@18." not in page


# ---------------------------------------------------------------------------
# Durations shown for bars of different spacings
# ---------------------------------------------------------------------------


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


def test_regime_durations_are_in_seconds_for_five_second_bars(durations):
    shown, true_seconds = durations(5)

    assert shown == pytest.approx(true_seconds, abs=0.5)


# ---------------------------------------------------------------------------
# Snapshots with missing book levels
# ---------------------------------------------------------------------------


def test_dashboard_builds_when_every_level_is_present(raw_dir, write_rows, generated_rows):
    write_rows(raw_dir, generated_rows.head(300))

    assert app_mod.create_app(app_mod.parse_args([])).layout is not None


def test_dashboard_builds_when_one_level_is_missing(raw_dir, write_rows, generated_rows):
    rows = generated_rows.head(300).copy()
    rows.loc[100, ["asks[9].price", "asks[9].amount"]] = np.nan
    write_rows(raw_dir, rows)

    assert app_mod.create_app(app_mod.parse_args([])).layout is not None


def test_heatmap_drops_only_the_missing_level():
    snapshots = generate_snapshots(n_timestamps=20)
    _, _, full = _build_volume_matrix(snapshots)
    missing = snapshots.loc[7, "ask_qty_4"]
    snapshots.loc[7, ["ask_price_4", "ask_qty_4"]] = np.nan
    _, _, volume = _build_volume_matrix(snapshots)

    assert np.isfinite(volume).all()
    np.testing.assert_allclose(full[:, 7].sum() - volume[:, 7].sum(), missing)


def test_a_missing_level_leaves_the_rest_of_the_depth_surface_intact():
    snapshots = generate_snapshots(n_timestamps=200)
    snapshots.loc[100, ["ask_price_10", "ask_qty_10"]] = np.nan

    _, _, volume, _ = _build_depth_grid(snapshots)

    assert np.isnan(volume).sum() <= 1


def test_the_surface_near_a_missing_level_averages_the_levels_that_exist():
    snapshots = generate_snapshots(n_timestamps=200)
    quantities = [c for c in snapshots.columns if c.startswith(("bid_qty_", "ask_qty_"))]
    snapshots[quantities] = 3.0
    snapshots.loc[50, "bid_qty_1"] = np.nan
    snapshots.loc[100, quantities] = np.nan

    _, _, volume, _ = _build_depth_grid(snapshots)

    assert np.isnan(volume[50, 9])
    assert np.isnan(volume[100]).all()
    assert np.isnan(volume).sum() == 1 + len(quantities)
    np.testing.assert_allclose(volume[np.isfinite(volume)], 3.0)
