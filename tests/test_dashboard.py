"""Tests for the Plotly Dash dashboard components, mock data, and pipeline."""

import inspect
import itertools
import re
import runpy
import shutil
import sys
from pathlib import Path
from unittest.mock import MagicMock

import dash_mantine_components as dmc
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import pytest

from dashboard import app as app_mod
from dashboard import pipeline
from dashboard._constants import DEMO_NOTICE, REGIME_COLORS, REGIME_FILLS, REGIME_NAMES
from dashboard._mock_data import (
    generate_all,
    generate_backtest_stats,
    generate_cumulative_pnl,
    generate_features,
    generate_hmm_output,
    generate_snapshots,
    generate_transition_matrix,
)
from dashboard.callbacks import register_callbacks
from dashboard.components.depth_surface import _build_depth_grid, create_depth_surface_figure
from dashboard.components.diagnostics import create_diagnostics_figure
from dashboard.components.heatmap import _build_volume_matrix, create_heatmap_figure
from dashboard.components.regime_probs import create_regime_probs_figure
from dashboard.pipeline import run_pipeline
from data import download as download_mod
from src.backtest import run_backtest
from src.features import compute_ofi_cks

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
            assert list(strip.text) == [name if state == regime else None for state in states]
            assert strip.hoverinfo == "text"
            # Without a mode, a window under 20 bars gets markers in Plotly's own colours
            assert strip.mode == "lines"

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

    def test_each_band_is_the_probability_of_its_regime(self, data):
        probs = data["hmm"]["state_probs"]
        fig = create_regime_probs_figure(
            data["features"]["timestamp"].values, probs, data["hmm"]["transition_matrix"]
        )
        for regime, name in REGIME_NAMES.items():
            (band,) = [trace for trace in fig.data if trace.name == name]
            np.testing.assert_array_equal(band.y, probs[:, regime])

    def test_transition_labels_keep_five_decimals(self, data):
        matrix = np.array(
            [[0.99962, 0.00038, 0.0], [0.00021, 0.99957, 0.00022], [0, 0.0004, 0.9996]]
        )
        fig = create_regime_probs_figure(
            data["features"]["timestamp"].values, data["hmm"]["state_probs"], matrix
        )
        cells = fig.data[-1]

        np.testing.assert_allclose(np.array(cells.text, dtype=float), matrix, atol=0.000005)
        assert "%{z:.5f}" in cells.hovertemplate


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
            pd.Timestamp(value).strftime("%m-%d %H:%M:%S") for value in axis.tickvals
        ]

    @pytest.mark.parametrize("freq", ["1D", "1h", "1min", "5s", "1s", "100ms", "10ms"])
    def test_time_ticks_differ_in_any_window(self, freq):
        snapshots = generate_snapshots(n_timestamps=11, freq=freq)
        fig = create_depth_surface_figure(snapshots, np.zeros(11, dtype=int))
        assert len(set(fig.layout.scene.yaxis.ticktext)) == 6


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

    @staticmethod
    def _backgrounds(n_segments: int) -> list:
        data = generate_all(n_timestamps=2 * n_segments)
        states = np.repeat(np.arange(n_segments) % 3, 2)
        fig = create_diagnostics_figure(data["features"], states, data["cumulative_pnl"])
        return [shape for shape in fig.layout.shapes if shape.type == "rect"]

    def test_every_regime_segment_is_shaded_in_every_subplot(self):
        rectangles = self._backgrounds(129)
        axes = [rectangle.xref for rectangle in rectangles]
        colors = [rectangle.fillcolor for rectangle in rectangles if rectangle.xref == "x3"]

        assert {axis: axes.count(axis) for axis in axes} == dict.fromkeys(
            ["x", "x2", "x3", "x4", "x5"], 129
        )
        assert colors == [REGIME_COLORS[segment % 3] for segment in range(129)]

    def test_shading_stops_above_a_thousand_segments(self):
        assert len(self._backgrounds(1000)) == 5000
        assert self._backgrounds(1001) == []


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
        # Plotly hides a point on the first bound: the last bar must lie before it
        assert [pd.Timestamp(bound) for bound in gap.bounds] == [
            times[n_bars // 2] + (times[1] - times[0]),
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

    @pytest.mark.parametrize(
        "text", ["2025/02/02", "2025-02", "Feb 2 2025", "2025-02-01 10:00 UTC"]
    )
    def test_other_common_forms_of_a_date_are_taken(self, text):
        assert app_mod.parse_args(["--start", text]).start == text

    @pytest.mark.parametrize("option", ["--start", "--end"])
    @pytest.mark.parametrize("text", ["2025-02-30", "garbage", "", "NaT", "-1", "2025-W05-6"])
    def test_a_date_that_does_not_exist_is_refused_by_name(self, option, text, capsys):
        with pytest.raises(SystemExit):
            app_mod.parse_args([option, text])
        assert f"{option}: {text!r} is not a date" in capsys.readouterr().err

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

    @pytest.mark.parametrize("folder", [".", "missing"])
    def test_the_suggested_download_command_runs(self, folder, tmp_path, monkeypatch):
        monkeypatch.setattr(pipeline, "DATA_DIR", tmp_path / folder)
        with pytest.raises(pipeline.NoDataError) as error:
            run_pipeline("ETHUSDT")
        command = re.search(r"`python (.+?)`", str(error.value)).group(1).split()

        # Run a copy: the script saves next to itself
        script = tmp_path / command[0]
        script.parent.mkdir()
        shutil.copy(download_mod.__file__, script)
        get = MagicMock(return_value=MagicMock(status_code=200, content=b"day"))
        monkeypatch.setattr(download_mod.requests, "get", get)
        monkeypatch.setattr(sys, "argv", command)
        runpy.run_path(str(script), run_name="__main__")

        (saved,) = (script.parent / "raw").iterdir()
        assert saved.name == "bybit_book_snapshot_25_2024-01-01_ETHUSDT.csv.gz"

    def test_fewer_snapshots_than_states_are_refused(self, raw_dir, write_rows, generated_rows):
        write_rows(raw_dir, generated_rows.head(2))

        with pytest.raises(pipeline.NoDataError, match="Only 2 snapshot"):
            run_pipeline("BTCUSDT")

    def test_sample_interval_is_passed_on_in_microseconds(self, monkeypatch):
        run = MagicMock()
        monkeypatch.setattr(pipeline, "run_pipeline", run)

        app_mod.load_data(app_mod.parse_args(["--sample-interval", "250"]))

        assert run.call_args.kwargs["sample_interval_us"] == 250_000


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
    def _page(monkeypatch, start: str, missing: str = "0D") -> tuple[str, dmc.RangeSlider]:
        """Header date and time slider for 61 minutes from *start*, with other dates typed.

        The bars from the 31st on come later by *missing*.
        """
        data = generate_all(n_timestamps=61, start=start, freq="1min")
        for frame in (data["snapshots"], data["features"]):
            frame.loc[30:, "timestamp"] += pd.Timedelta(missing)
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
        return date, slider

    def test_one_day(self, monkeypatch):
        date, slider = self._page(monkeypatch, "2025-02-01 09:00")
        assert date == "2025-02-01 09:00 - 2025-02-01 10:00"
        assert slider.marks[0]["label"] == "09:00:00"
        assert slider.marks[-1]["label"] == "10:00:00"
        assert slider.className is None

    def test_two_days(self, monkeypatch):
        date, slider = self._page(monkeypatch, "2025-02-01 23:30")
        assert date == "2025-02-01 23:30 - 2025-02-02 00:30"
        assert slider.marks[0]["label"] == "02-01 23:30"
        assert slider.marks[-1]["label"] == "02-02 00:30"
        # On a phone the style sheet hides every second label of this class only
        css = (Path(app_mod.__file__).parent / "assets" / "styles.css").read_text()
        assert f".{slider.className} .mantine-RangeSlider-markWrapper:nth-child(even)" in css

    def test_a_missing_day_is_named(self, monkeypatch):
        date, _ = self._page(monkeypatch, "2025-02-01 09:00", missing="1D")
        assert date == "2025-02-01 09:00 - 2025-02-02 10:00 (1 gap, cut from the charts)"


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
# Panels after a move of the time slider
# ---------------------------------------------------------------------------


def _slider_callback(data: dict):
    """Return the function that register_callbacks hands to Dash."""
    registered = []

    class StubApp:
        def callback(self, outputs, inputs):
            self.outputs = [output.component_id for output in outputs]
            return registered.append

    stub = StubApp()
    register_callbacks(stub, data)
    (update_panels,) = registered
    return lambda time_range: dict(zip(stub.outputs, update_panels(time_range), strict=True))


def _traces(fig: go.Figure) -> dict:
    return {trace.name: trace for trace in fig.data}


def test_every_panel_shows_the_bars_the_slider_selects():
    data = generate_all(n_timestamps=300)
    rows = slice(100, 201)
    snapshots, features = data["snapshots"].iloc[rows], data["features"].iloc[rows]
    states, probs = data["hmm"]["states"][rows], data["hmm"]["state_probs"][rows]
    times = features["timestamp"].to_numpy()

    panels = _slider_callback(data)([100, 200])

    heatmap = _traces(panels["heatmap-panel"])
    np.testing.assert_array_equal(heatmap["Mid Price"].x, times)
    np.testing.assert_array_equal(heatmap["Mid Price"].y, snapshots["mid_price"])
    bands = _traces(panels["regime-probs-panel"])
    for regime, name in REGIME_NAMES.items():
        np.testing.assert_array_equal(heatmap[name].y, states == regime)
        np.testing.assert_array_equal(bands[name].x, times)
        np.testing.assert_array_equal(bands[name].y, probs[:, regime])

    (surface,) = panels["depth-surface-panel"].data
    _, _, volume, _ = _build_depth_grid(snapshots)
    np.testing.assert_array_equal(surface.z, volume)

    diagnostics = _traces(panels["diagnostics-panel"])
    shown = {
        "VPIN": features["VPIN"],
        "OFI": features["OFI_1"],
        "\u03bb": features["kyle_lambda"],
        "Spread": features["spread_bps"],
        "Cum. PnL": data["cumulative_pnl"][rows],
    }
    assert diagnostics.keys() == shown.keys()
    for name, values in shown.items():
        np.testing.assert_array_equal(diagnostics[name].x, times)
        np.testing.assert_array_equal(diagnostics[name].y, values)


# ---------------------------------------------------------------------------
# Start of the held-out part
# ---------------------------------------------------------------------------


def _held_out_lines(fig: go.Figure) -> list[pd.Timestamp]:
    """Times of the labelled lines in the PnL subplot of a diagnostics figure."""
    lines = [
        pd.Timestamp(shape.x0)
        for shape in fig.layout.shapes
        if shape.type == "line" and shape.xref == "x5" and shape.x0 == shape.x1
    ]
    labels = [note.x for note in fig.layout.annotations if note.text == "held-out part"]
    assert [pd.Timestamp(x) for x in labels] == lines
    return lines


def _diagnostics_figure(layout) -> go.Figure:
    (graph,) = [c for c in _components(layout) if getattr(c, "id", None) == "diagnostics-panel"]
    return graph.figure


def test_a_walk_forward_page_marks_the_start_of_the_held_out_part(monkeypatch):
    data = generate_all(n_timestamps=300)
    data["backtest_stats"] = {"out_of_sample": {}, "split_index": 210, "train_frac": 0.7}
    split_time = data["features"]["timestamp"][210]
    monkeypatch.setattr(app_mod, "load_data", lambda _args: data)
    layout = app_mod.create_app(app_mod.parse_args([])).layout
    move_slider = _slider_callback(data)

    assert _held_out_lines(_diagnostics_figure(layout)) == [split_time]
    assert "average regime durations over all bars" in str(layout)
    assert _held_out_lines(move_slider([100, 250])["diagnostics-panel"]) == [split_time]
    assert _held_out_lines(move_slider([0, 150])["diagnostics-panel"]) == []


def test_a_demo_page_marks_no_held_out_part():
    layout = app_mod.create_app(app_mod.parse_args(["--demo"])).layout

    assert _held_out_lines(_diagnostics_figure(layout)) == []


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
# What the page says about its numbers
# ---------------------------------------------------------------------------


def _page_text(layout) -> str:
    """Every piece of text on the page, one to a line."""
    children = [getattr(component, "children", None) for component in _components(layout)]
    pieces = [c if isinstance(c, list) else [c] for c in children]
    return "\n".join(text for piece in pieces for text in piece if isinstance(text, str))


@pytest.fixture
def file_page(raw_dir, write_rows, generated_rows) -> str:
    """Text of a page built from a file of a spot exchange."""
    write_rows(raw_dir, generated_rows.head(300).assign(exchange="binance"), exchange="binance")
    return _page_text(app_mod.create_app(app_mod.parse_args([])).layout)


def test_the_demo_page_says_that_its_numbers_are_random():
    page = _page_text(app_mod.create_app(app_mod.parse_args(["--demo"])).layout)

    assert DEMO_NOTICE in page.splitlines()
    assert "None (mock regimes)" in page
    assert "Random numbers" in page
    assert not re.search(r"GaussianHMM|Baum-Welch|covariance HMM|enter on Trending", page)


def test_a_page_built_from_files_names_the_model_and_has_no_demo_notice(file_page):
    assert DEMO_NOTICE not in file_page
    assert "mock regimes" not in file_page
    assert "GaussianHMM (K=3, diag cov)" in file_page
    assert "Baum-Welch" in file_page


def test_a_spot_symbol_is_not_called_a_perpetual(file_page):
    assert "Tardis, binance (BTCUSDT)" in file_page
    assert "BTCUSDT" in file_page.splitlines()
    assert "Perp" not in file_page


@pytest.mark.parametrize("train_frac", [0.7, None])
def test_the_exit_rule_gives_the_loss_the_backtest_stops_at(monkeypatch, train_frac):
    data = generate_all(n_timestamps=60)
    data["backtest_stats"] = {}
    if train_frac:
        data["backtest_stats"] = {"out_of_sample": {}, "split_index": 42, "train_frac": train_frac}
    monkeypatch.setattr(app_mod, "load_data", lambda _args: data)
    page = _page_text(app_mod.create_app(app_mod.parse_args([])).layout)

    losses = re.findall(
        r"close on Toxic or Quiet, or once the trade has lost more than ([\d.]*\d) net", page
    )

    stop_loss = inspect.signature(run_backtest).parameters["stop_loss"].default
    assert [float(loss) for loss in losses] == [stop_loss] * 2  # caption and diagnostics panel


# ---------------------------------------------------------------------------
# Readability
# ---------------------------------------------------------------------------


def _contrast(first: str, second: str) -> float:
    """WCAG contrast ratio of two hex colors."""

    def luminance(color: str) -> float:
        channels = np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)]) / 255
        linear = np.where(
            channels <= 0.04045, channels / 12.92, ((channels + 0.055) / 1.055) ** 2.4
        )
        return float(linear @ [0.2126, 0.7152, 0.0722])

    dark, light = sorted([luminance(first), luminance(second)])
    return (light + 0.05) / (dark + 0.05)


@pytest.fixture(scope="module")
def demo_app():
    return app_mod.create_app(app_mod.parse_args(["--demo"]))


@pytest.fixture(scope="module")
def dark_shades(demo_app) -> list[str]:
    """The "dark" colors of the page; Mantine paints cards in number 7."""
    return demo_app.layout.theme["colors"]["dark"]


def test_regime_colors_differ_in_lightness_and_stand_out_from_the_card(dark_shades):
    for first, second in itertools.combinations(REGIME_COLORS.values(), 2):
        assert _contrast(first, second) >= 1.3
    for color in REGIME_COLORS.values():
        assert _contrast(color, dark_shades[7]) >= 4.5


def test_regime_fills_match_the_regime_colors():
    for regime, color in REGIME_COLORS.items():
        channels = ",".join(str(int(color[i : i + 2], 16)) for i in (1, 3, 5))
        assert REGIME_FILLS[regime] == f"rgba({channels},0.10)"


def test_small_text_stands_out_from_the_card(demo_app, dark_shades):
    shades = {"dimmed": dark_shades[2]} | {f"dark.{i}": c for i, c in enumerate(dark_shades)}
    colors = {
        text.children: shades[text.c]
        for text in _components(demo_app.layout)
        if isinstance(text, dmc.Text) and text.c in shades and re.search(r"\w", text.children)
    }
    css = (Path(app_mod.__file__).parent / "assets" / "styles.css").read_text()
    marks = re.search(r"markLabel \{[^}]*?color: (#\w{6})", css).group(1)

    assert any("Kyle 1985" in text for text in colors)
    assert min(_contrast(color, dark_shades[7]) for color in colors.values()) >= 4.5
    assert _contrast(marks, dark_shades[7]) >= 4.5


def test_the_digits_of_the_transition_matrix_stand_out_from_every_cell():
    data = generate_all(n_timestamps=20)
    fig = create_regime_probs_figure(
        data["features"]["timestamp"].values,
        data["hmm"]["state_probs"],
        data["hmm"]["transition_matrix"],
    )
    (matrix,) = fig.select_traces(selector={"type": "heatmap"})

    for _, color in matrix.colorscale:
        assert _contrast(color, matrix.textfont.color) >= 4.5


def test_the_diagnostics_titles_name_the_threshold_and_the_means():
    data = generate_all(n_timestamps=300)
    states, features = data["hmm"]["states"], data["features"]
    fig = create_diagnostics_figure(features, states, data["cumulative_pnl"])

    # Five titles and nothing else, so no label lies on a curve
    vpin, _, kyle, _, _ = [note.text for note in fig.layout.annotations]
    (threshold,) = [s.y0 for s in fig.layout.shapes if s.line.dash == "dash" and s.yref == "y"]
    assert f"alert threshold {threshold}" in vpin
    for regime, mean in features["kyle_lambda"].groupby(states).mean().items():
        assert f'{REGIME_COLORS[regime]}">{REGIME_NAMES[regime]} {mean:.4f}<' in kyle


def test_the_slider_and_the_page_language_are_named_for_screen_readers(demo_app):
    (slider,) = [c for c in _components(demo_app.layout) if isinstance(c, dmc.RangeSlider)]
    page = demo_app.server.test_client().get("/").get_data(as_text=True)

    assert slider.thumbFromLabel == "First bar shown"
    assert slider.thumbToLabel == "Last bar shown"
    assert '<html lang="en">' in page


# ---------------------------------------------------------------------------
# Order flow shown in the diagnostics panel
# ---------------------------------------------------------------------------


def test_the_order_flow_panel_shows_the_depth_one_flow_it_names(
    raw_dir, write_rows, generated_rows
):
    write_rows(raw_dir, generated_rows.head(300))
    result = run_pipeline("BTCUSDT", sample_interval_us=1_000_000)
    fig = create_diagnostics_figure(
        result["features"], result["hmm"]["states"], result["cumulative_pnl"]
    )
    flow = compute_ofi_cks(result["snapshots"], depths=[1])["ofi_cks_1"]

    # The first bar has no earlier book to compare with
    np.testing.assert_allclose(_traces(fig)["OFI"].y[1:], flow[1:])
    assert "Order Flow Imbalance (Cont, Kukanov & Stoikov, depth 1)" in [
        note.text for note in fig.layout.annotations
    ]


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
