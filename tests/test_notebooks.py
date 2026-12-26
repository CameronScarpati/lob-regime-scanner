"""Run the code cells of every notebook, so that a broken one fails the suite."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from plotly.basedatatypes import BaseFigure
from scipy import stats

from dashboard import _mock_data
from src.features import (
    build_feature_matrix,
    compute_kyles_lambda,
    compute_realized_volatility,
    compute_vpin,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = sorted((REPO_ROOT / "notebooks").glob("*.ipynb"))

# Figures are built but not displayed, which would need a browser.
PREAMBLE = """
from plotly.basedatatypes import BaseFigure

BaseFigure.show = lambda self, *args, **kwargs: None
"""


def test_the_notebooks_are_found():
    assert len(NOTEBOOKS) >= 4


def _cells(name: str, kind: str) -> list[str]:
    """The text of every *kind* cell of the notebook whose file name starts with *name*."""
    path = next(path for path in NOTEBOOKS if path.name.startswith(name))
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    return ["".join(cell["source"]) for cell in cells if cell["cell_type"] == kind]


def _run(code: list[str], folder: Path) -> None:
    """Run the code in a new process, which gives the generated data the same
    random state as a fresh kernel."""
    run = subprocess.run(
        [sys.executable, "-"],
        input="\n\n".join([PREAMBLE, *code]),
        cwd=folder,
        env={
            **os.environ,
            "MPLBACKEND": "Agg",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONPATH": str(REPO_ROOT),
        },
        capture_output=True,
        encoding="utf-8",
        timeout=900,
    )

    assert run.returncode == 0, run.stderr[-3000:]


@pytest.fixture
def notebook_frame(monkeypatch):
    """Return a function that generates the frame a notebook sees in a fresh kernel."""

    def frame(n_timestamps: int) -> pd.DataFrame:
        monkeypatch.setattr(_mock_data, "_RNG", np.random.default_rng(42))
        return _mock_data.generate_snapshots(n_timestamps=n_timestamps)

    return frame


def _middle_third(n: int) -> np.ndarray:
    """True on the rows to which the generator adds a drift."""
    row = np.arange(n)
    return (row >= n // 3) & (row < 2 * n // 3)


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda path: path.stem)
def test_notebook_runs(path):
    _run(_cells(path.name, "code"), path.parent)


def test_the_recipe_for_snapshot_files_runs(tmp_path, generated_rows, write_rows):
    recipe = next(
        re.search(r"```python\n(.*?)```", text, flags=re.DOTALL)[1]
        for text in _cells("01", "markdown")
        if "```python" in text
    )
    code = [
        re.sub(r"^df = generate_snapshots\(.*\)$", lambda _: recipe, cell, flags=re.MULTILINE)
        for cell in _cells("01", "code")
    ]
    assert sum(recipe in cell for cell in code) == 1

    (tmp_path / "notebooks").mkdir()
    (tmp_path / "data" / "raw").mkdir(parents=True)
    write_rows(tmp_path / "data" / "raw", generated_rows)
    _run(code, tmp_path / "notebooks")


def test_the_exploration_summary_matches_its_data(notebook_frame):
    summary = _cells("01", "markdown")[-1]
    df = notebook_frame(7200)
    returns = np.log(df["mid_price"]).diff()
    imbalance = (df["bid_qty_1"] - df["ask_qty_1"]) / (df["bid_qty_1"] + df["ask_qty_1"])
    middle = _middle_third(len(df))

    assert int(re.search(r"\((\d+) columns", summary)[1]) == df.shape[1]
    kurtosis = re.search(r"excess kurtosis of ([\d.]+)", summary)
    assert float(kurtosis[1]) == round(stats.kurtosis(returns.dropna()), 2)
    spread = re.search(r"mean ([\d.]+) dollars against ([\d.]+)", summary)
    assert float(spread[1]) == round(df["spread"][middle].mean(), 2)
    assert float(spread[2]) == round(df["spread"][~middle].mean(), 2)
    correlation = re.search(r"next return \(correlation ([\d.]+)\)", summary)
    assert float(correlation[1]) == abs(round(imbalance.corr(returns.shift(-1)), 2))
    assert returns[middle].mean() > 10 * abs(returns[~middle].mean())


def test_the_feature_summary_matches_its_data(notebook_frame):
    summary = _cells("02", "markdown")[-1]
    df = notebook_frame(3600)
    vpin = compute_vpin(df).dropna()

    figures = re.search(r"between ([\d.]+) and ([\d.]+) with median ([\d.]+),", summary)
    assert [float(figure) for figure in figures.groups()] == [
        round(value, 2) for value in (vpin.min(), vpin.max(), vpin.median())
    ]
    assert (
        int(re.search(r"(\d+) features assembled", summary)[1]) == build_feature_matrix(df).shape[1]
    )


def test_the_drift_raises_the_volatility_of_the_middle_third(notebook_frame):
    summary = _cells("02", "markdown")[-1]
    assert "about a tenth higher in the middle third" in summary

    df = notebook_frame(3600)
    middle = _middle_third(len(df))
    log_mid = np.log(df["mid_price"])
    flat = df.assign(mid_price=np.exp(log_mid - 0.00005 * np.cumsum(middle)))
    for rows in (60, 300):
        full = np.arange(len(df)) >= rows  # windows that are filled
        excess, excess_without_drift = (
            volatility[middle & full].mean() / volatility[~middle & full].mean() - 1
            for volatility in (
                compute_realized_volatility(frame)[f"rvol_{rows}s"] for frame in (df, flat)
            )
        )
        assert 0.05 < excess < 0.15
        assert abs(excess_without_drift) < excess / 2


def test_vpin_is_plotted_at_the_times_of_its_rows(monkeypatch):
    figures = []
    monkeypatch.setattr(BaseFigure, "show", lambda self, *args, **kwargs: figures.append(self))
    monkeypatch.chdir(REPO_ROOT / "notebooks")
    monkeypatch.syspath_prepend("..")
    code = _cells("02", "code")
    chosen = [code[0], code[1], next(cell for cell in code if "vpin = compute_vpin" in cell)]

    names = {}
    exec("\n\n".join(chosen), names)

    line = figures[-1].data[0]
    vpin = pd.Series(names["vpin"].to_numpy(), index=pd.to_datetime(names["df"]["timestamp"]))
    np.testing.assert_array_equal(np.asarray(line.y), vpin.dropna().to_numpy())
    assert list(pd.to_datetime(np.asarray(line.x))) == list(vpin.dropna().index)


def test_trade_sides_move_lambda_and_not_vpin(notebook_frame):
    summary = _cells("04", "markdown")[-1]
    assert "VPIN does not read trade sides" in summary

    df = notebook_frame(3600)
    other_side = {"buy": "sell", "sell": "buy"}
    swapped = df.assign(last_trade_side=df["last_trade_side"].map(other_side))

    pd.testing.assert_series_equal(compute_vpin(swapped), compute_vpin(df))
    kyles_lambda = compute_kyles_lambda(df)
    pd.testing.assert_series_equal(compute_kyles_lambda(swapped), -kyles_lambda)
    assert kyles_lambda.abs().max() > 0
