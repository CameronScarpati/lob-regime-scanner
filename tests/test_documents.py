"""Tests that hold the documents against each other and against the code."""

import inspect
import re
from pathlib import Path

import pytest

from src.backtest import run_backtest
from src.features import (
    HMM_FEATURE_COLS,
    build_feature_matrix,
    estimate_vpin_bucket_volume,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SEGMENT_BARS = {"In-sample": 36288, "Held-out": 15552}
NUMBER_WORDS = {"One": 1, "Two": 2, "Seven": 7, "Eight": 8, "Nine": 9}


def _text(name: str) -> str:
    return (REPO_ROOT / name).read_text(encoding="utf-8")


def _section(text: str, heading: str) -> str:
    """The text under *heading*, up to the next heading of the same or a higher level."""
    level = heading.split()[0]
    body = text.split(f"\n{heading}\n", 1)[1]
    return re.split(rf"^#{{1,{len(level)}}} ", body, maxsplit=1, flags=re.MULTILINE)[0]


def _rows(section: str) -> list[dict[str, str]]:
    """The rows of the first table of *section*, by column heading."""
    lines = [line for line in section.splitlines() if line.startswith("|")]
    header, _, *body = ([cell.strip() for cell in line.strip("|").split("|")] for line in lines)
    return [dict(zip(header, cells, strict=True)) for cells in body]


@pytest.fixture(scope="module")
def results() -> str:
    return _text("docs/results.md")


def test_the_regimes_of_a_segment_add_up_to_its_bars(results):
    bars = dict.fromkeys(SEGMENT_BARS, 0)
    for row in _rows(_section(results, "## 2. Regime Characteristics")):
        bars[row["Segment"]] += int(row["Bars"])

    assert bars == SEGMENT_BARS


def test_net_is_gross_minus_costs(results):
    rows = _rows(_section(results, "## 5. Backtest"))

    assert [row["Segment"] for row in rows] == list(SEGMENT_BARS)
    for row in rows:
        gross, costs, net = (float(row[name]) for name in ("Gross", "Costs", "Net"))
        assert net == pytest.approx(gross - costs, abs=1e-9)
        per_trade = float(row["Gross per trade (bps)"])
        assert per_trade == pytest.approx(gross / int(row["Trades"]) * 1e4, abs=0.01)


def test_the_restarts_add_up_to_ten(results):
    section = _section(results, "## 1. Model Selection")
    counts = re.findall(r"^- (\w+) (?:of the ten|restarts?\b)", section, flags=re.MULTILINE)

    assert sum(NUMBER_WORDS[word] for word in counts) == 10


def test_the_fitted_bars_are_those_with_every_feature(results, generated_rows, write_rows, raw_dir):
    from src.data_loader import load_snapshots

    snapshots = load_snapshots(write_rows(raw_dir, generated_rows))
    observed = build_feature_matrix(snapshots, standardize=False, fill_warmup=False)
    missing = len(observed) - len(observed[HMM_FEATURE_COLS].dropna())

    section = _section(results, "## 1. Model Selection")
    fitted = re.search(r"fitted on the ([\d,]+) training bars that have every feature", section)
    assert int(fitted[1].replace(",", "")) == SEGMENT_BARS["In-sample"] - missing


def test_the_strategy_section_lists_the_exits_of_the_backtest():
    section = _section(_text("docs/methodology.md"), "### 4.2 Strategy Logic")
    defaults = inspect.signature(run_backtest).parameters

    exits = re.findall(r"^- \*\*Exit \((.+?)\):\*\* (.+)$", section, flags=re.MULTILINE)
    assert [name for name, _ in exits] == ["risk", "mean-reversion", "stop-loss"]
    loss = re.search(r"lost more than ([\d.]+) net", exits[2][1])
    assert float(loss[1]) == defaults["stop_loss"].default
    cooldown = re.search(r"\((\d+) bars by default\)", section)
    assert int(cooldown[1]) == defaults["cooldown_bars"].default


@pytest.mark.parametrize("name", ["README.md", "PROJECT_SPEC.md", "docs/results.md"])
def test_every_short_form_of_the_rule_names_the_three_exits(name):
    text = " ".join(_text(name).split())
    loss = inspect.signature(run_backtest).parameters["stop_loss"].default
    exits = f"lose on Toxic or Quiet, or once the trade has lost more than {loss} net"

    # Each text describes the entry in the same words, once for every short form
    entries = len(re.findall(r"cooldown is running", text))
    assert entries >= 1
    assert text.count(exits) == entries


def test_later_training_rows_reach_earlier_ones_through_vpin_alone(
    generated_rows, write_rows, raw_dir
):
    """The one exception the README names to rows that use no later data."""
    from src.data_loader import load_snapshots

    snapshots = load_snapshots(write_rows(raw_dir, generated_rows))
    split, changed_from = 350, 300
    changed = snapshots.copy()
    quantities = [column for column in changed if "_qty_" in column]
    later = changed.index[changed_from:split]
    changed.loc[later, quantities] *= 3

    before, after = (
        build_feature_matrix(
            frame,
            standardize=False,
            vpin_bucket_volume=estimate_vpin_bucket_volume(frame.iloc[:split]),
        ).iloc[:changed_from]
        for frame in (snapshots, changed)
    )

    moved = [column for column in before if not before[column].equals(after[column])]
    assert moved == ["vpin"]
    readme = _text("README.md")
    assert "no feature row draws on future data" not in readme
    assert readme.count("no held-out row draws on later data") == 2


def test_the_imports_of_the_specification_run():
    blocks = re.findall(r"```python\n(.*?)```", _text("PROJECT_SPEC.md"), flags=re.DOTALL)
    imports = [
        line for block in blocks for line in block.splitlines() if re.match(r"(from|import) ", line)
    ]

    assert imports
    for line in imports:
        exec(line, {})
