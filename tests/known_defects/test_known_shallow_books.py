"""Files that carry fewer than ten book levels a side."""

import re

import pandas as pd
import pytest

from dashboard.app import create_app, parse_args


def _keep_levels(rows: pd.DataFrame, n_levels: int) -> pd.DataFrame:
    """Drop every price and amount column at or beyond level *n_levels*."""
    keep = []
    for column in rows.columns:
        level = re.search(r"\[(\d+)\]", column)
        if level is None or int(level.group(1)) < n_levels:
            keep.append(column)
    return rows[keep]


def test_dashboard_builds_from_ten_levels(raw_dir, write_rows, generated_rows):
    write_rows(raw_dir, _keep_levels(generated_rows.head(300), 10))

    assert create_app(parse_args([])).layout is not None


@pytest.mark.xfail(
    strict=True,
    raises=KeyError,
    reason="five-level files, which the downloader offers, "
    "stop the pipeline with a KeyError about columns for levels 6 to 10",
)
def test_five_level_file_builds_or_is_refused_by_depth(raw_dir, write_rows, generated_rows):
    """Either a working dashboard or a ValueError that names the depth is accepted."""
    rows = _keep_levels(generated_rows.head(300), 5)
    write_rows(raw_dir, rows, data_type="book_snapshot_5")

    try:
        app = create_app(parse_args([]))
    except ValueError as error:
        assert re.search(r"level|depth", str(error), re.IGNORECASE)
        return

    assert app.layout is not None
