"""Tests for the synthetic snapshot generator."""

import contextlib
import gzip
from unittest.mock import MagicMock

import pytest

from data import download as download_mod
from data import generate_realistic as generator
from src.data_loader import find_files, parse_file_name

DAY = "2025-02-01"
ROWS = ["1,2,3"] * 4


@pytest.fixture
def quick_days(monkeypatch) -> None:
    """Replace the simulated day with four short rows."""
    monkeypatch.setattr(generator, "_simulate_day", lambda *a, **k: (ROWS, 1.0))


def test_one_file_a_day_up_to_three_days(tmp_path, quick_days):
    assert len(generator.generate_realistic_data(n_days=2, output_dir=tmp_path)) == 2


def test_three_days_are_generated(tmp_path, quick_days):
    assert len(generator.generate_realistic_data(n_days=3, output_dir=tmp_path)) == 3


@pytest.mark.parametrize("n_days", [4, 5])
def test_more_than_three_days_are_refused(tmp_path, quick_days, n_days):
    with pytest.raises(ValueError, match="only 3 days are configured"):
        generator.generate_realistic_data(n_days=n_days, output_dir=tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_the_loader_finds_a_generated_file_under_its_own_name(tmp_path, quick_days):
    paths = generator.generate_realistic_data(n_days=2, output_dir=tmp_path)

    assert find_files(tmp_path, "BTCUSDT") == paths
    assert {parse_file_name(path).exchange for path in paths} == {generator.SYNTHETIC_EXCHANGE}


def test_a_generated_day_does_not_stand_in_for_a_download(tmp_path, quick_days, monkeypatch):
    generator.generate_realistic_data(start_date=DAY, n_days=1, output_dir=tmp_path)
    get = MagicMock(return_value=MagicMock(status_code=200, content=b"downloaded"))
    monkeypatch.setattr(download_mod.requests, "get", get)

    download_mod.download("BTCUSDT", DAY, DAY, tmp_path)

    assert get.call_count == 1


def test_an_interrupted_day_is_generated_again(tmp_path, quick_days, monkeypatch):
    def stops_part_way():
        yield from ROWS[:2]
        raise KeyboardInterrupt

    with monkeypatch.context() as patch, contextlib.suppress(KeyboardInterrupt):
        patch.setattr(generator, "_simulate_day", lambda *a, **k: (stops_part_way(), 1.0))
        generator.generate_realistic_data(n_days=1, output_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []

    (path,) = generator.generate_realistic_data(n_days=1, output_dir=tmp_path)

    with gzip.open(path, "rt") as file:
        assert len(file.readlines()) == 1 + len(ROWS)
