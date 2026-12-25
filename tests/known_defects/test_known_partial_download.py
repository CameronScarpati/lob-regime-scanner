"""Downloads whose write to disk stops part-way."""

import contextlib
import errno
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from data import download as download_mod
from src.data_loader import load_snapshots

DAY = "2024-01-01"


@pytest.fixture
def payload(tmp_path, write_rows, generated_rows) -> bytes:
    """The bytes of a valid compressed snapshot file."""
    source = tmp_path / "source"
    source.mkdir()
    return write_rows(source, generated_rows.head(50), day=DAY).read_bytes()


@pytest.fixture
def requests_get(monkeypatch, payload) -> MagicMock:
    """Serve the payload in place of the network."""

    def respond(*args, **kwargs):
        response = MagicMock(status_code=200, content=payload)
        response.iter_content.side_effect = lambda *a, **k: iter([payload])
        return response

    get = MagicMock(side_effect=respond)
    monkeypatch.setattr(download_mod.requests, "get", get)
    return get


def test_complete_download_is_reused_without_a_second_request(tmp_path, requests_get, payload):
    first = download_mod.download("BTCUSDT", DAY, DAY, tmp_path / "raw")
    second = download_mod.download("BTCUSDT", DAY, DAY, tmp_path / "raw")

    assert first == second
    assert requests_get.call_count == 1
    assert second[0].read_bytes() == payload
    assert len(load_snapshots(second[0])) == 50


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="a write that fails part-way leaves a truncated file, "
    "and later runs return it as already downloaded",
)
def test_interrupted_download_is_fetched_again(tmp_path, requests_get, payload, monkeypatch):
    write_bytes = Path.write_bytes

    def disk_full(self, data):
        write_bytes(self, data[: len(data) // 2])
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as patch, contextlib.suppress(OSError):
        patch.setattr(Path, "write_bytes", disk_full)
        download_mod.download("BTCUSDT", DAY, DAY, tmp_path / "raw")

    paths = download_mod.download("BTCUSDT", DAY, DAY, tmp_path / "raw")

    assert [path.read_bytes() for path in paths] == [payload]
