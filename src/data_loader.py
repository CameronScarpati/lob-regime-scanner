"""Parse Tardis book_snapshot CSV data into pandas DataFrames.

Handles Tardis book_snapshot CSV (.csv.gz) — Pre-reconstructed snapshots
from tardis.dev with columns: timestamp, local_timestamp,
asks[0..N].price, asks[0..N].amount, bids[0..N].price, bids[0..N].amount.

Provides two loading paths:
  - load(): Expands into per-level events for BookReconstructor (slow, legacy)
  - load_snapshots(): Converts directly to the snapshots DataFrame format
    used by the features pipeline — much faster, skips reconstruct step.
"""

import logging
import re
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Default: keep one snapshot per 1s — gives ZSCORE_WINDOW=300 a meaningful
# 5-minute rolling window for microstructure signals (OFI, spread dynamics)
# while keeping data tractable (~86k/day).
DEFAULT_SAMPLE_INTERVAL_US = 1_000_000

# Two bars further apart than this many median spacings are not consecutive:
# data is missing between them (a date without a file, or a long outage).
GAP_SPACINGS = 100


def bar_spacing_us(timestamps: np.ndarray, default_us: int) -> float:
    """Median spacing of the loaded bars, in microseconds.

    The sampling interval only sets a minimum spacing: files with coarser
    snapshots keep their own spacing, so the bars have to be measured.
    """
    if len(timestamps) < 2:
        return float(default_us)
    spacing = float(np.median(np.diff(timestamps)))
    return spacing if spacing > 0 else float(default_us)


def gap_before(timestamps: np.ndarray, spacing_us: float) -> np.ndarray:
    """Mark each bar that follows a gap of more than ``GAP_SPACINGS`` spacings.

    The first bar is never marked. Contiguous daily files joined at midnight
    have no gap between them.
    """
    mask = np.zeros(len(timestamps), dtype=bool)
    mask[1:] = np.diff(timestamps) > GAP_SPACINGS * spacing_us
    return mask


def _detect_levels(columns: list[str]) -> tuple[list[str], list[str]]:
    """Detect ask and bid price columns from CSV headers."""
    ask_cols = sorted(
        [c for c in columns if c.startswith("asks[") and c.endswith("].price")],
        key=lambda c: int(c.split("[")[1].split("]")[0]),
    )
    bid_cols = sorted(
        [c for c in columns if c.startswith("bids[") and c.endswith("].price")],
        key=lambda c: int(c.split("[")[1].split("]")[0]),
    )
    return ask_cols, bid_cols


def _require_levels(path: Path, ask_cols: list[str], bid_cols: list[str]) -> None:
    """Raise ValueError if a file has no price levels in its columns."""
    if not ask_cols or not bid_cols:
        raise ValueError(
            f"{path.name} has no asks[0].price and bids[0].price columns. The loader reads "
            "Tardis book_snapshot files such as book_snapshot_25; incremental_book_L2 files "
            "hold single updates and cannot be loaded."
        )


def load(path: Path | str, max_rows: int | None = None) -> pd.DataFrame:
    """Load a Tardis book_snapshot CSV and convert to the event format.

    Tardis book_snapshot_25 files have columns:
        timestamp, local_timestamp,
        asks[0].price, asks[0].amount, ..., asks[24].price, asks[24].amount,
        bids[0].price, bids[0].amount, ..., bids[24].price, bids[24].amount

    Each row is a full snapshot of the top N levels. We expand each row
    into individual price-level events compatible with the rest of the
    pipeline.

    Args:
        path: Path to the Tardis CSV (.csv.gz or .csv).
        max_rows: If set, only read this many snapshot rows.

    Returns:
        DataFrame with columns:
            timestamp_us: int64 (microseconds since epoch)
            type: str (always 'snapshot')
            side: str ('bid' or 'ask')
            price: float64
            qty: float64
            update_id: int64 (row number of the snapshot in the file)
            seq: int64 (same as update_id)

        Rows are sorted by timestamp, then by row number, so two snapshots
        with one timestamp stay apart and in file order.

        A side without any level in a snapshot gets one row with a NaN price
        and zero qty, so that reconstructing the book empties that side.

    Raises:
        ValueError: If the file has no price levels in its columns, as an
            incremental_book_L2 file.
    """
    path = Path(path)

    read_kwargs = {}
    if max_rows is not None:
        read_kwargs["nrows"] = max_rows

    df = pd.read_csv(path, **read_kwargs)

    # Detect the number of levels per side
    ask_price_cols, bid_price_cols = _detect_levels(df.columns.tolist())
    _require_levels(path, ask_price_cols, bid_price_cols)
    n_ask_levels = len(ask_price_cols)
    n_bid_levels = len(bid_price_cols)

    # Timestamp: Tardis provides microseconds since epoch
    ts_col = "timestamp" if "timestamp" in df.columns else df.columns[0]
    timestamps = df[ts_col].values.astype(np.int64)

    # If timestamps look like milliseconds, convert to microseconds
    if len(timestamps) > 0 and timestamps.max() < 1e15:
        timestamps = timestamps * 1000

    n_rows = len(df)
    row_ids = np.arange(n_rows, dtype=np.int64)
    frames = []

    def events(side: str, rows: np.ndarray, price, qty) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "timestamp_us": timestamps[rows],
                "type": "snapshot",
                "side": side,
                "price": price,
                "qty": qty,
                "update_id": row_ids[rows],
                "seq": row_ids[rows],
            }
        )

    # Vectorized extraction — process all rows at once per level
    for side, price_cols in [("ask", ask_price_cols), ("bid", bid_price_cols)]:
        empty = np.ones(n_rows, dtype=bool)
        for _i, pcol in enumerate(price_cols):
            acol = pcol.replace(".price", ".amount")
            prices = df[pcol].values.astype(np.float64)
            qtys = df[acol].values.astype(np.float64)

            # Filter out NaN and zero-quantity levels
            mask = np.isfinite(prices) & np.isfinite(qtys) & (qtys > 0)
            empty &= ~mask
            if mask.any():
                frames.append(events(side, mask, prices[mask], qtys[mask]))
        if empty.any():
            frames.append(events(side, empty, np.nan, 0.0))

    if not frames:
        return pd.DataFrame(
            columns=["timestamp_us", "type", "side", "price", "qty", "update_id", "seq"]
        )

    result = pd.concat(frames, ignore_index=True)
    result = result.sort_values(["timestamp_us", "seq"]).reset_index(drop=True)

    logger.info(
        "Loaded %d rows from Tardis snapshot %s (%d snapshots, %d+%d levels/side, ts range %.3fs)",
        len(result),
        path.name,
        n_rows,
        n_bid_levels,
        n_ask_levels,
        (result["timestamp_us"].max() - result["timestamp_us"].min()) / 1e6,
    )
    return result


# Keep old name as alias for backwards compatibility in imports
load_tardis_snapshot = load


# {exchange}_{data type}_{date}_{symbol}, as data/download.py names its files.
# Exchange names hold no underscore; data types and symbols can.
_FILE_NAME_RE = re.compile(
    r"(?P<exchange>[^_]+)_(?P<data_type>.+?)_(?P<date>\d{4}-\d{2}-\d{2})_(?P<symbol>.+)"
    r"\.csv(?:\.gz)?"
)


class FileName(NamedTuple):
    """What the name of a data file says it holds."""

    exchange: str
    data_type: str
    date: str
    symbol: str


def parse_file_name(path: Path) -> FileName | None:
    """Split a data file's name into its parts, or None if it has another form."""
    match = _FILE_NAME_RE.fullmatch(path.name)
    return FileName(**match.groupdict()) if match else None


def _utc_date(when: str) -> str:
    """ISO date of a date or time; one without a time zone is read as UTC."""
    moment = pd.Timestamp(when)
    if moment.tzinfo is not None:
        moment = moment.tz_convert("UTC")
    return moment.strftime("%Y-%m-%d")


def find_files(
    directory: Path | str,
    symbol: str | None = None,
    start: str | None = None,
    end: str | None = None,
) -> list[Path]:
    """List the CSV files of a directory for one symbol and range of dates.

    A symbol has to equal the one in the file name, ignoring case. Files whose
    name has another form than the downloader's say nothing about symbol or
    date: they are kept when no symbol is asked for and left out otherwise.

    Files hold whole days, so only the dates of ``start`` and ``end`` count: a
    time of day in either keeps the file of that day.
    """
    directory = Path(directory)
    first = _utc_date(start) if start is not None else None
    last = _utc_date(end) if end is not None else None
    kept = []
    for path in sorted({*directory.glob("*.csv.gz"), *directory.glob("*.csv")}):
        name = parse_file_name(path)
        if name is None:
            if symbol:
                logger.warning(
                    "Skipping %s: its name is not {exchange}_{data type}_{date}_{symbol}.csv.gz",
                    path.name,
                )
            else:
                kept.append(path)
            continue
        if symbol and name.symbol.upper() != symbol.upper():
            continue
        if first is not None and name.date < first:
            continue
        if last is not None and name.date > last:
            continue
        kept.append(path)
    return kept


def _require_one_series(files: list[Path]) -> None:
    """Raise ValueError unless all named files hold the same series.

    Files of two exchanges, data types or symbols overlap in time, and joining
    them would interleave different books.
    """
    names = [name for name in map(parse_file_name, files) if name is not None]
    series = sorted({(name.exchange, name.data_type, name.symbol.upper()) for name in names})
    if len(series) > 1:
        found = "; ".join(" ".join(parts) for parts in series)
        raise ValueError(
            f"The files in {files[0].parent} hold more than one series: {found}. "
            "Keep the files of one exchange, data type and symbol there and move the others."
        )


def load_directory(
    directory: Path | str,
    symbol: str | None = None,
    sort: bool = True,
    **kwargs,
) -> pd.DataFrame:
    """Load all data files from a directory into a single DataFrame.

    Args:
        directory: Path to directory containing data files.
        symbol: If set, only load files named for exactly this symbol.
        sort: Sort by timestamp, then by source row, after concatenation.
        **kwargs: Passed to the underlying loader.

    Returns:
        Concatenated DataFrame from all matching files.

    Raises:
        ValueError: If the files hold more than one exchange, data type or symbol.
    """
    frames = []
    files = find_files(directory, symbol)

    if not files:
        logger.warning("No data files found in %s", directory)
        return pd.DataFrame(
            columns=["timestamp_us", "type", "side", "price", "qty", "update_id", "seq"]
        )
    _require_one_series(files)

    next_id = 0
    for f in files:
        logger.info("Loading %s ...", f.name)
        frame = load(f, **kwargs)
        if not frame.empty:
            # Number the rows on from the last file, so no id is used twice.
            frame[["update_id", "seq"]] += next_id
            next_id = int(frame["seq"].max()) + 1
        frames.append(frame)

    df = pd.concat(frames, ignore_index=True)
    if sort:
        df = df.sort_values(["timestamp_us", "seq"]).reset_index(drop=True)

    logger.info("Loaded %d total rows from %d files", len(df), len(files))
    return df


# ---------------------------------------------------------------------------
# Direct snapshots loading (skips expand→reconstruct round-trip)
# ---------------------------------------------------------------------------


def load_snapshots(
    path: Path | str,
    n_levels: int = 10,
    sample_interval_us: int = DEFAULT_SAMPLE_INTERVAL_US,
    max_rows: int | None = None,
) -> pd.DataFrame:
    """Load Tardis book_snapshot CSV directly into snapshots DataFrame format.

    Converts directly to the schema used by the features pipeline, without
    the intermediate expand→reconstruct step. Much faster for large files.

    Args:
        path: Path to the Tardis CSV (.csv.gz or .csv).
        n_levels: Number of book levels per side in output (default 10).
        sample_interval_us: Keep one snapshot per this many microseconds
            (default 1_000_000 = 1s). Set to 0 to keep all rows.
        max_rows: If set, only read this many CSV rows before subsampling.

    Returns:
        DataFrame with columns:
            timestamp: int64 (microseconds since epoch)
            exchange: str, as named in the file ("" if it names none)
            mid_price: float64
            spread: float64
            bid_price_1..N, bid_qty_1..N: float64
            ask_price_1..N, ask_qty_1..N: float64

    Raises:
        ValueError: If the file has no price levels in its columns, as an
            incremental_book_L2 file.
    """
    path = Path(path)

    read_kwargs = {}
    if max_rows is not None:
        read_kwargs["nrows"] = max_rows

    logger.info("Reading %s ...", path.name)
    df = pd.read_csv(path, **read_kwargs)
    ask_price_cols, bid_price_cols = _detect_levels(df.columns.tolist())
    _require_levels(path, ask_price_cols, bid_price_cols)

    if df.empty:
        return pd.DataFrame()

    # Timestamps
    ts_col = "timestamp" if "timestamp" in df.columns else df.columns[0]
    timestamps = df[ts_col].values.astype(np.int64)
    if timestamps.max() < 1e15:
        timestamps = timestamps * 1000

    # Subsample: keep one row per interval
    if sample_interval_us > 0 and len(timestamps) > 1:
        keep = np.zeros(len(timestamps), dtype=bool)
        keep[0] = True
        last_kept = timestamps[0]
        for i in range(1, len(timestamps)):
            if timestamps[i] - last_kept >= sample_interval_us:
                keep[i] = True
                last_kept = timestamps[i]
        df = df.loc[keep].reset_index(drop=True)
        timestamps = timestamps[keep]
        logger.info(
            "Subsampled to %d snapshots (interval=%d μs)",
            len(df),
            sample_interval_us,
        )

    n_avail_ask = len(ask_price_cols)
    n_avail_bid = len(bid_price_cols)
    n_out = min(n_levels, n_avail_ask, n_avail_bid)

    # Build output DataFrame
    result = pd.DataFrame({"timestamp": timestamps})

    # Extract price/qty arrays for top N levels
    for i in range(n_out):
        ask_p = df[f"asks[{i}].price"].values.astype(np.float64)
        ask_q = df[f"asks[{i}].amount"].values.astype(np.float64)
        bid_p = df[f"bids[{i}].price"].values.astype(np.float64)
        bid_q = df[f"bids[{i}].amount"].values.astype(np.float64)

        result[f"ask_price_{i + 1}"] = ask_p
        result[f"ask_qty_{i + 1}"] = ask_q
        result[f"bid_price_{i + 1}"] = bid_p
        result[f"bid_qty_{i + 1}"] = bid_q

    result["exchange"] = df["exchange"].values if "exchange" in df.columns else ""

    # Compute mid_price and spread from best bid/ask
    result["mid_price"] = (result["bid_price_1"] + result["ask_price_1"]) / 2.0
    result["spread"] = result["ask_price_1"] - result["bid_price_1"]

    logger.info(
        "Loaded %d snapshots from %s (%d levels/side, ts range %.1fs)",
        len(result),
        path.name,
        n_out,
        (timestamps[-1] - timestamps[0]) / 1e6 if len(timestamps) > 1 else 0,
    )
    return result


def load_snapshots_directory(
    directory: Path | str,
    symbol: str | None = None,
    n_levels: int = 10,
    sample_interval_us: int = DEFAULT_SAMPLE_INTERVAL_US,
    start: str | None = None,
    end: str | None = None,
    **kwargs,
) -> pd.DataFrame:
    """Load all Tardis CSV files from a directory into a single snapshots DataFrame.

    Args:
        directory: Path to directory containing CSV files.
        symbol: If set, only load files named for exactly this symbol.
        n_levels: Number of book levels per side.
        sample_interval_us: Subsampling interval in microseconds.
        start: ISO date or time (e.g. '2024-01-01') — skip files before its date.
        end: ISO date or time — skip files after its date.
            Kept files are loaded whole: rows before a start, or after an end,
            with a time of day are kept, and the caller drops them.
        **kwargs: Passed to load_snapshots().

    Returns:
        Concatenated snapshots DataFrame sorted by timestamp.

    Raises:
        ValueError: If the files hold more than one exchange, data type or symbol,
            or a file has no price levels in its columns.
    """
    files = find_files(directory, symbol, start, end)

    if not files:
        logger.warning("No data files found in %s", directory)
        return pd.DataFrame()
    _require_one_series(files)

    frames = []
    for f in files:
        frames.append(
            load_snapshots(f, n_levels=n_levels, sample_interval_us=sample_interval_us, **kwargs)
        )

    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values("timestamp").reset_index(drop=True)
    logger.info("Loaded %d total snapshots from %d files", len(df), len(files))
    return df
