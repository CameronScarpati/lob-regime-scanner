"""Print the backtest, regime and restart figures behind docs/results.md.

Generates the synthetic snapshot files from ``data/generate_realistic.py``
(fixed seed) in a temporary directory, runs the default pipeline on them with
the settings the dashboard command uses, and prints:

1. gross and net backtest results for the in-sample and held-out segments;
2. mean features and run lengths per regime for the same two segments, the
   price level and dollar spread behind the spread in basis points, and the
   fitted transition matrix;
3. the HMM fit from each random restart, compared with the best one.

The pipeline keeps only its best restart, so the restarts are refitted here
one at a time on the same features, using the same seeds. The last line
checks that the best of them gives the states the pipeline reported.

How the figures were chosen:

- one parameter set, the repository defaults, with no parameter search;
- ten HMM restarts, with the best one picked on training likelihood only;
- the last 30% of bars is held out of the feature scaler, the VPIN bucket
  size, the HMM fit and the restart choice;
- each gross t-statistic is printed with whether it can be told apart from
  zero at the 5% level (two-sided, |t| >= 1.96). It treats bars as
  independent.

Run with ``python scripts/reproduce_results.py``. ``data/raw/`` is not read or
written.
"""

from __future__ import annotations

import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dashboard import pipeline
from data.generate_realistic import SNAPSHOT_INTERVAL_S, generate_realistic_data
from src.data_loader import load_snapshots_directory
from src.features import HMM_FEATURE_COLS, build_feature_matrix, estimate_vpin_bucket_volume
from src.hmm_model import REGIME_LABELS, RegimeDetector, _compute_durations

SYMBOL = "BTCUSDT"
START, END = "2025-02-01", "2025-02-03"
DATA_SEED = 42
HMM_SEED = 42  # RegimeDetector's default random_state
N_RESTARTS = 10  # what run_pipeline passes to RegimeDetector.fit
TRAIN_FRAC = 0.7
SAMPLE_INTERVAL_US = 1_000_000  # the dashboard's default --sample-interval
FEE_BPS, SLIPPAGE_BPS = 5.5, 0.5
# Feature means printed per regime: column, heading, format
REGIME_COLUMNS = (
    ("spread_bps", "spread bps", ".4f"),
    ("vpin", "VPIN", ".4f"),
    ("kyles_lambda", "lambda", ".3f"),
    ("rvol_60s", "60-bar vol", ".6f"),
    ("ofi_cks_1", "OFI", "+.3f"),
    ("ret_autocorr_1", "lag-1 autocorr", "+.4f"),
)
T_CRITICAL = 1.96  # two-sided 5% level, normal approximation


def run_default_pipeline(data_dir: str) -> dict:
    """Run the dashboard pipeline on the files in *data_dir*."""
    pipeline.DATA_DIR = Path(data_dir)
    result = pipeline.run_pipeline(
        symbol=SYMBOL,
        start=START,
        end=END,
        sample_interval_us=SAMPLE_INTERVAL_US,
        train_frac=TRAIN_FRAC,
        fee_bps=FEE_BPS,
        slippage_bps=SLIPPAGE_BPS,
    )
    return {
        "stats": result["backtest_stats"],
        "states": result["hmm"]["states"],
        "transition_matrix": result["hmm"]["transition_matrix"],
    }


def fit_restart(features: pd.DataFrame, split: int, seed: int) -> dict:
    """Fit one restart on the complete training rows and decode every row causally."""
    complete = pipeline.rows_to_fit(features.iloc[:split], n_states=3)
    detector = RegimeDetector(
        n_states=3, covariance_type="diag", random_state=seed, labels=REGIME_LABELS
    )
    detector.fit(complete, n_restarts=1)
    return {
        "seed": seed,
        "n_rows": len(complete),
        "log_likelihood": detector.diagnostics.log_likelihood,
        "n_iter": detector.diagnostics.n_iter,
        "converged": detector.diagnostics.converged,
        "states": detector.predict_filtered(features.fillna(0.0)),
    }


def segment_figures(stats: dict, n_bars: int, bars_per_year: float) -> dict:
    """Gross, cost and net totals for one segment, plus per-trade gross and its t-stat.

    The pipeline reports net PnL and costs (rounded to four decimals); gross
    is their sum. The t-statistic of the mean per-bar gross PnL is the
    annualized gross Sharpe with the annualization undone.
    """
    gross = stats["total_pnl"] + stats["total_costs"]
    n_trades = stats["n_trades"]
    return {
        "trades": n_trades,
        "gross": gross,
        "costs": stats["total_costs"],
        "net": stats["total_pnl"],
        "gross_bps_per_trade": gross / n_trades * 1e4 if n_trades else 0.0,
        "gross_t": stats["sharpe_ratio_gross"] * np.sqrt(n_bars / bars_per_year),
    }


def significance(t_stat: float) -> str:
    """Say whether a t-statistic can be told apart from zero at the 5% level."""
    if abs(t_stat) >= T_CRITICAL:
        return "distinguishable from zero at 5%"
    return "not distinguishable from zero at 5%"


def print_selection() -> None:
    held_out = f"{1 - TRAIN_FRAC:.0%}"
    print("Parameter sets run: 1 (the repository defaults, no parameter search)")
    print(f"HMM restarts: {N_RESTARTS}, best one chosen on training likelihood only")
    print(
        f"Held out: the last {held_out} of bars, not used by the feature scaler, "
        "the VPIN bucket size, the HMM fit or the restart choice"
    )


def agreement(states: np.ndarray, reference: np.ndarray) -> float:
    """Share of bars on which two label sequences are equal."""
    return float(np.mean(states == reference))


def relabelled_agreement(states: np.ndarray, reference: np.ndarray, n_states: int = 3) -> float:
    """Best agreement over every renaming of the labels in *states*.

    Separates restarts that found the same grouping under other names from
    restarts that found a different grouping.
    """
    return max(
        agreement(np.asarray(names)[states], reference) for names in permutations(range(n_states))
    )


def print_backtest(stats: dict, n_rows: int) -> None:
    split = stats["split_index"]
    segments = (
        ("in-sample", stats["in_sample"], split),
        ("held-out", stats["out_of_sample"], n_rows - split),
    )
    print(f"Backtest (log-return units; {FEE_BPS} bps fee + {SLIPPAGE_BPS} bps slippage per side)")
    print(
        f"{'segment':<10} {'bars':>6} {'trades':>6} {'gross':>8} {'costs':>8} {'net':>8} "
        f"{'gross bps/trade':>15} {'gross t-stat':>12}  5% level"
    )
    for name, segment, n_bars in segments:
        fig = segment_figures(segment, n_bars, stats["bars_per_year"])
        print(
            f"{name:<10} {n_bars:>6} {fig['trades']:>6} {fig['gross']:>+8.4f} "
            f"{fig['costs']:>8.4f} {fig['net']:>+8.4f} "
            f"{fig['gross_bps_per_trade']:>+15.2f} {fig['gross_t']:>+12.2f}  "
            f"{significance(fig['gross_t'])}"
        )


def print_regimes(features: pd.DataFrame, states: np.ndarray, split: int) -> None:
    print("Regime means by segment (filtered states; mean run length in seconds)")
    headings = " ".join(f"{heading:>14}" for _, heading, _ in REGIME_COLUMNS)
    print(f"{'segment':<10} {'regime':<9} {'bars':>6} {'mean run':>9} {headings}")
    for name, rows in (("in-sample", slice(0, split)), ("held-out", slice(split, None))):
        segment, labels = features.iloc[rows], states[rows]
        runs = _compute_durations(labels, len(REGIME_LABELS))
        for state, label in REGIME_LABELS.items():
            chosen = segment[labels == state]
            line = f"{name:<10} {label:<9} {len(chosen):>6}"
            if len(chosen):
                run_seconds = runs[state]["mean"] * SNAPSHOT_INTERVAL_S
                means = " ".join(
                    f"{format(chosen[column].mean(), spec):>14}"
                    for column, _, spec in REGIME_COLUMNS
                )
                line += f" {run_seconds:>9.0f} {means}"
            print(line)


def print_spreads(snapshots: pd.DataFrame, states: np.ndarray, split: int) -> None:
    """Print the two parts of the spread in basis points: the price and the dollar spread."""
    bid, ask = snapshots["bid_price_1"], snapshots["ask_price_1"]
    quotes = pd.DataFrame({"mid": (bid + ask) / 2, "spread": ask - bid})
    print("Price level and spread in dollars by segment")
    print(f"{'segment':<10} {'regime':<9} {'mean mid':>9} {'mean spread':>12} {'std error':>10}")
    for name, rows in (("in-sample", slice(0, split)), ("held-out", slice(split, None))):
        for state, label in REGIME_LABELS.items():
            chosen = quotes.iloc[rows][states[rows] == state]
            if len(chosen):
                print(
                    f"{name:<10} {label:<9} {chosen['mid'].mean():>9.0f} "
                    f"{chosen['spread'].mean():>12.4f} {chosen['spread'].sem():>10.4f}"
                )


def print_transition_matrix(matrix: np.ndarray) -> None:
    print("Transition matrix per bar (rows: from, columns: to)")
    print(f"{'':<9}" + "".join(f"{label:>10}" for label in REGIME_LABELS.values()))
    for label, row in zip(REGIME_LABELS.values(), matrix, strict=True):
        print(f"{label:<9}" + "".join(f"{value:>10.5f}" for value in row))


def print_restarts(fits: list[dict], pipeline_states: np.ndarray, split: int) -> None:
    best = max(fits, key=lambda fit: fit["log_likelihood"])
    print("Restarts (train-segment fit; labels compared with the best restart)")
    print(f"Fitted on the {best['n_rows']} of {split} training bars that have every feature")
    print(
        f"{'seed':>4} {'log-likelihood':>15} {'iterations':>10} {'converged':>9} "
        f"{'same, train':>11} {'same, held-out':>14} "
        f"{'relabelled, all':>15}"
    )
    for fit in fits:
        train = agreement(fit["states"][:split], best["states"][:split])
        held_out = agreement(fit["states"][split:], best["states"][split:])
        print(
            f"{fit['seed']:>4} {fit['log_likelihood']:>15.2f} {fit['n_iter']:>10} "
            f"{fit['converged']!s:>9} {train:>11.2%} {held_out:>14.2%} "
            f"{relabelled_agreement(fit['states'], best['states']):>15.2%}"
        )
    print(
        f"Best restart (seed {best['seed']}) vs pipeline states: "
        f"{agreement(best['states'], pipeline_states):.2%} equal"
    )


def main() -> None:
    # Inherited by the spawned workers, which import NumPy after this point.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"

    with tempfile.TemporaryDirectory() as data_dir:
        generate_realistic_data(SYMBOL, START, output_dir=Path(data_dir), seed=DATA_SEED)
        workers = min(4, os.cpu_count() or 1)
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            pipeline_run = pool.submit(run_default_pipeline, data_dir)

            snapshots = load_snapshots_directory(
                data_dir, symbol=SYMBOL, sample_interval_us=SAMPLE_INTERVAL_US
            )
            split = int(len(snapshots) * TRAIN_FRAC)
            features = build_feature_matrix(
                snapshots,
                standardize=False,
                vpin_bucket_volume=estimate_vpin_bucket_volume(snapshots.iloc[:split]),
                fill_warmup=False,
            )[HMM_FEATURE_COLS]
            restarts = [
                pool.submit(fit_restart, features, split, HMM_SEED + i) for i in range(N_RESTARTS)
            ]
            fits = [future.result() for future in restarts]
            result = pipeline_run.result()

    print(
        f"Data: data/generate_realistic.py, seed {DATA_SEED}, {START} to {END}, "
        f"{len(snapshots)} snapshots {SNAPSHOT_INTERVAL_S} s apart"
    )
    print_selection()
    print()
    print_backtest(result["stats"], len(snapshots))
    print()
    print_regimes(features, result["states"], split)
    print()
    print_spreads(snapshots, result["states"], split)
    print()
    print_transition_matrix(result["transition_matrix"])
    print()
    print_restarts(fits, result["states"], split)


if __name__ == "__main__":
    main()
