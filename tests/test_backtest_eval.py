"""Utility test to backtest a saved model on the evaluation dataset.

Example:

    python tests/test_backtest_eval.py \
        --model-path xlstm_ppo_model_2mil.zip \
        --eval-data /data/quant14/EBX

Feature lists are sourced directly from `load_and_process_data`, so the
run exactly mirrors the train/eval pipeline. The script enforces
chronological processing and checks for look-ahead violations (e.g.,
non-monotonic timestamps within each day) before invoking the existing
backtester.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stable_baselines3 import PPO

from data_prep import DEFAULT_SAMPLE_INTERVAL, load_and_process_data
from logging_utils import setup_logging
from optim_eval import backtest_and_evaluate, evaluate_strategy


logger = setup_logging()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backtest saved PPO model on eval data")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("xlstm_ppo_model.zip"),
        help="Path to the trained PPO model zip",
    )
    parser.add_argument(
        "--eval-data",
        type=Path,
        default=Path("/data/quant14/EBX"),
        help="Directory containing evaluation parquet files",
    )
    parser.add_argument(
        "--sample-interval",
        default=DEFAULT_SAMPLE_INTERVAL,
        help="Sampling interval to use when loading evaluation data",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=460_000,
        help="Optional cap on number of rows passed to the backtester",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bars during backtest",
    )
    return parser.parse_args()


def _assert_no_lookahead(df):
    """Ensure timestamps are strictly forward within each day."""
    violations = []
    for day_id, group in df.groupby("day", sort=False):
        if not group["Time"].is_monotonic_increasing:
            violations.append(day_id)
    if violations:
        raise AssertionError(
            f"Detected non-monotonic timestamps (look-ahead risk) on days: {violations[:5]}"
        )


def main():
    args = _parse_args()

    if not args.model_path.exists():
        raise FileNotFoundError(f"Model not found at {args.model_path}")
    if not args.eval_data.exists():
        raise FileNotFoundError(f"Evaluation data directory missing: {args.eval_data}")

    logger.info(
        "Loading evaluation data from %s at %s sampling", args.eval_data, args.sample_interval
    )
    eval_df, normalized_features = load_and_process_data(
        str(args.eval_data),
        shuffle_days=False,
        train=False,
        sample_interval=args.sample_interval,
    )
    _assert_no_lookahead(eval_df)

    logger.info("Loading PPO model from %s", args.model_path)
    model = PPO.load(str(args.model_path))

    # Optionally limit rows to keep runtime manageable
    if args.max_rows and len(eval_df) > args.max_rows:
        eval_df = eval_df.iloc[-args.max_rows :].reset_index(drop=True)
        logger.info("Truncated evaluation dataframe to the last %d rows", len(eval_df))

    comp_metrics, paper_metrics, trades = backtest_and_evaluate(
        model,
        str(args.eval_data),
        normalized_features,
        evaluate_strategy_func=evaluate_strategy,
        show_progress=not args.no_progress,
        sample_interval=args.sample_interval,
        test_df=eval_df,
    )

    logger.info("Competition metrics: %s", comp_metrics)
    logger.info("Paper metrics: %s", paper_metrics)
    logger.info("Recorded %d trades", len(trades))


if __name__ == "__main__":
    main()
