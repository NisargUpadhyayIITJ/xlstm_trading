import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from data_prep import (
    DEFAULT_SAMPLE_INTERVAL,
    load_and_process_data,
)
from env import IntradayTradingEnv
from logging_utils import setup_logging

logger = setup_logging()

MIN_HOLD_SECONDS = 15
MIN_GAP_SECONDS = 15
DEFAULT_INITIAL_BALANCE = 1_000_000

def evaluate_strategy(trades_df, initial_balance=DEFAULT_INITIAL_BALANCE, transaction_cost=0.0, risk_free_rate=0.0):
    """
    Optimized evaluation function with vectorized operations.
    """
    if trades_df.empty:
        logger.warning("Trade history is empty. Returning zeroed metrics.")
        return {
            'Annualized Return': 0.0,
            'Max Drawdown': 0.0,
            'Sharpe Ratio': 0.0,
            'Calmar Ratio': 0.0
        }
    
    # Convert to datetime only if not already
    if not pd.api.types.is_datetime64_any_dtype(trades_df['Time']):
        trades_df['Time'] = pd.to_datetime(trades_df['Time'])
    
    # Sort once (use inplace for memory efficiency if df is not reused)
    trades_df = trades_df.sort_values('Time')
    
    # Vectorized day extraction
    trades_df['day'] = trades_df['Time'].dt.date
    
    # Check intraday flat constraint
    daily_ends = trades_df.groupby('day', sort=False)['position'].last()
    if not (daily_ends == 0).all():
        logger.error("Positions are not flat at end of day for {} days", (~(daily_ends == 0)).sum())
        raise ValueError("Violation: Positions not flat at day-end.")
    
    balances = trades_df['balance'].values
    trades_df['adjusted_balance'] = balances
    daily_balances = trades_df.groupby('day', sort=False)['adjusted_balance'].last()
    
    # Calculate returns
    daily_returns = daily_balances.pct_change().dropna()

    if daily_returns.empty:
        logger.warning("Only intraday data available; falling back to intraday metrics.")
        
        # Intraday calculations (vectorized)
        intraday_returns = pd.Series(balances).pct_change().dropna()
        total_return = (balances[-1] / initial_balance) - 1

        elapsed_seconds = max(
            (trades_df['Time'].iloc[-1] - trades_df['Time'].iloc[0]).total_seconds(),
            1.0,
        )
        trading_seconds_per_day = 23400
        equivalent_days = max(elapsed_seconds / trading_seconds_per_day, 1 / 252)

        annualized_return = (1 + total_return) ** (252 / equivalent_days) - 1

        # Vectorized drawdown calculation
        peak = np.maximum.accumulate(balances)
        drawdown = (balances - peak) / peak
        max_drawdown = -drawdown.min() if len(drawdown) > 0 else 0.0

        returns_std = intraday_returns.std()
        periods = len(intraday_returns)
        if returns_std != 0 and periods > 0:
            total_vol = returns_std * np.sqrt(periods)
            rf_total = risk_free_rate * (equivalent_days / 252)
            sharpe = (total_return - rf_total) / total_vol
        else:
            sharpe = 0.0

        calmar = annualized_return / max_drawdown if max_drawdown != 0 else 0.0
    else:
        # Daily metrics (vectorized)
        total_return = (daily_balances.iloc[-1] / initial_balance) - 1
        num_days = len(daily_balances)
        annualized_return = (1 + total_return) ** (252 / num_days) - 1

        # Vectorized drawdown
        peak = daily_balances.cummax()
        drawdown = (daily_balances - peak) / peak
        max_drawdown = -drawdown.min()

        # Sharpe calculation based on total returns
        returns_std = daily_returns.std()
        periods = len(daily_returns)
        if returns_std != 0 and periods > 0:
            total_vol = returns_std * np.sqrt(periods)
            rf_total = risk_free_rate * (num_days / 252)
            sharpe = (total_return - rf_total) / total_vol
        else:
            sharpe = 0.0

        calmar = annualized_return / max_drawdown if max_drawdown != 0 else 0.0
    
    metrics = {
        'Annualized Return': annualized_return,
        'Max Drawdown': max_drawdown,
        'Sharpe Ratio': sharpe,
        'Calmar Ratio': calmar
    }
    logger.info(
        "Evaluation metrics -> Annualized Return: {0:.4f}, Max Drawdown: {1:.4f}, Sharpe: {2:.4f}, Calmar: {3:.4f}",
        metrics['Annualized Return'],
        metrics['Max Drawdown'],
        metrics['Sharpe Ratio'],
        metrics['Calmar Ratio'],
    )
    return metrics

def _backtest_on_dataframe(
    model,
    test_df,
    features,
    *,
    evaluate_strategy_func=evaluate_strategy,
    show_progress=True,
    label=None,
):
    suffix = f" ({label})" if label else ""
    logger.info(
        "Running backtest{} on dataframe with {:,} rows (window truncation applied)",
        suffix,
        len(test_df),
    )
    # test_df = test_df.iloc[-460000:].reset_index(drop=True)

    # Pre-extract columns as numpy arrays for faster access
    time_col = 'Time' if 'Time' in test_df.columns else 'Time'
    price_col = 'Price' if 'Price' in test_df.columns else 'Price'
    times = test_df[time_col].values
    prices = test_df[price_col].values
    
    env = IntradayTradingEnv(
        test_df,
        features,
        min_hold_seconds=MIN_HOLD_SECONDS,
        min_gap_seconds=MIN_GAP_SECONDS,
    )
    obs, reset_info = env.reset()
    initial_balance = reset_info.get('balance', DEFAULT_INITIAL_BALANCE)
    
    # Pre-allocate arrays for better performance
    total_steps = max(len(test_df) - getattr(env, "window_size", 0), 0)
    trades_data = {
        'Time': np.empty(total_steps, dtype='object'),
        'action': np.empty(total_steps, dtype=np.float32),
        'price': np.empty(total_steps, dtype=np.float32),
        'position': np.empty(total_steps, dtype=np.float32),
        'balance': np.empty(total_steps, dtype=np.float32)
    }
    
    terminated = False
    truncated = False
    step_count = 0
    
    # Optional progress bar (can be disabled for max speed)
    progress = tqdm(total=total_steps, desc="Backtesting", unit="step", disable=not show_progress)
    
    while not (terminated or truncated):
        step_idx = min(env.current_step, len(test_df) - 1)
        
        # Model prediction
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Store data directly in pre-allocated arrays
        trades_data['Time'][step_count] = times[step_idx] if step_idx < len(times) else None
        trades_data['action'][step_count] = action[0]
        trades_data['price'][step_count] = prices[step_idx] if step_idx < len(prices) else np.nan
        trades_data['position'][step_count] = info['position']
        trades_data['balance'][step_count] = info['balance']
        
        step_count += 1
        progress.update(1)
    
    progress.close()
    
    # Trim arrays to actual size and create DataFrame once
    for key in trades_data:
        trades_data[key] = trades_data[key][:step_count]
    
    trades_df = pd.DataFrame(trades_data)
    
    # Competition metrics
    comp_metrics = evaluate_strategy_func(trades_df, initial_balance=initial_balance)
    logger.info("Competition metrics computed: {}", comp_metrics)
    
    # Paper metrics (vectorized calculations)
    balance_values = trades_df['balance'].values
    final_balance = balance_values[-1]
    
    cr = (final_balance - initial_balance) / initial_balance
    mer = balance_values.max() / initial_balance - 1
    mpb = (balance_values.max() - balance_values.min()) / balance_values.max()
    
    num_trades = (trades_df['action'].values != 0).sum()
    appt = (final_balance - initial_balance) / num_trades if num_trades > 0 else 0
    
    # Vectorized returns calculation
    returns = pd.Series(balance_values).pct_change().dropna()
    returns_std = returns.std()
    periods = len(returns)
    if returns_std != 0 and periods > 0:
        total_vol = returns_std * np.sqrt(periods)
        sr = cr / total_vol
    else:
        sr = 0.0
    
    paper_metrics = {'CR': cr, 'MER': mer, 'MPB': mpb, 'APPT': appt, 'SR': sr}
    logger.info("Paper metrics computed: {}", paper_metrics)
    
    return comp_metrics, paper_metrics, trades_df


def backtest_and_evaluate(
    model,
    test_path,
    features,
    evaluate_strategy_func=evaluate_strategy,
    show_progress=True,
    sample_interval=None,
    test_df=None,
):
    """Optimized backtesting with optional external dataframe input."""

    interval = sample_interval or DEFAULT_SAMPLE_INTERVAL
    if test_df is None:
        logger.info("Starting backtest on {} at {} sampling", test_path, interval)
        test_df, _ = load_and_process_data(
            test_path,
            shuffle_days=False,
            sample_interval=interval,
        )
    else:
        logger.info(
            "Starting backtest on preloaded dataframe for {} at {} sampling",
            test_path,
            interval,
        )

    return _backtest_on_dataframe(
        model,
        test_df,
        features,
        evaluate_strategy_func=evaluate_strategy_func,
        show_progress=show_progress,
        label=interval,
    )


__all__ = [
    "evaluate_strategy",
    "backtest_and_evaluate",
]
