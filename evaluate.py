import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from data_prep import load_and_process_data
from env import IntradayTradingEnv
from logging_utils import setup_logging

logger = setup_logging()

MIN_HOLD_SECONDS = 15
MIN_GAP_SECONDS = 5

def evaluate_strategy(trades_df, initial_balance=1000000, transaction_cost=0.0, risk_free_rate=0.0):
    """
    Mock evaluation function for strategy metrics (proxy for provided one).
    Computes: Annualized Return, Max Drawdown, Sharpe, Calmar.
    Assumes trades_df has 'Time', 'action', 'price', 'position', 'balance'.
    Incorporates costs if not already in env (adjustable).
    """
    if trades_df.empty:
        logger.warning("Trade history is empty. Returning zeroed metrics.")
        return {
            'Annualized Return': 0.0,
            'Max Drawdown': 0.0,
            'Sharpe Ratio': 0.0,
            'Calmar Ratio': 0.0
        }
    
    # Ensure datetime and sort
    trades_df['Time'] = pd.to_datetime(trades_df['Time'])
    trades_df = trades_df.sort_values('Time').copy()
    
    # Check intraday flat: Group by day, ensure last position per day == 0
    trades_df['day'] = trades_df['Time'].dt.date
    daily_ends = trades_df.groupby('day')['position'].last()
    if not all(daily_ends == 0):
        logger.error("Positions are not flat at end of day for {} days", sum(daily_ends != 0))
        raise ValueError("Violation: Positions not flat at day-end.")
    
    # Daily balances: Last balance per day
    daily_balances = trades_df.groupby('day')['balance'].last()
    daily_returns = daily_balances.pct_change().dropna()

    if daily_returns.empty:
        logger.warning(
            "Only intraday data available; falling back to intraday metrics for evaluation."
        )
        balances = trades_df['balance']
        intraday_returns = balances.pct_change().dropna()
        total_return = (balances.iloc[-1] / initial_balance) - 1

        # Approximate elapsed trading days based on timestamp span (default to 1/252 day)
        elapsed_seconds = max(
            (trades_df['Time'].iloc[-1] - trades_df['Time'].iloc[0]).total_seconds(),
            1.0,
        )
        trading_seconds_per_day = 23400  # ~6.5 trading hours
        equivalent_days = max(elapsed_seconds / trading_seconds_per_day, 1 / 252)

        annualized_return = (1 + total_return) ** (252 / equivalent_days) - 1

        peak = balances.cummax()
        drawdown = (balances - peak) / peak
        max_drawdown = drawdown.min() * -1 if not drawdown.empty else 0.0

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
        # Annualized Return
        total_return = (daily_balances.iloc[-1] / initial_balance) - 1
        num_days = len(daily_balances)
        annualized_return = (1 + total_return) ** (252 / num_days) - 1

        # Max Drawdown
        peak = daily_balances.cummax()
        drawdown = (daily_balances - peak) / peak
        max_drawdown = drawdown.min() * -1  # Positive value

        # Sharpe Ratio based on total return
        returns_std = daily_returns.std()
        periods = len(daily_returns)
        if returns_std != 0 and periods > 0:
            total_vol = returns_std * np.sqrt(periods)
            rf_total = risk_free_rate * (num_days / 252)
            sharpe = (total_return - rf_total) / total_vol
        else:
            sharpe = 0.0

        # Calmar Ratio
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

def backtest_and_evaluate(model, test_path, features, evaluate_strategy_func=evaluate_strategy):
    logger.info("Starting backtest on {}", test_path)
    test_df, _ = load_and_process_data(test_path, shuffle_days=False)  # No shuffle for eval
    test_df = test_df.iloc[-460000:]
    env = IntradayTradingEnv(
        test_df,
        features,
        min_hold_seconds=MIN_HOLD_SECONDS,
        min_gap_seconds=MIN_GAP_SECONDS,
    )
    
    obs, _ = env.reset()
    trades = []
    terminated = False
    truncated = False
    time_col = 'Time' if 'Time' in test_df.columns else 'Time'
    price_col = 'Price' if 'Price' in test_df.columns else 'Price'

    total_steps = max(len(test_df) - getattr(env, "window_size", 0), 0)
    progress = tqdm(total=total_steps, desc="Backtesting", unit="step")
    while not (terminated or truncated):
        step_idx = min(env.current_step, len(test_df) - 1)
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        progress.update(1)
        trades.append({
            'Time': test_df.iloc[step_idx][time_col] if len(test_df) > 0 else None,
            'action': action[0],
            'price': test_df.iloc[step_idx][price_col] if len(test_df) > 0 else None,
            'position': info['position'],
            'balance': info['balance']
        })
    progress.close()
    
    trades_df = pd.DataFrame(trades)
    
    # Competition metrics (using the func)
    comp_metrics = evaluate_strategy_func(trades_df)
    logger.info("Competition metrics computed: {}", comp_metrics)
    
    # Paper metrics (as before)
    final_balance = trades_df['balance'].iloc[-1]
    cr = (final_balance - 1000000) / 1000000
    mer = trades_df['balance'].max() / 1000000 - 1
    mpb = (trades_df['balance'].max() - trades_df['balance'].min()) / trades_df['balance'].max()
    num_trades = len(trades_df[trades_df['action'] != 0])
    appt = (final_balance - 1000000) / num_trades if num_trades > 0 else 0
    returns = trades_df['balance'].pct_change().dropna()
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
