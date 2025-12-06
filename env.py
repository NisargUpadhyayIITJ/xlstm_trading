import gymnasium as gym
import numpy as np
import pandas as pd

from logging_utils import setup_logging

logger = setup_logging()

TCOST_IN_BIPS = 2
BIP_TO_DECIMAL = 0.01 * 0.01  # Convert bips to decimal fraction

class IntradayTradingEnv(gym.Env):
    """
    Custom Gym env for intraday trading (adapted from paper's multi-stock env).
    State: Windowed features + position + normalized balance.
    Action: Continuous [-1,1] position adjustment.
    Reward: PNL - costs - turbulence - drawdown penalty.
    """
    def __init__(
        self,
        df,
        features,
        window_size=30,
        max_position=1.0,
        transaction_cost_bips=TCOST_IN_BIPS,
        turbulence_threshold=1.5,
        drawdown_penalty=0.1,
        min_hold_seconds=15,
        min_gap_seconds=5,
    ):
        self.df = df.reset_index(drop=True)
        self.features = features
        self.window_size = window_size
        self.action_space = gym.spaces.Box(low=-max_position, high=max_position, shape=(1,))
        self._window_flat_len = window_size * len(features)
        obs_dim = self._window_flat_len + 2
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,))
        
        self.current_step = 0
        self.balance = 1000000  # Paper's initial
        self.position = 0.0
        self.entry_price = 0.0
        self.prev_balance = self.balance
        self.max_drawdown = 0.0
        self.transaction_cost_bips = transaction_cost_bips
        self.transaction_cost = transaction_cost_bips * BIP_TO_DECIMAL
        self.turbulence_threshold = turbulence_threshold
        self.drawdown_penalty = drawdown_penalty
        self.min_hold_seconds = min_hold_seconds
        self.min_gap_seconds = min_gap_seconds
        self.last_trade_time = None
        self.last_position_change_time = None

        # Precompute numpy views for faster stepping
        feature_dtype = np.float32
        self._feature_array = self.df[self.features].to_numpy(dtype=feature_dtype, copy=True)
        self._price_array = self.df['Price'].to_numpy(dtype=feature_dtype, copy=True)
        self._time_array = self.df['Time'].to_numpy(dtype='datetime64[ns]')
        self._time_ns = self._time_array.view('int64')
        self._turbulence_array = (
            self.df['VB_mean'].to_numpy(dtype=feature_dtype, copy=True)
            if 'VB_mean' in self.df.columns
            else None
        )
        self._obs_buffer = np.zeros(obs_dim, dtype=feature_dtype)

    def reset(self, *, seed=None, options=None):
        """
        Reset environment state and return initial observation + info.
        """
        super().reset(seed=seed)
        self.current_step = self.window_size
        self.balance = 1000000
        self.position = 0.0
        self.entry_price = 0.0
        self.prev_balance = self.balance
        self.max_drawdown = 0.0
        self.last_trade_time = None
        self.last_position_change_time = None
        info = {'balance': self.balance, 'position': self.position}
        logger.debug("Environment reset with window size {}", self.window_size)
        return self._get_obs(), info

    def step(self, action):
        action = action[0]
        terminated = self.current_step >= len(self.df) - 1
        truncated = False
        reward = 0.0
        price = self._price_array[self.current_step]
        current_time_ns = self._time_ns[self.current_step]
        current_timestamp = pd.Timestamp(current_time_ns)

        clipped_action = np.clip(action, -1.0, 1.0)
        constraint_hit = False
        if not terminated:
            clipped_action, constraint_hit = self._apply_time_constraints(clipped_action, current_time_ns)
            if constraint_hit:
                logger.debug(
                    "Trade blocked by timing constraints at {}. Holding position {}",
                    current_timestamp,
                    self.position,
                )

        # Turbulence check (adapt from paper, use VB_mean as proxy)
        if self._turbulence_array is not None:
            turbulence = self._turbulence_array[self.current_step]
        else:
            turbulence = 0.0
        if turbulence > self.turbulence_threshold:
            reward = -200  # Strong penalty (paper's -1, amplified for intraday)
        else:
            # Adjust position
            delta_pos = clipped_action - self.position
            cost = abs(delta_pos) * price * self.transaction_cost
            pnl = (price - self.entry_price) * self.position if self.position != 0 else 0.0
            self.balance += pnl - cost
            prev_position = self.position
            self.position = clipped_action
            self.entry_price = price if self.position != 0 else 0.0
            trade_executed = abs(delta_pos) > 1e-6
            if trade_executed:
                self.last_trade_time = current_time_ns
                if abs(self.position) > 1e-6:
                    if abs(prev_position) < 1e-6 or np.sign(prev_position) != np.sign(self.position):
                        self.last_position_change_time = current_time_ns
                else:
                    self.last_position_change_time = None
            
            # Drawdown penalty for Calmar
            current_drawdown = (self.prev_balance - self.balance) / self.prev_balance if self.prev_balance > 0 else 0
            self.max_drawdown = max(self.max_drawdown, current_drawdown)
            reward = (self.balance - self.prev_balance) - cost - self.drawdown_penalty * self.max_drawdown
            self.prev_balance = self.balance
        
        if terminated and self.position != 0:
            # Force flat
            final_pnl = (price - self.entry_price) * self.position
            self.balance += final_pnl
            reward += final_pnl - abs(self.position) * price * self.transaction_cost
            self.position = 0.0
            self.last_trade_time = current_time_ns
            self.last_position_change_time = None
        
        self.current_step += 1
        obs = self._get_obs()
        info = {'balance': self.balance, 'position': self.position}
        return obs, reward, terminated, truncated, info

    def _get_obs(self):
        window_flat_len = self._window_flat_len
        window_view = self._obs_buffer[:window_flat_len]
        window_view.fill(0.0)

        available = min(self.window_size, self.current_step)
        if available > 0:
            start = self.current_step - available
            window = self._feature_array[start:self.current_step]
            flat_window = window.reshape(-1)
            window_view[-flat_window.size:] = flat_window

        self._obs_buffer[window_flat_len] = self.position
        self._obs_buffer[window_flat_len + 1] = self.balance / 1000000
        return self._obs_buffer.copy()

    def _apply_time_constraints(self, target_action, current_time_ns):
        """Block trades that violate min hold or min gap requirements."""
        epsilon = 1e-6
        adjusted_action = target_action

        if self.position != 0 and self.last_position_change_time is not None:
            elapsed_hold = (current_time_ns - self.last_position_change_time) / 1_000_000_000
            reducing_position = (
                np.sign(adjusted_action) != np.sign(self.position)
                or abs(adjusted_action) + epsilon < abs(self.position)
            )
            if reducing_position and elapsed_hold < self.min_hold_seconds:
                adjusted_action = self.position
                return adjusted_action, True

        if self.last_trade_time is not None:
            elapsed_gap = (current_time_ns - self.last_trade_time) / 1_000_000_000
            if abs(adjusted_action - self.position) > epsilon and elapsed_gap < self.min_gap_seconds:
                adjusted_action = self.position
                return adjusted_action, True

        return adjusted_action, False
