import os

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from data_prep import DEFAULT_SAMPLE_INTERVAL, load_and_process_data
from env import IntradayTradingEnv
from logging_utils import setup_logging
from policy import xLSTMPolicy

DEFAULT_MIN_HOLD_SECONDS = 15
DEFAULT_MIN_GAP_SECONDS = 15

logger = setup_logging()

TARGET_ROLLOUT_STEPS = 8192
MAX_VEC_ENVS = 4
MIN_STEPS_PER_ENV = 256

def train_model(ebx_path, eby_path, sample_interval=None):
    logger.info("Beginning PPO training. EBX path: {}, EBY path: {}", ebx_path, eby_path)

    interval = sample_interval or DEFAULT_SAMPLE_INTERVAL
    logger.info("Loading EBX data at {} sampling", interval)
    ebx_df, features = load_and_process_data(
        ebx_path,
        shuffle_days=True,
        train=True,
        sample_interval=interval,
    )
    logger.info("Feature set contains {} columns", len(features))

    # Env factories
    def make_env(df, seed_offset):
        def _init():
            env = IntradayTradingEnv(
                df,
                features,
                window_size=30,
                min_hold_seconds=DEFAULT_MIN_HOLD_SECONDS,
                min_gap_seconds=DEFAULT_MIN_GAP_SECONDS,
            )
            env.reset(seed=seed_offset)
            return env

        return _init

    max_available_envs = os.cpu_count() or 1
    num_envs = max(1, min(MAX_VEC_ENVS, max_available_envs))
    n_steps = max(MIN_STEPS_PER_ENV, TARGET_ROLLOUT_STEPS // num_envs)
    rollout_batch = n_steps * num_envs
    logger.info(
        "Using {} parallel environments with {} steps each ({} transitions/update) at {} sampling",
        num_envs,
        n_steps,
        rollout_batch,
        interval,
    )

    env_fns = [make_env(ebx_df, seed_offset=i) for i in range(num_envs)]
    if num_envs == 1:
        train_env = DummyVecEnv(env_fns)
    else:
        train_env = SubprocVecEnv(env_fns)
    logger.info("Initializing PPO model...")
    model = PPO(
        xLSTMPolicy,
        train_env,
        verbose=1,
        batch_size=256,
        n_steps=n_steps,
        learning_rate=3e-4,
        device="cuda",
    )
    logger.info("Training on EBX dataset for {:,} timesteps", 2_500_000)
    model.learn(total_timesteps=2_500_000)  # Adjust based on compute
    
    # Fine-tune on EBY for robustness
    # eby_env = DummyVecEnv([make_env(eby_df)])
    # model.set_env(eby_env)
    # logger.info("Fine-tuning on EBY dataset for {:,} timesteps", 50_000)
    # model.learn(total_timesteps=50_000)
    
    model.save("xlstm_ppo_model_2mil_15s.zip")
    logger.success("Training complete. Model saved to xlstm_ppo_model.zip")
    return model, features

# Example: model, features = train_model('path/to/EBX', 'path/to/EBY')
