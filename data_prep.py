import json
import os
import re
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from logging_utils import setup_logging

logger = setup_logging()

CACHE_ROOT = Path("/data/ML/nisarg/RL/cache")
CACHE_VERSION = 3  # Bumped for look-ahead safe normalization
DEFAULT_SAMPLE_INTERVAL = "15s"

REQUIRED_COLS = ["PB1_T1", "PB2_T1", "PB3_T1", "PB4_T1", "PB5_T1", "PB6_T1", "PB7_T1", "PB8_T1", "PB9_T1", "PB10_T1", "PB11_T1", "PB12_T1", "PB13_T1", "PB14_T1", "PB15_T1", "PB16_T1", "PB17_T1", "PB18_T1", "VB1_T1", "VB2_T1", "VB3_T1", "VB4_T1", "VB5_T1", "VB6_T1", "V1_T1", "V2_T1", "V3_T1", "V4_T1", "PV1_T1", "PV3_B1_T1", "PV3_B2_T1", "PV3_B3_T1", "PV3_B4_T1", "PV3_B5_T1", "PV3_B6_T1", "PV3_B7_T1", "BB1_T1", "BB2_T1", "BB3_T1", "BB4_T1", "BB5_T1", "BB6_T1", "BB7_T1", "BB8_T1", "BB9_T1", "BB10_T1", "BB11_T1", "BB12_T1", "BB13_T1", "BB14_T1", "BB15_T1", 'BB16', 'BB17', 'BB18', 'BB19', 'BB20', 'BB21', 'BB22', 'BB23', 'BB24', 'BB25', 'BB26']


def _get_cache_paths(dataset_path, daily_files, train_flag, sample_interval=None):
    if not daily_files:
        return None, None
    subset_descriptor = "|".join(daily_files) + f"|train={train_flag}|sample={sample_interval}"
    digest = hashlib.md5(subset_descriptor.encode()).hexdigest()[:10]
    dataset_digest = hashlib.md5(str(dataset_path).encode()).hexdigest()[:10]
    cache_key = f"{'train' if train_flag else 'eval'}_v{CACHE_VERSION}_{digest}"
    cache_dir = CACHE_ROOT / dataset_digest
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.warning("Unable to create cache directory {}: {}", cache_dir, exc)
        return None, None
    data_path = cache_dir / f"{cache_key}.parquet"
    meta_path = cache_dir / f"{cache_key}.json"
    return data_path, meta_path


def _load_cached_dataset(data_path, meta_path, expected_files, expected_sample_interval):
    if not (data_path and meta_path and data_path.exists() and meta_path.exists()):
        return None
    try:
        with meta_path.open('r') as fp:
            meta = json.load(fp)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to read cache metadata {}: {}", meta_path, exc)
        return None
    if (meta.get('version') != CACHE_VERSION or 
        meta.get('daily_files') != expected_files or
        meta.get('sample_interval') != expected_sample_interval):
        return None
    try:
        df = pd.read_parquet(data_path)
    except (OSError, ValueError) as exc:
        logger.warning("Failed to read cached parquet {}: {}", data_path, exc)
        return None
    features = meta.get('features') or []
    normalized_features = meta.get('normalized_features') or features
    return df, features, normalized_features


def _write_cache(df, features, normalized_features, data_path, meta_path, daily_files, sample_interval):
    if not (data_path and meta_path):
        return
    try:
        df.to_parquet(data_path, index=False)
        meta_payload = {
            'version': CACHE_VERSION,
            'daily_files': daily_files,
            'features': features,
            'normalized_features': normalized_features,
            'sample_interval': sample_interval,
        }
        with meta_path.open('w') as fp:
            json.dump(meta_payload, fp)
    except OSError as exc:
        logger.warning("Failed to write cache under {}: {}", data_path.parent, exc)


def _shuffle_by_day(df):
    if 'day' not in df.columns:
        return df
    unique_days = df['day'].unique()
    if len(unique_days) <= 1:
        return df
    np.random.shuffle(unique_days)
    order_map = {day: idx for idx, day in enumerate(unique_days)}
    shuffled = df.assign(_day_order=df['day'].map(order_map))
    shuffled = shuffled.sort_values(['_day_order', 'Time']).drop(columns=['_day_order'])
    return shuffled.reset_index(drop=True)


def _sample_data(df, interval):
    """Sample data at specified time intervals per day."""
    if not interval or 'Time' not in df.columns or 'day' not in df.columns:
        return df
    
    sampled_days = []
    for day_num, day_df in df.groupby('day'):
        day_df = day_df.set_index('Time').sort_index()
        resampled = day_df.resample(interval).last().ffill()
        resampled = resampled.reset_index()
        resampled['day'] = day_num
        sampled_days.append(resampled)
    
    result = pd.concat(sampled_days, ignore_index=True)
    logger.info("Sampled from {} to {} rows at {} intervals", len(df), len(result), interval)
    return result


def load_and_process_data(dataset_path, is_ebx=True, shuffle_days=False, train=False, sample_interval=DEFAULT_SAMPLE_INTERVAL):
    """
    Load daily CSVs, derive features, normalize, optionally sample and shuffle days.
    
    Args:
        dataset_path: Path to dataset directory
        is_ebx: Whether this is EBX dataset (unused, kept for compatibility)
        shuffle_days: Whether to shuffle day order
        train: Whether this is training data (affects file selection)
        sample_interval: Time interval for sampling (e.g., '10s', '60s', '5min'), None = no sampling
    
    Returns:
        Tuple of (DataFrame, list of normalized feature names)
    """

    dataset_name = os.path.basename(os.path.normpath(dataset_path)) or dataset_path
    logger.info("Loading dataset '{}' from {} (sample_interval={})", dataset_name, dataset_path, sample_interval)

    daily_files = sorted([f for f in os.listdir(dataset_path) if f.endswith('.parquet')])
    if train:
        daily_files = daily_files[0:60] + daily_files[80:430]
    else:
        daily_files = daily_files[430:510]
    if not daily_files:
        logger.warning("No parquet files found under {}", dataset_path)

    # Check cache with sample_interval in key
    cache_data_path, cache_meta_path = _get_cache_paths(dataset_path, daily_files, train, sample_interval)
    cached = _load_cached_dataset(cache_data_path, cache_meta_path, daily_files, sample_interval)
    if cached is not None:
        df, features, normalized_features = cached
        logger.info("Loaded cached dataset '{}' from {}", dataset_name, cache_data_path)
        if shuffle_days:
            df = _shuffle_by_day(df)
        return df.reset_index(drop=True), normalized_features

    # Extract day numbers
    day_numbers = []
    for f in daily_files:
        match = re.search(r'day(\d+)', f)
        if match:
            day_numbers.append(int(match.group(1)))
        else:
            match = re.search(r'(\d+)', f)
            day_numbers.append(int(match.group(1)) if match else 0)

    # Read files and add day numbers
    days = []
    for f, day_num in tqdm(
        zip(daily_files, day_numbers),
        total=len(daily_files),
        desc=f"Loading {dataset_name}",
        unit="file",
    ):
        day_df = pd.read_parquet(os.path.join(dataset_path, f))
        day_df = day_df[[col for col in day_df.columns if col in REQUIRED_COLS or col in ['Time', 'Price']]]
        day_df['day'] = day_num
        days.append(day_df)

    df = pd.concat(days, ignore_index=True)
    df['Time'] = pd.to_datetime(df['Time'])
    logger.info(
        "Loaded {} rows with {} base features for dataset '{}'",
        len(df),
        len(df.columns),
        dataset_name,
    )

    # Identify feature columns by families
    features = [col for col in df.columns if col not in ['Time', 'Price', 'day']]
    families = {
        'PB': [col for col in features if col.startswith('PB')],
        'VB': [col for col in features if col.startswith('VB')],
        'V': [col for col in features if col.startswith('V')],
        'PV': [col for col in features if col.startswith('PV')],
        'BB': [col for col in features if col.startswith('BB')]
    }
    logger.info("Identified {} candidate features for dataset '{}'", len(features), dataset_name)

    # Derive new features
    for family, cols in families.items():
        short_cols = [col for col in cols if any(t in col for t in ['_T1', '_T2', '_T3'])]
        long_cols = [col for col in cols if any(t in col for t in ['_T10', '_T11', '_T12'])]
        if short_cols and long_cols:
            df[f'{family}_momentum'] = df[short_cols[0]] / df[long_cols[0]]
        
        branch_cols = [col for col in cols if '_B' in col]
        if branch_cols:
            df[f'{family}_mean'] = df[branch_cols].mean(axis=1)
    
    # Normalize per day without look-ahead leakage (expanding stats)
    normalized_features = features + [f for f in df.columns if '_momentum' in f or '_mean' in f]
    num_days = df['day'].nunique()
    if num_days > 0 and normalized_features:
        logger.info("Normalizing {} days for dataset '{}' with expanding statistics", num_days, dataset_name)
        df = df.sort_values(['day', 'Time']).reset_index(drop=True)

        def _normalize_group(group):
            block = group[normalized_features]
            expanding = block.expanding(min_periods=1)
            means = expanding.mean()
            stds = expanding.std(ddof=0).replace(0, 1).fillna(1)
            normalized = (block - means) / stds
            group = group.copy()
            group[normalized_features] = normalized.fillna(0)
            return group

        df = df.groupby('day', group_keys=False).apply(_normalize_group).reset_index(drop=True)

    # Handle NaNs
    df[normalized_features] = df[normalized_features].ffill().fillna(0)
    
    # Apply sampling BEFORE caching
    if sample_interval:
        df = _sample_data(df, sample_interval)
    
    logger.info(
        "Completed preprocessing for dataset '{}' with {} normalized features",
        dataset_name,
        len(normalized_features),
    )

    # Cache with sample_interval included
    _write_cache(df, features, normalized_features, cache_data_path, cache_meta_path, daily_files, sample_interval)

    if shuffle_days:
        logger.info("Shuffling day order for dataset '{}'", dataset_name)
        df = _shuffle_by_day(df)

    return df.reset_index(drop=True), normalized_features
