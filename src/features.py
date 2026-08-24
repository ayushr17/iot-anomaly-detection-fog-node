from __future__ import annotations

from pathlib import Path

import pandas as pd


FEATURE_COLUMNS = [
    "time_interval",
    "num_chunks",
    "total_data_size",
    "avg_chunk_size",
]


REQUIRED_COLUMNS = [
    "timestamp",
    "device_id",
    "num_chunks",
    "total_data_size",
]


def load_transmissions(path: str | Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    data = data.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    data["num_chunks"] = pd.to_numeric(data["num_chunks"])
    data["total_data_size"] = pd.to_numeric(data["total_data_size"])
    return data


def add_behavior_features(data: pd.DataFrame) -> pd.DataFrame:
    featured = data.sort_values(["device_id", "timestamp"]).copy()

    featured["time_interval"] = (
        featured.groupby("device_id")["timestamp"].diff().dt.total_seconds()
    )
    featured["time_interval"] = featured.groupby("device_id")["time_interval"].transform(
        lambda values: values.fillna(values.median())
    )
    featured["time_interval"] = featured["time_interval"].fillna(0)

    featured["avg_chunk_size"] = (
        featured["total_data_size"] / featured["num_chunks"].clip(lower=1)
    )

    return featured


def feature_matrix(data: pd.DataFrame) -> pd.DataFrame:
    featured = add_behavior_features(data)
    return featured[FEATURE_COLUMNS]

