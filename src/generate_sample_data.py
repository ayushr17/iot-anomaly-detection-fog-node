from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from random import Random

import pandas as pd


DATA_DIR = Path("data")


@dataclass(frozen=True)
class DeviceProfile:
    device_id: str
    device_type: str
    interval_range: tuple[int, int]
    chunks_range: tuple[int, int]
    avg_chunk_range: tuple[int, int]


DEVICE_PROFILES = [
    DeviceProfile("temp_01", "temperature_sensor", (25, 40), (3, 6), (180, 260)),
    DeviceProfile("temp_02", "temperature_sensor", (25, 45), (3, 6), (170, 255)),
    DeviceProfile("meter_01", "smart_meter", (45, 75), (5, 9), (220, 340)),
    DeviceProfile("meter_02", "smart_meter", (50, 80), (5, 10), (210, 360)),
    DeviceProfile("camera_01", "security_camera", (8, 15), (12, 20), (850, 1300)),
    DeviceProfile("camera_02", "security_camera", (10, 18), (10, 18), (780, 1250)),
    DeviceProfile("health_01", "health_monitor", (5, 10), (2, 4), (90, 180)),
    DeviceProfile("health_02", "health_monitor", (6, 12), (2, 5), (100, 190)),
    DeviceProfile("industrial_01", "industrial_sensor", (15, 25), (6, 12), (350, 620)),
    DeviceProfile("industrial_02", "industrial_sensor", (18, 30), (7, 13), (320, 600)),
]


def random_int(random: Random, value_range: tuple[int, int]) -> int:
    return random.randint(value_range[0], value_range[1])


def create_row(
    timestamp: datetime,
    profile: DeviceProfile,
    num_chunks: int,
    avg_chunk_size: int,
    label: str,
) -> dict[str, object]:
    return {
        "timestamp": timestamp.isoformat(),
        "device_id": profile.device_id,
        "device_type": profile.device_type,
        "num_chunks": num_chunks,
        "total_data_size": max(1, num_chunks * avg_chunk_size),
        "label": label,
    }


def build_normal_data(seed: int = 7, samples_per_device: int = 260) -> pd.DataFrame:
    random = Random(seed)
    rows = []
    start_time = datetime(2026, 1, 1, 9, 0, 0)

    for profile in DEVICE_PROFILES:
        timestamp = start_time

        for _ in range(samples_per_device):
            interval = random_int(random, profile.interval_range)
            timestamp += timedelta(seconds=interval)

            num_chunks = random_int(random, profile.chunks_range)
            avg_chunk_size = random_int(random, profile.avg_chunk_range)
            jitter = random.randint(-15, 15)

            rows.append(
                create_row(
                    timestamp=timestamp,
                    profile=profile,
                    num_chunks=num_chunks,
                    avg_chunk_size=max(1, avg_chunk_size + jitter),
                    label="normal",
                )
            )

    return pd.DataFrame(rows)


def anomaly_cases(
    profile: DeviceProfile,
    last_timestamp: datetime,
    random: Random,
) -> list[dict[str, object]]:
    normal_chunks = random_int(random, profile.chunks_range)
    normal_avg = random_int(random, profile.avg_chunk_range)
    normal_interval = random_int(random, profile.interval_range)

    return [
        create_row(
            last_timestamp + timedelta(seconds=max(1, profile.interval_range[0] // 5)),
            profile,
            num_chunks=normal_chunks,
            avg_chunk_size=normal_avg,
            label="anomaly_fast_interval_only",
        ),
        create_row(
            last_timestamp + timedelta(seconds=normal_interval),
            profile,
            num_chunks=profile.chunks_range[1] + random.randint(8, 18),
            avg_chunk_size=normal_avg,
            label="anomaly_chunk_flood_only",
        ),
        create_row(
            last_timestamp + timedelta(seconds=normal_interval),
            profile,
            num_chunks=normal_chunks,
            avg_chunk_size=profile.avg_chunk_range[1] + random.randint(700, 1600),
            label="anomaly_large_payload_only",
        ),
        create_row(
            last_timestamp + timedelta(seconds=normal_interval),
            profile,
            num_chunks=max(1, profile.chunks_range[0] - random.randint(2, 5)),
            avg_chunk_size=max(10, profile.avg_chunk_range[0] // 3),
            label="anomaly_tiny_payload_only",
        ),
        create_row(
            last_timestamp + timedelta(seconds=max(1, profile.interval_range[0] // 6)),
            profile,
            num_chunks=profile.chunks_range[1] + random.randint(10, 25),
            avg_chunk_size=profile.avg_chunk_range[1] + random.randint(900, 2200),
            label="anomaly_fast_large_chunk_flood",
        ),
        create_row(
            last_timestamp + timedelta(seconds=profile.interval_range[1] * 5),
            profile,
            num_chunks=normal_chunks,
            avg_chunk_size=normal_avg,
            label="anomaly_silent_then_resume",
        ),
    ]


def build_test_data(normal_data: pd.DataFrame, seed: int = 21) -> pd.DataFrame:
    random = Random(seed)
    normal_sample = normal_data.groupby("device_id").tail(20).copy()
    anomaly_rows = []

    for profile in DEVICE_PROFILES:
        device_rows = normal_data[normal_data["device_id"] == profile.device_id]
        last_timestamp = pd.to_datetime(device_rows["timestamp"].iloc[-1])
        anomaly_rows.extend(anomaly_cases(profile, last_timestamp, random))

    return (
        pd.concat([normal_sample, pd.DataFrame(anomaly_rows)], ignore_index=True)
        .sort_values(["device_id", "timestamp"])
        .reset_index(drop=True)
    )


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    normal_data = build_normal_data()
    test_data = build_test_data(normal_data)

    normal_data.to_csv(DATA_DIR / "normal_transmissions.csv", index=False)
    test_data.to_csv(DATA_DIR / "test_transmissions.csv", index=False)

    print("Created data/normal_transmissions.csv")
    print(f"Normal rows: {len(normal_data)}")
    print("Created data/test_transmissions.csv")
    print(f"Test rows: {len(test_data)}")
    print("Device profiles:")
    for profile in DEVICE_PROFILES:
        print(
            f"- {profile.device_id} ({profile.device_type}): "
            f"interval={profile.interval_range}s, "
            f"chunks={profile.chunks_range}, "
            f"avg_chunk={profile.avg_chunk_range} bytes"
        )


if __name__ == "__main__":
    main()
