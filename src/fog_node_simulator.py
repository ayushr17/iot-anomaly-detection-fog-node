from __future__ import annotations

import argparse
import time

import joblib

from features import add_behavior_features, feature_matrix, load_transmissions


def simulate(input_path: str, model_path: str, delay: float, limit: int | None) -> None:
    model = joblib.load(model_path)
    transmissions = load_transmissions(input_path)
    featured = add_behavior_features(transmissions)
    x_detect = feature_matrix(transmissions)

    raw_predictions = model.predict(x_detect)
    anomaly_scores = model.decision_function(x_detect)

    print("Fog node is listening for IoT transmissions...\n")

    rows_to_show = featured.head(limit) if limit else featured

    for index, (_, row) in enumerate(rows_to_show.iterrows(), start=1):
        prediction = raw_predictions[index - 1]
        anomaly_score = anomaly_scores[index - 1]
        status = "SAFE" if prediction == 1 else "SUSPICIOUS"

        if prediction == 1:
            action = "forward to cloud"
        elif anomaly_score < -0.12:
            action = "block and raise alert"
        else:
            action = "inspect and log"

        print(f"[{index:03d}] IoT Device {row['device_id']} -> Fog Node")
        print(
            "      metadata: "
            f"time_interval={row['time_interval']:.1f}s, "
            f"chunks={int(row['num_chunks'])}, "
            f"total_size={int(row['total_data_size'])} bytes, "
            f"avg_chunk={row['avg_chunk_size']:.1f} bytes"
        )
        print(
            "      fog decision: "
            f"{status} | anomaly_score={anomaly_score:.4f} | action={action}"
        )
        print()

        if delay > 0:
            time.sleep(delay)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="CSV file containing IoT logs")
    parser.add_argument("--model", required=True, help="Path to trained model")
    parser.add_argument(
        "--delay",
        type=float,
        default=0.25,
        help="Seconds to wait between simulated transmissions",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=25,
        help="Number of transmissions to display. Use 0 to show all.",
    )
    args = parser.parse_args()

    simulate(
        input_path=args.input,
        model_path=args.model,
        delay=args.delay,
        limit=args.limit if args.limit > 0 else None,
    )


if __name__ == "__main__":
    main()
