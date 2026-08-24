from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np

from features import add_behavior_features, feature_matrix, load_transmissions
from generate_sample_data import DEVICE_PROFILES


PROFILE_BASELINES = {
    profile.device_id: profile
    for profile in DEVICE_PROFILES
}


def count_feature_violations(row) -> tuple[int, str]:
    profile = PROFILE_BASELINES.get(row["device_id"])
    if profile is None:
        return 0, ""

    violations = []
    total_min = profile.chunks_range[0] * profile.avg_chunk_range[0]
    total_max = profile.chunks_range[1] * profile.avg_chunk_range[1]

    if row["time_interval"] < profile.interval_range[0]:
        violations.append("fast_interval")
    elif row["time_interval"] > profile.interval_range[1]:
        violations.append("slow_interval")

    if row["num_chunks"] < profile.chunks_range[0]:
        violations.append("few_chunks")
    elif row["num_chunks"] > profile.chunks_range[1]:
        violations.append("many_chunks")

    if row["total_data_size"] < total_min:
        violations.append("small_total_size")
    elif row["total_data_size"] > total_max:
        violations.append("large_total_size")

    if row["avg_chunk_size"] < profile.avg_chunk_range[0]:
        violations.append("small_avg_chunk")
    elif row["avg_chunk_size"] > profile.avg_chunk_range[1]:
        violations.append("large_avg_chunk")

    return len(violations), "|".join(violations)


def choose_action(is_suspicious: bool, anomaly_score: float, violation_count: int) -> str:
    if not is_suspicious:
        return "allow"
    if anomaly_score < -0.12 or violation_count >= 3:
        return "block"
    return "inspect"


def detect(input_path: str, model_path: str, output_path: str) -> None:
    model_bundle = joblib.load(model_path)
    transmissions = load_transmissions(input_path)

    featured = add_behavior_features(transmissions)
    x_detect = feature_matrix(transmissions)

    raw_predictions = np.empty(len(featured), dtype=int)
    anomaly_scores = np.empty(len(featured), dtype=float)
    model_used = []

    if isinstance(model_bundle, dict) and model_bundle.get("device_models"):
        device_models = model_bundle["device_models"]
        global_model = model_bundle["global_model"]

        for device_id, row_indexes in featured.groupby("device_id").groups.items():
            model = device_models.get(device_id, global_model)
            row_positions = featured.index.get_indexer(row_indexes)
            device_features = x_detect.iloc[row_positions]
            raw_predictions[row_positions] = model.predict(device_features)
            anomaly_scores[row_positions] = model.decision_function(device_features)
            model_used.extend(
                (position, "device_profile" if device_id in device_models else "global")
                for position in row_positions
            )
    else:
        raw_predictions = model_bundle.predict(x_detect)
        anomaly_scores = model_bundle.decision_function(x_detect)
        model_used = [(position, "global") for position in range(len(featured))]

    model_used_by_position = {position: name for position, name in model_used}

    violation_results = [count_feature_violations(row) for _, row in featured.iterrows()]
    violation_counts = [result[0] for result in violation_results]
    violation_reasons = [result[1] for result in violation_results]

    is_suspicious = [
        prediction == -1 or violation_count >= 2
        for prediction, violation_count in zip(raw_predictions, violation_counts)
    ]

    featured["prediction"] = [
        "suspicious" if suspicious else "safe" for suspicious in is_suspicious
    ]
    featured["anomaly_score"] = anomaly_scores
    featured["violation_count"] = violation_counts
    featured["feature_violations"] = violation_reasons
    featured["decision_source"] = [
        "ml_and_baseline"
        if prediction == -1 and violation_count >= 2
        else "ml_model"
        if prediction == -1
        else "baseline_rules"
        if violation_count >= 2
        else "normal_profile"
        for prediction, violation_count in zip(raw_predictions, violation_counts)
    ]
    featured["model_used"] = [
        model_used_by_position[position] for position in range(len(featured))
    ]
    featured["action"] = [
        choose_action(suspicious, score, violation_count)
        for suspicious, score, violation_count in zip(
            is_suspicious, anomaly_scores, violation_counts
        )
    ]

    result_path = Path(output_path)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    featured.to_csv(result_path, index=False)

    suspicious_count = int((featured["prediction"] == "suspicious").sum())
    print(f"Checked {len(featured)} transmissions")
    print(f"Suspicious transmissions: {suspicious_count}")
    print(f"Saved results to {result_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="CSV file containing new logs")
    parser.add_argument("--model", required=True, help="Path to trained model")
    parser.add_argument("--output", required=True, help="Path to save detection results")
    args = parser.parse_args()

    detect(args.input, args.model, args.output)


if __name__ == "__main__":
    main()
