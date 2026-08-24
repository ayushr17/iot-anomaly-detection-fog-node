from __future__ import annotations

import argparse
from pathlib import Path

import joblib
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURE_COLUMNS, feature_matrix, load_transmissions


def train(input_path: str, model_path: str, contamination: float) -> None:
    transmissions = load_transmissions(input_path)
    featured = transmissions.copy()

    models = {}
    trained_rows = 0

    for device_id, device_data in featured.groupby("device_id"):
        x_train = feature_matrix(device_data)
        model = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "isolation_forest",
                    IsolationForest(
                        n_estimators=150,
                        contamination=contamination,
                        random_state=42,
                    ),
                ),
            ]
        )
        model.fit(x_train)
        models[device_id] = model
        trained_rows += len(x_train)

    global_x_train = feature_matrix(featured)
    global_model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "isolation_forest",
                IsolationForest(
                    n_estimators=150,
                    contamination=contamination,
                    random_state=42,
                ),
            ),
        ]
    )
    global_model.fit(global_x_train)

    model_bundle = {
        "mode": "device_wise_isolation_forest",
        "feature_columns": FEATURE_COLUMNS,
        "device_models": models,
        "global_model": global_model,
    }

    output_path = Path(model_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_bundle, output_path)

    print(f"Trained {len(models)} device-wise Isolation Forest models")
    print(f"Trained using {trained_rows} normal transmissions")
    print(f"Saved model to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="CSV file containing normal logs")
    parser.add_argument("--model", required=True, help="Path to save the trained model")
    parser.add_argument(
        "--contamination",
        type=float,
        default=0.03,
        help="Expected anomaly ratio. Use a small value for mostly normal training data.",
    )
    args = parser.parse_args()

    train(args.input, args.model, args.contamination)


if __name__ == "__main__":
    main()
