# Isolation Forest-Based Behavioral Anomaly Detection for Secure IoT Communication in Fog Networks

This project detects suspicious IoT transmissions at the fog layer using an Isolation Forest model.

The model learns normal device communication behavior from metadata such as:

- `time_interval`
- `num_chunks`
- `total_data_size`
- `avg_chunk_size`

When a new transmission looks very different from normal behavior, it is flagged as suspicious.

## Project Flow

```text
IoT Device -> Fog Node -> Feature Extraction -> Isolation Forest -> Decision Engine -> Cloud
```

If the transmission is normal, it is allowed. If it is anomalous, the fog node can log, inspect, block, or raise an alert.

## Setup

Create and activate a virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Install the required packages:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run Demo

Generate normal and mixed test transmission logs:

```powershell
python src/generate_sample_data.py
```

This creates multiple IoT device profiles, including temperature sensors, smart
meters, cameras, health monitors, and industrial sensors. Each device type has
different normal timing, chunk count, and payload behavior.

Train the model using normal behavior:

```powershell
python src/train_model.py --input data/normal_transmissions.csv --model models/isolation_forest.joblib --contamination 0.01
```

Training uses device-wise profiling. Each device gets its own Isolation Forest
model, so a camera is compared with camera behavior and a health monitor is
compared with health-monitor behavior.

Detect suspicious transmissions:

```powershell
python src/detect_transmissions.py --input data/test_transmissions.csv --model models/isolation_forest.joblib --output data/detection_results.csv
```

Show an IoT-to-fog live simulation in the terminal:

```powershell
python src/fog_node_simulator.py --input data/test_transmissions.csv --model models/isolation_forest.joblib --limit 25 --delay 0.25
```

Build a browser-based visual demo:

```powershell
python src/build_visual_demo.py --input data/detection_results.csv --output fog_visual_demo.html
```

Then open `fog_visual_demo.html` in a browser and press **Start**.

## Output Meaning

The result file contains:

- `prediction`: `safe` or `suspicious`
- `anomaly_score`: lower means more abnormal
- `violation_count`: number of feature values outside that device's normal range
- `feature_violations`: which features were outside the normal range
- `decision_source`: whether the decision came from ML, baseline rules, or both
- `model_used`: whether the transmission was checked using a device profile model or fallback global model
- `action`: `allow`, `inspect`, or `block`

Decision source meanings:

- `normal_profile`: the ML score and baseline checks both look normal.
- `ml_model`: Isolation Forest found the combined pattern unusual.
- `baseline_rules`: two or more feature values are outside the device baseline.
- `ml_and_baseline`: both Isolation Forest and baseline checks found a problem.

The simulator prints each transmission as:

```text
IoT Device -> Fog Node -> metadata extraction -> anomaly decision -> action
```

The visual demo shows packets moving through:

```text
IoT Devices -> Fog Node -> Isolation Forest -> Cloud or Alert / Block
```

Packets remain neutral until they reach the Isolation Forest model. After ML scoring,
the demo shows whether the transmission is forwarded to cloud or sent for alert /
inspection, along with the reason for suspicious cases.

Use **Step** for a slow viva demo:

1. IoT chunks move one by one to the fog node.
2. Fog forwards extracted features to the Isolation Forest model.
3. The model decides whether the chunks go to cloud or alert / block.

Use **Previous Step** to move backward through the same phases.

Transmission intervals are scaled to a maximum of 5 seconds in the visual demo so
the chunk timing is visible without waiting for the full original interval.

## Dataset Design

The demo data is generated in `src/generate_sample_data.py`.

It creates multiple device types:

- temperature sensors
- smart meters
- security cameras
- health monitors
- industrial sensors

Each device type has a different normal behavior profile. For example:

```text
temperature sensor: slower interval, fewer chunks, smaller payload
security camera: faster interval, many chunks, larger payload
health monitor: very frequent small transmissions
smart meter: slower periodic readings
```

This matters because a small payload may be normal for a health monitor but
abnormal for a camera. Therefore, the project does not use one common model for
all devices.

## Training Method

Training happens in `src/train_model.py`.

The model is trained using normal transmissions only:

```text
data/normal_transmissions.csv -> feature extraction -> Isolation Forest training
```

The project uses device-wise profiling:

```text
camera_01      -> its own Isolation Forest model
health_01      -> its own Isolation Forest model
meter_01       -> its own Isolation Forest model
industrial_01  -> its own Isolation Forest model
```

This is saved as:

```text
models/isolation_forest.joblib
```

The trained model bundle contains:

```text
mode: device_wise_isolation_forest
device_models: one Isolation Forest per device
global_model: fallback model for unknown devices
```

## Features Used

For every transmission, the fog node calculates:

```text
time_interval    = seconds since the same device last sent data
num_chunks       = number of chunks in the transmission
total_data_size  = total payload size in bytes
avg_chunk_size   = total_data_size / num_chunks
```

These features are extracted in `src/features.py`.

Before going to Isolation Forest, the values are scaled using `StandardScaler`.
This is needed because `total_data_size` can be much larger than `num_chunks`.

## How Isolation Forest Checks A Transmission

During detection, each row goes through the trained ML model in
`src/detect_transmissions.py`:

```python
raw_predictions[row_positions] = model.predict(device_features)
anomaly_scores[row_positions] = model.decision_function(device_features)
```

So the flow is:

```text
test_transmissions.csv
-> feature extraction
-> device-specific Isolation Forest model
-> ML score
-> safe / suspicious decision
```

Isolation Forest builds many random trees. Each tree randomly splits feature
values, such as:

```text
num_chunks < 17?
total_data_size < 21000?
avg_chunk_size < 1100?
time_interval < 12?
```

If a transmission is normal, it is mixed with many normal points and needs many
splits to isolate.

If a transmission is unusual, it is separated quickly.

```text
many splits needed  -> normal-like
few splits needed   -> anomaly-like
```

## ML Score Calculation

Isolation Forest uses average path length.

For a transmission:

```text
x = [time_interval, num_chunks, total_data_size, avg_chunk_size]
```

Each tree gives a path length:

```text
h(x) = number of splits needed to isolate x
```

Across all trees:

```text
E(h(x)) = average path length
```

The anomaly score formula is:

```text
s(x, n) = 2 ^ ( -E(h(x)) / c(n) )
```

Where:

```text
n       = number of training samples
E(h(x)) = average path length
c(n)    = average path length normalization factor
```

And:

```text
c(n) = 2H(n - 1) - 2(n - 1)/n
```

In scikit-learn, this is exposed through `decision_function()`:

```text
positive score -> normal-like
near 0         -> borderline
negative score -> anomaly-like
```

Example:

```text
ML score = 0.1202   -> safe
ML score = -0.0516  -> suspicious
```

The ML score is not based on one feature alone. It is based on the combined
pattern of all four features.

## Mixed Feature Handling

The system does not immediately block a transmission because one feature is
slightly outside range.

Current decision logic:

```text
0 or 1 baseline violation + ML normal -> allow
ML anomaly -> suspicious
2 or more baseline violations -> suspicious / inspect
3 or more baseline violations -> block
very negative ML score -> block
```

Example with one abnormal value:

```text
time_interval = normal
num_chunks = slightly high
total_data_size = normal
avg_chunk_size = normal
```

This usually passes unless Isolation Forest finds the full combination rare.

Example with two or more abnormal values:

```text
time_interval = normal
num_chunks = abnormal
total_data_size = abnormal
avg_chunk_size = normal
```

This is marked suspicious because more than one behavioral feature changed.

Example where all values are inside range but still suspicious:

```text
device_type = security_camera
chunks = 20             normal range: 12-20
total_data_size = 25800 normal range: 10200-26000
avg_chunk_size = 1290   normal range: 850-1300
ML score = -0.0516
```

Each value is technically inside range, but all are near the high edge at the
same time. Isolation Forest can mark this as suspicious because the combined
pattern is rare compared with normal camera behavior.

## Viva Explanation

We train Isolation Forest only on normal IoT transmission behavior. During
detection, the fog node extracts timing and payload features from each new
transmission. The device-specific Isolation Forest model checks whether the
combined behavior is normal or rare. If the ML score is negative, or if multiple
features violate the device baseline, the fog node marks the transmission as
suspicious and sends it for inspection or blocking instead of forwarding it
directly to the cloud.
