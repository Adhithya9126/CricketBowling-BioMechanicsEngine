# Fast-Bowling Biomechanics Engine

A real-time cricket fast-bowling biomechanics analysis engine in **C++17 (OpenCV DNN)** and **Python (ONNX Runtime + OpenCV)** that evaluates bowling arm elbow extension against the **ICC 15-degree threshold** using **YOLOv8-Pose** ONNX inference.

---

## Key Features

- **Dual Native Engines (C++ & Python Parity)**:
  - **C++17 Engine** (`src/main.cpp`, `src/biomechanics.hpp`) using OpenCV DNN for standalone native execution.
  - **Python Engine** (`python/bowler_engine.py`) using ONNX Runtime + OpenCV for zero-compilation cross-platform execution.
- **Aspect-Ratio-Preserving Letterbox Preprocessing**: Prevents 16:9 broadcast footage from squashing inside 640×640 YOLOv8-Pose tensors and maps bounding boxes & 17 COCO keypoints accurately back to source coordinates.
- **Active-Bowler Multi-Person Tracking (`SubjectTracker`)**: Combines IoU + normalized centroid distance, run-up velocity EMA, and raised-arm detection to lock onto the active bowler and prevent target hijacking by stationary umpires or batsmen.
- **Signal Conditioning & Artifact Rejection**:
  - Temporal **Exponential Moving Average (EMA)** angle smoothing.
  - **Single-frame spike rejection** (`max_angle_jump_deg`) to filter keypoint left/right swaps.
  - **2D foreshortening bone-length guard** (`min_bone_torso_ratio`) to ignore degenerate camera-axis projections.
  - **Sustained window check** (`min_window_frames`) before triggering an illegal-action event.
- **Telemetry HUD & Structured Exports**:
  - Clean, non-overlapping glass-style HUD displaying live elbow angle, window minimum angle, peak extension, `[IDLE]`/`[ACTIVE]`/`[ILLEGAL]` badges, track ID, and violation counter.
  - Annotated video output (`output.mp4`), per-frame **CSV** telemetry (`--export-csv`), and **JSON** session summary (`--export-json`).

---

## Biomechanics Methodology

1. **Action Window**: Tracks each arm independently while the wrist is elevated above the shoulder (`wrist.y < shoulder.y` in image coordinates).
2. **Elbow Angle**: Computes the inner angle $\theta \in [0^\circ, 180^\circ]$ at the elbow joint $E$ between upper arm $\vec{ES}$ and forearm $\vec{EW}$:
   $$\theta = \arccos\left(\operatorname{clamp}\left(\frac{\vec{ES} \cdot \vec{EW}}{\|\vec{ES}\| \|\vec{EW}\|}, -1, 1\right)\right)$$
3. **Elbow Extension**: Measures straightening from the minimum smoothed angle observed during the active delivery window:
   $$\text{Extension} = \max(0,\ \theta_{\text{smoothed}} - \theta_{\min,\text{window}})$$
4. **ICC Screening Threshold**: Flags an alert when sustained extension exceeds `15.0°` (configurable via `--threshold`).

> **Note on Monocular 2D Screening**: Single-camera 2D pose estimation measures *projected* planar angles and is intended for automated coaching screening and telemetry visualization; official ICC biomechanical certification requires multi-camera 3D optical motion capture.

---

## Repository Structure

```text
.
├── .github/workflows/ci.yml      # C++ CMake/CTest + Python pytest CI
├── CMakeLists.txt                # C++17 build & CTest configuration
├── pyproject.toml                # Python package & pytest configuration
├── requirements.txt              # Python runtime & dev dependencies
├── python/
│   └── bowler_engine.py          # Cross-platform Python engine & CLI
├── scripts/
│   ├── build_opencv.sh           # Helper to compile OpenCV 4.9.0 from source (Linux)
│   ├── download_sample_video.py  # Downloads & transcodes Wikimedia sample clip
│   └── export_model.py           # Exports yolov8n-pose.pt -> yolov8n-pose.onnx
├── src/
│   ├── biomechanics.hpp          # Core C++ math, letterbox, tracker & arm state
│   └── main.cpp                  # C++ CLI application & HUD renderer
└── tests/
    ├── test_biomechanics.cpp     # C++ unit test suite (CTest)
    └── test_engine.py            # Python unit & integration tests (pytest)
```

---

## Quick Start

### 1. Setup Assets (Model & Sample Video)

Install Python dependencies:

```bash
pip install -r requirements.txt
```

Export `yolov8n-pose.onnx` (static 640×640, ONNX opset 11):

```bash
python scripts/export_model.py
```

Download the sample cricket bowling clip (`test_bowler.mp4`):

```bash
python scripts/download_sample_video.py --output test_bowler.mp4
```

---

### 2. Run the Python Engine

```bash
python python/bowler_engine.py \
  --video test_bowler.mp4 \
  --model yolov8n-pose.onnx \
  --output output.mp4 \
  --headless \
  --export-csv telemetry.csv \
  --export-json summary.json
```

#### CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-v`, `--video` / `-i`, `--input` | `test_bowler.mp4` | Input video file path |
| `-m`, `--model` | `yolov8n-pose.onnx` | YOLOv8-Pose ONNX model path |
| `-o`, `--output` | `output.mp4` | Output annotated video path |
| `--headless` | `false` | Disable GUI preview window |
| `--no-video` / `--no-video-out` | `false` | Skip writing annotated video file |
| `--threshold` | `15.0` | ICC illegal extension threshold (degrees) |
| `--smooth` | `0.50` | EMA angle smoothing factor $\alpha \in (0, 1]$ |
| `--conf` | `0.50` | Person detection confidence threshold |
| `--kp-conf` | `0.50` | Pose keypoint confidence threshold |
| `--export-csv` | `None` | Write frame-by-frame telemetry CSV |
| `--export-json` | `None` | Write session summary JSON |

---

### 3. Build & Run the C++ Engine

**Prerequisites**: CMake ≥ 3.16, C++17 compiler, and OpenCV ≥ 4.8 (with `core`, `imgproc`, `dnn`, `videoio`, `highgui`). On Ubuntu/Debian, `scripts/build_opencv.sh` builds OpenCV 4.9.0 from source if system packages are older.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Run the C++ binary:

```bash
./build/bowler_engine --input test_bowler.mp4 --model yolov8n-pose.onnx --output output.mp4 --headless --export-csv telemetry.csv --export-json summary.json
```

Interactive controls (when running with GUI):
- `SPACE`: Pause / resume playback
- `ESC`: Exit

---

## Running Tests

### Python Test Suite

```bash
pytest -v
```

### C++ Unit Tests

```bash
cmake -B build -DBUILD_TESTING=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

---

## License

Released under the [MIT License](LICENSE).
