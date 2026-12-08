"""Unit and integration tests for the Fast-Bowling Biomechanics Engine."""

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "python"))

import bowler_engine as be  # noqa: E402


def test_elbow_angle_geometry():
    assert be.calculate_elbow_angle((0, 0), (0, 50), (0, 100)) == pytest.approx(180.0, abs=1e-3)
    assert be.calculate_elbow_angle((0, 0), (0, 50), (50, 50)) == pytest.approx(90.0, abs=1e-3)
    assert be.calculate_elbow_angle((10, 10), (10, 10), (20, 20)) == pytest.approx(180.0, abs=1e-3)


def test_letterbox_preserves_aspect_ratio_and_unpads():
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    canvas, info = be.letterbox_image(frame, (640, 640))

    assert canvas.shape == (640, 640, 3)
    assert info.scale == pytest.approx(640.0 / 1920.0, rel=1e-5)
    assert info.pad_x == 0
    assert info.pad_y == 140
    assert tuple(canvas[10, 10]) == (114, 114, 114)

    cx, cy = be.map_point_from_letterbox((320.0, 320.0), info)
    assert cx == pytest.approx(960.0, abs=1.0)
    assert cy == pytest.approx(540.0, abs=1.0)


def test_parse_yolov8_pose_output_and_nms():
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    _, info = be.letterbox_image(frame, (640, 640))
    cfg = be.BiomechanicsConfig(box_conf_threshold=0.5, nms_iou_threshold=0.45)

    raw = np.zeros((1, 56, 8400), dtype=np.float32)
    # Candidate 0: high conf box at center
    raw[0, 0, 0] = 320.0
    raw[0, 1, 0] = 320.0
    raw[0, 2, 0] = 80.0
    raw[0, 3, 0] = 160.0
    raw[0, 4, 0] = 0.90
    raw[0, 5 + 3 * 5 : 5 + 3 * 5 + 3, 0] = [310.0, 280.0, 0.95]

    # Candidate 1: overlapping duplicate with lower conf (suppressed by NMS)
    raw[0, 0, 1] = 322.0
    raw[0, 1, 1] = 321.0
    raw[0, 2, 1] = 82.0
    raw[0, 3, 1] = 162.0
    raw[0, 4, 1] = 0.70

    # Candidate 2: distinct person elsewhere
    raw[0, 0, 2] = 100.0
    raw[0, 1, 2] = 300.0
    raw[0, 2, 2] = 50.0
    raw[0, 3, 2] = 120.0
    raw[0, 4, 2] = 0.80

    dets = be.parse_yolov8_pose_output(raw, info, cfg)
    assert len(dets) == 2
    assert dets[0].confidence == pytest.approx(0.90, abs=1e-5)
    assert dets[0].keypoints[5, 0] == pytest.approx(930.0, abs=1.5)


def test_tracker_prevents_identity_jump_and_switches_to_active_bowler():
    cfg = be.BiomechanicsConfig()
    tracker = be.SubjectTracker()

    # Bowler starts with raised arm and movement
    bowler_kps = np.zeros((17, 2), dtype=np.float32)
    bowler_kps[be.RIGHT_SHOULDER] = [560.0, 350.0]
    bowler_kps[be.RIGHT_WRIST] = [565.0, 300.0]
    bowler_kc = np.ones((17,), dtype=np.float32)

    bowler = be.PoseDetection(
        box=(500.0, 300.0, 120.0, 300.0),
        confidence=0.85,
        keypoints=bowler_kps,
        keypoint_confs=bowler_kc,
    )
    umpire = be.PoseDetection(
        box=(100.0, 320.0, 100.0, 260.0),
        confidence=0.80,
        keypoints=np.zeros((17, 2), dtype=np.float32),
        keypoint_confs=np.zeros((17,), dtype=np.float32),
    )

    m1 = tracker.update([bowler, umpire], 1920, 1080, cfg)
    assert m1.detection_index == 0
    assert m1.track_id == 1
    assert m1.track_reset is True

    # Frame 2: umpire box grows bigger, bowler keeps moving slightly -> must stay locked on bowler
    bowler_next = be.PoseDetection(
        box=(525.0, 304.0, 118.0, 296.0),
        confidence=0.84,
        keypoints=bowler_kps,
        keypoint_confs=bowler_kc,
    )
    umpire_bigger = be.PoseDetection(
        box=(98.0, 318.0, 140.0, 320.0),
        confidence=0.88,
        keypoints=np.zeros((17, 2), dtype=np.float32),
        keypoint_confs=np.zeros((17,), dtype=np.float32),
    )

    m2 = tracker.update([umpire_bigger, bowler_next], 1920, 1080, cfg)
    assert m2.detection_index == 1
    assert m2.track_id == 1
    assert m2.track_reset is False


def test_tracker_switches_from_stationary_to_active_bowler():
    cfg = be.BiomechanicsConfig()
    tracker = be.SubjectTracker()

    stationary = be.PoseDetection(
        box=(300.0, 300.0, 160.0, 340.0),
        confidence=0.88,
        keypoints=np.zeros((17, 2), dtype=np.float32),
        keypoint_confs=np.zeros((17,), dtype=np.float32),
    )
    bowler_kps_down = np.zeros((17, 2), dtype=np.float32)
    bowler_kps_down[be.RIGHT_SHOULDER] = [950.0, 350.0]
    bowler_kps_down[be.RIGHT_WRIST] = [955.0, 420.0]
    bowler_kc = np.ones((17,), dtype=np.float32)

    bowler_1 = be.PoseDetection(
        box=(900.0, 300.0, 110.0, 260.0),
        confidence=0.82,
        keypoints=bowler_kps_down,
        keypoint_confs=bowler_kc,
    )
    m1 = tracker.update([stationary, bowler_1], 1920, 1080, cfg)
    assert m1.track_id == 1

    bowler_kps_up = np.zeros((17, 2), dtype=np.float32)
    bowler_kps_up[be.RIGHT_SHOULDER] = [950.0, 350.0]
    bowler_kps_up[be.RIGHT_WRIST] = [955.0, 290.0]

    for step in (1, 2, 3):
        bowler_moved = be.PoseDetection(
            box=(900.0 + step * 35.0, 300.0, 115.0, 265.0),
            confidence=0.84,
            keypoints=bowler_kps_up,
            keypoint_confs=bowler_kc,
        )
        m = tracker.update([stationary, bowler_moved], 1920, 1080, cfg)
    assert m.detection_index == 1
    assert m.track_id == 2


def test_icc_extension_legal_vs_illegal_and_spike_filter():
    cfg = be.BiomechanicsConfig(smoothing_alpha=1.0, min_window_frames=3, max_extension_deg=15.0)
    torso_scale = 100.0

    legal = be.ArmState("LEFT")
    # ~153 deg -> ~160 deg -> ~166 deg (~13 deg extension <= 15 deg)
    be.update_arm_state(legal, True, (200, 200), (200, 150), (175, 100), torso_scale, 30.0, cfg)
    be.update_arm_state(legal, True, (200, 200), (200, 150), (182, 100), torso_scale, 30.0, cfg)
    be.update_arm_state(legal, True, (200, 200), (200, 150), (188, 100), torso_scale, 30.0, cfg)
    assert legal.window_active is True
    assert legal.violation_events == 0
    assert legal.max_extension <= 15.0

    illegal = be.ArmState("RIGHT")
    be.update_arm_state(illegal, True, (200, 200), (200, 150), (150, 150), torso_scale, 30.0, cfg)
    be.update_arm_state(illegal, True, (200, 200), (200, 150), (158, 120), torso_scale, 30.0, cfg)
    be.update_arm_state(illegal, True, (200, 200), (200, 150), (180, 105), torso_scale, 30.0, cfg)
    assert illegal.violation_triggered is True
    assert illegal.violation_events == 1
    assert illegal.max_extension > 15.0

    spike_arm = be.ArmState("RIGHT")
    be.update_arm_state(spike_arm, True, (200, 200), (200, 150), (195, 100), torso_scale, 30.0, cfg)
    be.update_arm_state(spike_arm, True, (200, 200), (200, 150), (150, 150), torso_scale, 30.0, cfg)
    be.update_arm_state(spike_arm, True, (200, 200), (200, 150), (202, 148), torso_scale, 30.0, cfg)
    assert spike_arm.window_frames == 1
    assert spike_arm.max_extension == 0.0


def test_end_to_end_synthetic_video_pipeline(tmp_path):
    model_path = PROJECT_ROOT / "yolov8n-pose.onnx"
    if not model_path.exists():
        pytest.skip("yolov8n-pose.onnx not present locally")

    video_path = tmp_path / "synthetic.mp4"
    out_video = tmp_path / "out.mp4"
    csv_path = tmp_path / "telemetry.csv"
    json_path = tmp_path / "summary.json"

    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (640, 480))
    for _ in range(5):
        writer.write(np.full((480, 640, 3), 40, dtype=np.uint8))
    writer.release()

    summary = be.run_engine(
        video_path=str(video_path),
        model_path=str(model_path),
        output_path=str(out_video),
        headless=True,
        csv_path=str(csv_path),
        json_path=str(json_path),
    )

    assert summary["total_frames"] == 5
    assert summary["verdict"] == "LEGAL"
    assert out_video.exists() and out_video.stat().st_size > 0
    assert csv_path.exists()
    assert json_path.exists()

    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 5

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["total_frames"] == 5
