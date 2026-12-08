"""Fast-Bowling Biomechanics Engine (Python / ONNX Runtime + OpenCV).

Cross-platform companion to the C++ engine (`src/main.cpp`), implementing
identical letterbox preprocessing, persistent active-bowler IoU+centroid tracking,
2D foreshortening rejection, EMA-smoothed ICC 15-degree elbow extension analysis,
non-overlapping HUD rendering, and CSV/JSON telemetry export.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort

# COCO 17-keypoint indices
NOSE = 0
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_ELBOW = 7
RIGHT_ELBOW = 8
LEFT_WRIST = 9
RIGHT_WRIST = 10
LEFT_HIP = 11
RIGHT_HIP = 12


@dataclass
class BiomechanicsConfig:
    box_conf_threshold: float = 0.50
    nms_iou_threshold: float = 0.45
    kp_conf_threshold: float = 0.50
    max_extension_deg: float = 15.0
    smoothing_alpha: float = 0.50
    max_angle_jump_deg: float = 55.0
    min_bone_torso_ratio: float = 0.12
    min_window_frames: int = 3
    alert_persist_sec: float = 1.5
    tracker_max_missed_frames: int = 15
    tracker_min_iou: float = 0.08
    tracker_max_center_dist: float = 0.12


@dataclass
class LetterboxInfo:
    scale: float
    pad_x: int
    pad_y: int
    src_width: int
    src_height: int
    target_width: int = 640
    target_height: int = 640


@dataclass
class PoseDetection:
    box: Tuple[float, float, float, float]  # x, y, w, h in source frame coords
    confidence: float
    keypoints: np.ndarray  # shape (17, 2)
    keypoint_confs: np.ndarray  # shape (17,)


@dataclass
class ArmState:
    name: str
    window_active: bool = False
    window_frames: int = 0
    has_smoothed: bool = False
    raw_angle: float = 180.0
    smoothed_angle: float = 180.0
    min_angle: float = 180.0
    max_extension: float = 0.0
    peak_extension_session: float = 0.0
    violation_triggered: bool = False
    violation_in_window: bool = False
    violation_val: float = 0.0
    violation_persist_frames: int = 0
    violation_events: int = 0
    last_logged_frame: int = -1000

    def reset_window(self) -> None:
        self.window_active = False
        self.window_frames = 0
        self.has_smoothed = False
        self.raw_angle = 180.0
        self.smoothed_angle = 180.0
        self.min_angle = 180.0
        self.max_extension = 0.0
        self.violation_in_window = False

    def reset_track(self) -> None:
        self.reset_window()
        self.violation_triggered = False
        self.violation_val = 0.0
        self.violation_persist_frames = 0


def calculate_elbow_angle(
    shoulder: Sequence[float],
    elbow: Sequence[float],
    wrist: Sequence[float],
) -> float:
    """Compute inner elbow angle in degrees [0, 180] from Shoulder-Elbow-Wrist."""
    sx, sy = float(shoulder[0]), float(shoulder[1])
    ex, ey = float(elbow[0]), float(elbow[1])
    wx, wy = float(wrist[0]), float(wrist[1])

    ux, uy = sx - ex, sy - ey
    vx, vy = wx - ex, wy - ey
    len_u = math.hypot(ux, uy)
    len_v = math.hypot(vx, vy)
    if len_u <= 1e-6 or len_v <= 1e-6:
        return 180.0

    cos_theta = (ux * vx + uy * vy) / (len_u * len_v)
    cos_theta = max(-1.0, min(1.0, cos_theta))
    return math.degrees(math.acos(cos_theta))


def estimate_torso_scale(det: PoseDetection, kp_thresh: float = 0.50) -> float:
    """Estimate characteristic torso length in pixels for 2D foreshortening checks."""
    kps, kc = det.keypoints, det.keypoint_confs
    has_ls = kc[LEFT_SHOULDER] > kp_thresh
    has_rs = kc[RIGHT_SHOULDER] > kp_thresh
    has_lh = kc[LEFT_HIP] > kp_thresh
    has_rh = kc[RIGHT_HIP] > kp_thresh

    if (has_ls or has_rs) and (has_lh or has_rh):
        s_pts = [kps[idx] for idx, ok in ((LEFT_SHOULDER, has_ls), (RIGHT_SHOULDER, has_rs)) if ok]
        h_pts = [kps[idx] for idx, ok in ((LEFT_HIP, has_lh), (RIGHT_HIP, has_rh)) if ok]
        s_mid = np.mean(s_pts, axis=0)
        h_mid = np.mean(h_pts, axis=0)
        dist = float(math.hypot(float(s_mid[0] - h_mid[0]), float(s_mid[1] - h_mid[1])))
        if dist > 1.0:
            return dist
    return max(1.0, float(det.box[3]) * 0.30)


def letterbox_image(
    src: np.ndarray,
    target_size: Tuple[int, int] = (640, 640),
) -> Tuple[np.ndarray, LetterboxInfo]:
    """Resize preserving aspect ratio and pad with gray (114, 114, 114)."""
    src_h, src_w = src.shape[:2]
    target_w, target_h = target_size

    scale = min(target_w / src_w, target_h / src_h)
    new_w = int(round(src_w * scale))
    new_h = int(round(src_h * scale))
    pad_x = (target_w - new_w) // 2
    pad_y = (target_h - new_h) // 2

    resized = cv2.resize(src, (new_w, new_h), interpolation=cv2.INTER_LINEAR) if (new_w != src_w or new_h != src_h) else src
    canvas = np.full((target_h, target_w, 3), 114, dtype=src.dtype)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

    info = LetterboxInfo(
        scale=scale,
        pad_x=pad_x,
        pad_y=pad_y,
        src_width=src_w,
        src_height=src_h,
        target_width=target_w,
        target_height=target_h,
    )
    return canvas, info


def map_point_from_letterbox(pt: Tuple[float, float], info: LetterboxInfo) -> Tuple[float, float]:
    x = max(0.0, min(float(info.src_width), (pt[0] - info.pad_x) / info.scale))
    y = max(0.0, min(float(info.src_height), (pt[1] - info.pad_y) / info.scale))
    return (x, y)


def map_box_from_letterbox(cx: float, cy: float, w: float, h: float, info: LetterboxInfo) -> Tuple[float, float, float, float]:
    left = (cx - w * 0.5 - info.pad_x) / info.scale
    top = (cy - h * 0.5 - info.pad_y) / info.scale
    width = w / info.scale
    height = h / info.scale

    cl = max(0.0, min(float(info.src_width), left))
    ct = max(0.0, min(float(info.src_height), top))
    cr = max(0.0, min(float(info.src_width), left + width))
    cb = max(0.0, min(float(info.src_height), top + height))
    return (cl, ct, max(0.0, cr - cl), max(0.0, cb - ct))


def compute_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)
    x2 = min(ax1 + aw, bx1 + bw)
    y2 = min(ay1 + ah, by1 + bh)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 1e-6 else 0.0


def parse_yolov8_pose_output(
    raw_output: np.ndarray,
    lb: LetterboxInfo,
    cfg: BiomechanicsConfig,
) -> List[PoseDetection]:
    """Parse YOLOv8-pose raw ONNX output ([1, 56, N] or [1, N, 56]) with NMS."""
    arr = np.asarray(raw_output, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        return []
    if arr.shape[0] == 56:
        rows = arr.T
    elif arr.shape[1] == 56:
        rows = arr
    else:
        return []

    rows = rows[rows[:, 4] >= cfg.box_conf_threshold]
    if len(rows) == 0:
        return []

    nms_boxes: List[List[int]] = []
    confs: List[float] = []
    candidates: List[PoseDetection] = []

    for row in rows:
        conf = float(row[4])
        box = map_box_from_letterbox(float(row[0]), float(row[1]), float(row[2]), float(row[3]), lb)
        kps_raw = row[5:].reshape(17, 3)
        kps = np.zeros((17, 2), dtype=np.float32)
        kp_confs = np.zeros((17,), dtype=np.float32)
        for k in range(17):
            mx, my = map_point_from_letterbox((float(kps_raw[k, 0]), float(kps_raw[k, 1])), lb)
            kps[k, 0] = mx
            kps[k, 1] = my
            kp_confs[k] = float(kps_raw[k, 2])

        nms_boxes.append([int(round(box[0])), int(round(box[1])), int(round(box[2])), int(round(box[3]))])
        confs.append(conf)
        candidates.append(PoseDetection(box=box, confidence=conf, keypoints=kps, keypoint_confs=kp_confs))

    keep = cv2.dnn.NMSBoxes(nms_boxes, confs, cfg.box_conf_threshold, cfg.nms_iou_threshold)
    if len(keep) == 0:
        return []
    indices = np.asarray(keep).reshape(-1).tolist()
    return [candidates[i] for i in indices]


@dataclass
class TrackMatch:
    detection_index: int = -1
    track_id: int = -1
    track_reset: bool = False


@dataclass
class _Track:
    id: int
    box: Tuple[float, float, float, float]
    speed_ema: float = 0.0
    arm_up_frames: int = 0
    frames_seen: int = 1
    missed_frames: int = 0
    matched_det_idx: int = -1


class SubjectTracker:
    """Multi-person tracker that prioritizes and locks onto the active bowler."""

    def __init__(self) -> None:
        self._tracks: List[_Track] = []
        self._locked_track_id: int = -1
        self._next_track_id: int = 1

    @staticmethod
    def _box_center(box: Tuple[float, float, float, float]) -> Tuple[float, float]:
        return (box[0] + box[2] * 0.5, box[1] + box[3] * 0.5)

    @staticmethod
    def _has_raised_arm(det: PoseDetection, kp_t: float) -> bool:
        kps, kc = det.keypoints, det.keypoint_confs
        l_up = kc[LEFT_SHOULDER] > kp_t and kc[LEFT_WRIST] > kp_t and kps[LEFT_WRIST, 1] < kps[LEFT_SHOULDER, 1]
        r_up = kc[RIGHT_SHOULDER] > kp_t and kc[RIGHT_WRIST] > kp_t and kps[RIGHT_WRIST, 1] < kps[RIGHT_SHOULDER, 1]
        return bool(l_up or r_up)

    def update(
        self,
        detections: List[PoseDetection],
        frame_w: int,
        frame_h: int,
        cfg: BiomechanicsConfig,
    ) -> TrackMatch:
        diag = max(1.0, math.hypot(frame_w, frame_h))
        frame_area = max(1.0, float(frame_w * frame_h))

        det_used = [False] * len(detections)
        for t in self._tracks:
            t.matched_det_idx = -1

        track_order = [i for i, t in enumerate(self._tracks) if t.id == self._locked_track_id] + [
            i for i, t in enumerate(self._tracks) if t.id != self._locked_track_id
        ]

        for ti in track_order:
            t = self._tracks[ti]
            pcx, pcy = self._box_center(t.box)
            best_d = -1
            best_score = -1.0
            for di, det in enumerate(detections):
                if det_used[di]:
                    continue
                iou = compute_iou(t.box, det.box)
                cx, cy = self._box_center(det.box)
                dist_norm = math.hypot(cx - pcx, cy - pcy) / diag
                if iou >= cfg.tracker_min_iou or dist_norm <= cfg.tracker_max_center_dist:
                    score = iou * 2.0 + max(0.0, 1.0 - dist_norm / max(1e-6, cfg.tracker_max_center_dist))
                    if score > best_score:
                        best_score = score
                        best_d = di

            if best_d != -1:
                det_used[best_d] = True
                cx, cy = self._box_center(detections[best_d].box)
                speed = math.hypot(cx - pcx, cy - pcy) / diag
                t.speed_ema = 0.40 * speed + 0.60 * t.speed_ema
                t.box = detections[best_d].box
                t.missed_frames = 0
                t.frames_seen += 1
                t.matched_det_idx = best_d
                if self._has_raised_arm(detections[best_d], cfg.kp_conf_threshold):
                    t.arm_up_frames += 1
                else:
                    t.arm_up_frames = max(0, t.arm_up_frames - 1)
            else:
                t.missed_frames += 1

        self._tracks = [t for t in self._tracks if t.missed_frames <= cfg.tracker_max_missed_frames]

        for di, det in enumerate(detections):
            if det_used[di]:
                continue
            nt = _Track(
                id=self._next_track_id,
                box=det.box,
                arm_up_frames=1 if self._has_raised_arm(det, cfg.kp_conf_threshold) else 0,
                matched_det_idx=di,
            )
            self._next_track_id += 1
            self._tracks.append(nt)

        if not self._tracks:
            if self._locked_track_id != -1:
                self._locked_track_id = -1
                return TrackMatch(-1, -1, True)
            return TrackMatch()

        def track_score(t: _Track) -> float:
            area_norm = (t.box[2] * t.box[3]) / frame_area
            return t.speed_ema * 120.0 + min(t.arm_up_frames, 8) * 0.6 + area_norm * 10.0

        locked_idx = -1
        best_idx = -1
        best_score = -1.0
        for i, t in enumerate(self._tracks):
            if t.id == self._locked_track_id:
                locked_idx = i
            if t.matched_det_idx != -1:
                sc = track_score(t)
                if sc > best_score:
                    best_score = sc
                    best_idx = i

        if locked_idx == -1:
            if best_idx != -1:
                self._locked_track_id = self._tracks[best_idx].id
                return TrackMatch(self._tracks[best_idx].matched_det_idx, self._locked_track_id, True)
            if self._locked_track_id != -1:
                self._locked_track_id = -1
                return TrackMatch(-1, -1, True)
            return TrackMatch()

        if best_idx != -1 and best_idx != locked_idx:
            locked_t = self._tracks[locked_idx]
            challenger_t = self._tracks[best_idx]
            locked_sc = track_score(locked_t)
            locked_stationary = locked_t.speed_ema < 0.004 and locked_t.arm_up_frames == 0
            challenger_sustained = challenger_t.frames_seen >= 3 and (
                challenger_t.arm_up_frames >= 2 or challenger_t.speed_ema > 0.008
            )
            if locked_stationary and challenger_sustained and best_score > locked_sc * 1.5:
                self._locked_track_id = challenger_t.id
                return TrackMatch(challenger_t.matched_det_idx, self._locked_track_id, True)

        return TrackMatch(self._tracks[locked_idx].matched_det_idx, self._locked_track_id, False)


def update_arm_state(
    arm: ArmState,
    keypoints_valid: bool,
    shoulder: Sequence[float],
    elbow: Sequence[float],
    wrist: Sequence[float],
    torso_scale: float,
    fps: float,
    cfg: BiomechanicsConfig,
) -> None:
    """Update biomechanical tracking state for a single arm on one frame."""
    if not keypoints_valid:
        arm.reset_window()
        return

    inside_window = float(wrist[1]) < float(shoulder[1])
    if not inside_window:
        arm.reset_window()
        return

    len_se = math.hypot(float(shoulder[0] - elbow[0]), float(shoulder[1] - elbow[1]))
    len_ew = math.hypot(float(wrist[0] - elbow[0]), float(wrist[1] - elbow[1]))
    min_bone_px = max(4.0, torso_scale * cfg.min_bone_torso_ratio)
    if len_se < min_bone_px or len_ew < min_bone_px:
        return

    raw_angle = calculate_elbow_angle(shoulder, elbow, wrist)
    arm.raw_angle = raw_angle

    if not arm.window_active:
        arm.window_active = True
        arm.window_frames = 1
        arm.has_smoothed = True
        arm.smoothed_angle = raw_angle
        arm.min_angle = raw_angle
        arm.max_extension = 0.0
        arm.violation_in_window = False
        return

    if arm.has_smoothed and abs(raw_angle - arm.smoothed_angle) > cfg.max_angle_jump_deg:
        return

    arm.window_frames += 1
    alpha = max(0.05, min(1.0, cfg.smoothing_alpha))
    arm.smoothed_angle = alpha * raw_angle + (1.0 - alpha) * arm.smoothed_angle

    arm.min_angle = min(arm.min_angle, arm.smoothed_angle)
    extension = max(0.0, arm.smoothed_angle - arm.min_angle)
    arm.max_extension = max(arm.max_extension, extension)
    arm.peak_extension_session = max(arm.peak_extension_session, arm.max_extension)

    if arm.window_frames >= cfg.min_window_frames and arm.max_extension > cfg.max_extension_deg:
        if not arm.violation_in_window:
            arm.violation_events += 1
            arm.violation_in_window = True
        arm.violation_triggered = True
        arm.violation_val = max(arm.violation_val, arm.max_extension)
        arm.violation_persist_frames = max(1, int(round(fps * cfg.alert_persist_sec)))


def _draw_glass_hud(frame: np.ndarray, rect: Tuple[int, int, int, int], color: Tuple[int, int, int], alpha: float) -> None:
    x, y, w, h = rect
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(frame.shape[1], x + w), min(frame.shape[0], y + h)
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    overlay = np.full_like(roi, color)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, roi)
    cv2.rectangle(frame, (x1, y1), (x2 - 1, y2 - 1), (220, 220, 220), 1, cv2.LINE_AA)


def _draw_skeleton_body(frame: np.ndarray, det: PoseDetection, kp_thresh: float) -> None:
    kps, kc = det.keypoints, det.keypoint_confs
    for k in range(5):
        if kc[k] > kp_thresh:
            cv2.circle(frame, (int(kps[k, 0]), int(kps[k, 1])), 3, (0, 255, 255), -1, cv2.LINE_AA)
    for a, b in ((5, 6), (11, 12), (5, 11), (6, 12)):
        if kc[a] > kp_thresh and kc[b] > kp_thresh:
            cv2.line(frame, (int(kps[a, 0]), int(kps[a, 1])), (int(kps[b, 0]), int(kps[b, 1])), (200, 200, 200), 2, cv2.LINE_AA)
    for a, b in ((11, 13), (13, 15), (12, 14), (14, 16)):
        if kc[a] > kp_thresh and kc[b] > kp_thresh:
            p1 = (int(kps[a, 0]), int(kps[a, 1]))
            p2 = (int(kps[b, 0]), int(kps[b, 1]))
            cv2.line(frame, p1, p2, (255, 130, 40), 2, cv2.LINE_AA)
            cv2.circle(frame, p2, 4, (255, 130, 40), -1, cv2.LINE_AA)


def _draw_arm_overlay(
    frame: np.ndarray,
    arm: ArmState,
    s: Sequence[float],
    e: Sequence[float],
    w: Sequence[float],
    cfg: BiomechanicsConfig,
) -> None:
    color = (0, 225, 255) if arm.window_active else (60, 220, 80)
    if arm.window_active and arm.window_frames >= cfg.min_window_frames and arm.max_extension > cfg.max_extension_deg:
        color = (40, 40, 255)
    ps = (int(round(s[0])), int(round(s[1])))
    pe = (int(round(e[0])), int(round(e[1])))
    pw = (int(round(w[0])), int(round(w[1])))
    cv2.line(frame, ps, pe, color, 4, cv2.LINE_AA)
    cv2.line(frame, pe, pw, color, 4, cv2.LINE_AA)
    for pt in (ps, pe, pw):
        cv2.circle(frame, pt, 5, (255, 230, 60), -1, cv2.LINE_AA)


def _draw_arm_hud_row(frame: np.ndarray, label: str, arm: ArmState, valid: bool, y_offset: int, cfg: BiomechanicsConfig) -> None:
    if not valid:
        cv2.putText(frame, f"{label}  TRACKING LOST", (28, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (110, 110, 255), 1, cv2.LINE_AA)
        return

    disp_min = 0.0 if (arm.min_angle >= 179.9 and not arm.window_active) else arm.min_angle
    txt = f"{label}  Ang:{arm.smoothed_angle:5.1f} | Min:{disp_min:5.1f} | Ext:{arm.max_extension:5.1f}"
    cv2.putText(frame, txt, (28, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)

    badge = "[IDLE]"
    badge_color = (160, 160, 160)
    if arm.window_active and arm.window_frames >= cfg.min_window_frames and arm.max_extension > cfg.max_extension_deg:
        badge = "[ILLEGAL]"
        badge_color = (90, 90, 255)
    elif arm.window_active:
        badge = "[ACTIVE]"
        badge_color = (0, 230, 255)
    cv2.putText(frame, badge, (393, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.45, badge_color, 1, cv2.LINE_AA)


def run_engine(
    video_path: str,
    model_path: str,
    output_path: Optional[str] = "output.mp4",
    headless: bool = False,
    csv_path: Optional[str] = None,
    json_path: Optional[str] = None,
    cfg: Optional[BiomechanicsConfig] = None,
) -> Dict[str, object]:
    """Run full video pose inference and ICC biomechanics analysis."""
    cfg = cfg or BiomechanicsConfig()

    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    delay = max(1, int(1000.0 / fps))

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 640

    writer: Optional[cv2.VideoWriter] = None
    if output_path:
        writer = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (frame_w, frame_h),
        )
        if not writer.isOpened():
            print(f"Warning: Could not open VideoWriter for {output_path}", file=sys.stderr)
            writer = None

    window_name = "Fast-Bowling Biomechanics Engine"
    if not headless:
        try:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        except cv2.error:
            headless = True

    left_arm = ArmState(name="LEFT")
    right_arm = ArmState(name="RIGHT")
    tracker = SubjectTracker()
    telemetry_rows: List[Dict[str, object]] = []

    frame_count = 0
    is_paused = False
    t_start = time.perf_counter()
    frame = None

    while True:
        if not is_paused:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frame_count += 1

        padded, lb_info = letterbox_image(frame, (640, 640))
        blob = cv2.dnn.blobFromImage(padded, 1.0 / 255.0, (640, 640), (0, 0, 0), swapRB=True, crop=False)
        raw_out = sess.run(None, {input_name: blob})[0]

        detections = parse_yolov8_pose_output(raw_out, lb_info, cfg)
        match = tracker.update(detections, frame.shape[1], frame.shape[0], cfg)
        if match.track_reset:
            left_arm.reset_track()
            right_arm.reset_track()

        row: Dict[str, object] = {
            "frame": frame_count,
            "timestamp_sec": round(frame_count / fps, 3),
            "bowler_detected": 0,
            "track_id": -1,
            "bowler_conf": 0.0,
            "left_valid": 0,
            "left_active": 0,
            "left_angle": 180.0,
            "left_min_angle": 180.0,
            "left_extension": 0.0,
            "right_valid": 0,
            "right_active": 0,
            "right_angle": 180.0,
            "right_min_angle": 180.0,
            "right_extension": 0.0,
            "illegal_alert": 0,
            "alert_arm": "",
            "alert_extension_deg": 0.0,
        }

        _draw_glass_hud(frame, (15, 15, 480, 195), (18, 22, 28), 0.72)
        cv2.putText(
            frame,
            f"BIOMECHANICS TELEMETRY (ICC {cfg.max_extension_deg:.1f} DEG RULE)",
            (28, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        if match.detection_index != -1:
            det = detections[match.detection_index]
            kps, kc = det.keypoints, det.keypoint_confs
            kt = cfg.kp_conf_threshold

            row["bowler_detected"] = 1
            row["track_id"] = match.track_id
            row["bowler_conf"] = round(det.confidence, 3)

            _draw_skeleton_body(frame, det, kt)

            left_valid = bool(kc[LEFT_SHOULDER] > kt and kc[LEFT_ELBOW] > kt and kc[LEFT_WRIST] > kt)
            right_valid = bool(kc[RIGHT_SHOULDER] > kt and kc[RIGHT_ELBOW] > kt and kc[RIGHT_WRIST] > kt)

            torso_scale = estimate_torso_scale(det, kt)
            update_arm_state(left_arm, left_valid, kps[LEFT_SHOULDER], kps[LEFT_ELBOW], kps[LEFT_WRIST], torso_scale, fps, cfg)
            update_arm_state(right_arm, right_valid, kps[RIGHT_SHOULDER], kps[RIGHT_ELBOW], kps[RIGHT_WRIST], torso_scale, fps, cfg)

            if left_valid:
                _draw_arm_overlay(frame, left_arm, kps[LEFT_SHOULDER], kps[LEFT_ELBOW], kps[LEFT_WRIST], cfg)
            if right_valid:
                _draw_arm_overlay(frame, right_arm, kps[RIGHT_SHOULDER], kps[RIGHT_ELBOW], kps[RIGHT_WRIST], cfg)

            _draw_arm_hud_row(frame, "L-ARM:", left_arm, left_valid, 74, cfg)
            _draw_arm_hud_row(frame, "R-ARM:", right_arm, right_valid, 102, cfg)

            cv2.putText(
                frame,
                f"TRACK #{match.track_id}  |  FRAME {frame_count}  |  VIOLATIONS: {left_arm.violation_events + right_arm.violation_events}",
                (28, 134),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (190, 220, 255),
                1,
                cv2.LINE_AA,
            )

            row.update(
                {
                    "left_valid": int(left_valid),
                    "left_active": int(left_arm.window_active),
                    "left_angle": round(left_arm.smoothed_angle, 3),
                    "left_min_angle": round(left_arm.min_angle, 3),
                    "left_extension": round(left_arm.max_extension, 3),
                    "right_valid": int(right_valid),
                    "right_active": int(right_arm.window_active),
                    "right_angle": round(right_arm.smoothed_angle, 3),
                    "right_min_angle": round(right_arm.min_angle, 3),
                    "right_extension": round(right_arm.max_extension, 3),
                }
            )

            bx, by, bw, bh = [int(round(v)) for v in det.box]
            cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (240, 240, 240), 1, cv2.LINE_AA)
            cv2.putText(
                frame,
                f"BOWLER #{match.track_id} ({det.confidence:.2f})",
                (bx, max(15, by - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        else:
            left_arm.reset_window()
            right_arm.reset_window()
            cv2.putText(frame, "BOWLER: NOT DETECTED", (28, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (110, 110, 255), 2, cv2.LINE_AA)

        left_alert = left_arm.violation_persist_frames > 0
        right_alert = right_arm.violation_persist_frames > 0
        if left_alert or right_alert:
            if left_alert and right_alert:
                alert_side = "LEFT & RIGHT"
                alert_val = max(left_arm.violation_val, right_arm.violation_val)
            elif left_alert:
                alert_side = "LEFT"
                alert_val = left_arm.violation_val
            else:
                alert_side = "RIGHT"
                alert_val = right_arm.violation_val

            alert_w = min(450, max(260, frame.shape[1] - 30))
            alert_h = 66
            fits_beside_hud = frame.shape[1] >= 510 + alert_w + 15
            alert_x = max(510, (frame.shape[1] - alert_w) // 2) if fits_beside_hud else 15
            alert_y = 20 if fits_beside_hud else 220

            _draw_glass_hud(frame, (alert_x, alert_y, alert_w, alert_h), (20, 20, 175), 0.85)
            cv2.putText(
                frame,
                f"ILLEGAL ACTION DETECTED ({alert_side})",
                (alert_x + 18, alert_y + 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (220, 220, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"ELBOW EXTENSION: {alert_val:.1f} DEG (LIMIT: {cfg.max_extension_deg:.1f})",
                (alert_x + 18, alert_y + 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            row["illegal_alert"] = 1
            row["alert_arm"] = alert_side
            row["alert_extension_deg"] = round(alert_val, 3)

            if left_alert:
                left_arm.violation_persist_frames -= 1
                if frame_count - left_arm.last_logged_frame > int(fps):
                    print(f"[VIOLATION] Frame {frame_count} | LEFT ARM EXTENSION: {left_arm.violation_val:.1f} deg")
                    left_arm.last_logged_frame = frame_count
            if right_alert:
                right_arm.violation_persist_frames -= 1
                if frame_count - right_arm.last_logged_frame > int(fps):
                    print(f"[VIOLATION] Frame {frame_count} | RIGHT ARM EXTENSION: {right_arm.violation_val:.1f} deg")
                    right_arm.last_logged_frame = frame_count

        footer = "MODE: HEADLESS OFFLINE ANALYSIS" if headless else "[SPACE] Pause  |  [ESC] Exit"
        cv2.putText(frame, footer, (28, 192), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (200, 200, 200), 1, cv2.LINE_AA)

        if not is_paused:
            telemetry_rows.append(row)

        if writer is not None:
            writer.write(frame)

        if not headless:
            try:
                cv2.imshow(window_name, frame)
                key = cv2.waitKey(100 if is_paused else delay)
                if key == 27:
                    break
                if key == 32:
                    is_paused = not is_paused
            except cv2.error:
                headless = True

    cap.release()
    if writer is not None:
        writer.release()
    if not headless:
        cv2.destroyAllWindows()

    elapsed = time.perf_counter() - t_start
    proc_fps = frame_count / elapsed if elapsed > 0 else 0.0
    legal = (left_arm.violation_events == 0 and right_arm.violation_events == 0)

    summary: Dict[str, object] = {
        "video_path": str(video_path),
        "model_path": str(model_path),
        "total_frames": frame_count,
        "fps": round(fps, 3),
        "processing_fps": round(proc_fps, 2),
        "icc_limit_deg": cfg.max_extension_deg,
        "verdict": "LEGAL" if legal else "ILLEGAL_ACTION_DETECTED",
        "left_arm": {
            "peak_extension_deg": round(left_arm.peak_extension_session, 3),
            "violation_events": left_arm.violation_events,
        },
        "right_arm": {
            "peak_extension_deg": round(right_arm.peak_extension_session, 3),
            "violation_events": right_arm.violation_events,
        },
    }

    if csv_path and telemetry_rows:
        Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer_csv = csv.DictWriter(f, fieldnames=list(telemetry_rows[0].keys()))
            writer_csv.writeheader()
            writer_csv.writerows(telemetry_rows)

    if json_path:
        Path(json_path).parent.mkdir(parents=True, exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fast-Bowling Biomechanics Engine (ICC 15-degree Elbow Extension Analyzer)"
    )
    parser.add_argument("-v", "--video", default="test_bowler.mp4", help="Input video path")
    parser.add_argument("-m", "--model", default="yolov8n-pose.onnx", help="YOLOv8-Pose ONNX model path")
    parser.add_argument("-o", "--output", default="output.mp4", help="Output annotated video path")
    parser.add_argument("--no-video", action="store_true", help="Disable writing annotated output video")
    parser.add_argument("--headless", action="store_true", help="Run without GUI window")
    parser.add_argument("--conf", type=float, default=0.50, help="Person detection confidence threshold")
    parser.add_argument("--kp-conf", type=float, default=0.50, help="Keypoint confidence threshold")
    parser.add_argument("--threshold", type=float, default=15.0, help="ICC illegal extension threshold (deg)")
    parser.add_argument("--smooth", type=float, default=0.50, help="EMA smoothing alpha in (0, 1]")
    parser.add_argument("--export-csv", default=None, help="Export per-frame telemetry CSV path")
    parser.add_argument("--export-json", default=None, help="Export session summary JSON path")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = BiomechanicsConfig(
        box_conf_threshold=args.conf,
        kp_conf_threshold=args.kp_conf,
        max_extension_deg=args.threshold,
        smoothing_alpha=max(0.05, min(1.0, args.smooth)),
    )

    summary = run_engine(
        video_path=args.video,
        model_path=args.model,
        output_path=None if args.no_video else args.output,
        headless=args.headless,
        csv_path=args.export_csv,
        json_path=args.export_json,
        cfg=cfg,
    )

    print("\n=== BIOMECHANICS SESSION SUMMARY ===")
    print(f"Frames processed  : {summary['total_frames']} ({summary['processing_fps']} FPS)")
    print(f"Left Arm Peak Ext : {summary['left_arm']['peak_extension_deg']} deg (violations: {summary['left_arm']['violation_events']})")
    print(f"Right Arm Peak Ext: {summary['right_arm']['peak_extension_deg']} deg (violations: {summary['right_arm']['violation_events']})")
    print(f"Verdict           : {summary['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
