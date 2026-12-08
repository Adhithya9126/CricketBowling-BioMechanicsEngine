#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

namespace biomech {

// COCO 17-keypoint indices for upper-body and full-body rendering
struct KeypointIndices {
    static constexpr int NOSE = 0;
    static constexpr int LEFT_SHOULDER = 5;
    static constexpr int RIGHT_SHOULDER = 6;
    static constexpr int LEFT_ELBOW = 7;
    static constexpr int RIGHT_ELBOW = 8;
    static constexpr int LEFT_WRIST = 9;
    static constexpr int RIGHT_WRIST = 10;
    static constexpr int LEFT_HIP = 11;
    static constexpr int RIGHT_HIP = 12;
};

struct BiomechanicsConfig {
    float box_conf_threshold = 0.50f;
    float nms_iou_threshold = 0.45f;
    float kp_conf_threshold = 0.50f;
    float max_extension_deg = 15.0f;       // ICC legal elbow extension limit
    float smoothing_alpha = 0.50f;         // EMA smoothing factor (0, 1]
    float max_angle_jump_deg = 55.0f;      // Reject single-frame keypoint swap spikes
    float min_bone_torso_ratio = 0.12f;    // Guard against 2D foreshortening singularities
    int min_window_frames = 3;             // Minimum sustained frames inside action window
    double alert_persist_sec = 1.5;        // Duration to show visual alert
    int tracker_max_missed_frames = 15;    // Frames before releasing lost track
    float tracker_min_iou = 0.08f;         // Minimum IoU for track association
    float tracker_max_center_dist = 0.12f; // Max normalized center distance per frame
};

struct LetterboxInfo {
    float scale = 1.0f;
    int pad_x = 0;
    int pad_y = 0;
    int src_width = 0;
    int src_height = 0;
    int target_width = 640;
    int target_height = 640;
};

struct PoseDetection {
    cv::Rect2f box;
    float confidence = 0.0f;
    std::array<cv::Point2f, 17> keypoints{};
    std::array<float, 17> keypoint_confs{};
};

struct ArmState {
    std::string name;
    bool window_active = false;
    int window_frames = 0;
    bool has_smoothed = false;
    float raw_angle = 180.0f;
    float smoothed_angle = 180.0f;
    float min_angle = 180.0f;
    float max_extension = 0.0f;
    float peak_extension_session = 0.0f;
    bool violation_triggered = false;
    bool violation_in_window = false;
    float violation_val = 0.0f;
    int violation_persist_frames = 0;
    int violation_events = 0;
    int last_logged_frame = -1000;

    void reset_window() {
        window_active = false;
        window_frames = 0;
        has_smoothed = false;
        raw_angle = 180.0f;
        smoothed_angle = 180.0f;
        min_angle = 180.0f;
        max_extension = 0.0f;
        violation_in_window = false;
    }

    void reset_track() {
        reset_window();
        violation_triggered = false;
        violation_val = 0.0f;
        violation_persist_frames = 0;
    }
};

struct FrameTelemetry {
    int frame_index = 0;
    double timestamp_sec = 0.0;
    bool bowler_detected = false;
    int track_id = -1;
    float bowler_conf = 0.0f;
    bool left_valid = false;
    bool left_active = false;
    float left_angle = 0.0f;
    float left_min_angle = 0.0f;
    float left_extension = 0.0f;
    bool right_valid = false;
    bool right_active = false;
    float right_angle = 0.0f;
    float right_min_angle = 0.0f;
    float right_extension = 0.0f;
    bool illegal_alert = false;
    std::string alert_arm;
    float alert_extension_deg = 0.0f;
};

// Calculate inner elbow angle (in degrees, [0, 180]) formed by Shoulder-Elbow-Wrist.
inline float calculate_elbow_angle(cv::Point2f shoulder, cv::Point2f elbow, cv::Point2f wrist) {
    const cv::Point2f u = shoulder - elbow;
    const cv::Point2f v = wrist - elbow;

    const double len_u = std::hypot(static_cast<double>(u.x), static_cast<double>(u.y));
    const double len_v = std::hypot(static_cast<double>(v.x), static_cast<double>(v.y));
    if (len_u <= 1e-6 || len_v <= 1e-6) {
        return 180.0f;
    }

    const double dot = static_cast<double>(u.x) * v.x + static_cast<double>(u.y) * v.y;
    double cos_theta = dot / (len_u * len_v);
    cos_theta = std::clamp(cos_theta, -1.0, 1.0);

    const double theta_deg = std::acos(cos_theta) * 180.0 / CV_PI;
    return static_cast<float>(theta_deg);
}

// Estimate characteristic torso length in pixels for 2D foreshortening checks.
inline float estimate_torso_scale(const PoseDetection& det, float kp_thresh) {
    const auto& kps = det.keypoints;
    const auto& kc = det.keypoint_confs;
    const bool has_ls = kc[KeypointIndices::LEFT_SHOULDER] > kp_thresh;
    const bool has_rs = kc[KeypointIndices::RIGHT_SHOULDER] > kp_thresh;
    const bool has_lh = kc[KeypointIndices::LEFT_HIP] > kp_thresh;
    const bool has_rh = kc[KeypointIndices::RIGHT_HIP] > kp_thresh;

    if ((has_ls || has_rs) && (has_lh || has_rh)) {
        cv::Point2f s_mid(0.0f, 0.0f);
        int s_cnt = 0;
        if (has_ls) { s_mid += kps[KeypointIndices::LEFT_SHOULDER]; s_cnt++; }
        if (has_rs) { s_mid += kps[KeypointIndices::RIGHT_SHOULDER]; s_cnt++; }
        s_mid *= (1.0f / static_cast<float>(s_cnt));

        cv::Point2f h_mid(0.0f, 0.0f);
        int h_cnt = 0;
        if (has_lh) { h_mid += kps[KeypointIndices::LEFT_HIP]; h_cnt++; }
        if (has_rh) { h_mid += kps[KeypointIndices::RIGHT_HIP]; h_cnt++; }
        h_mid *= (1.0f / static_cast<float>(h_cnt));

        const float dist = static_cast<float>(std::hypot(s_mid.x - h_mid.x, s_mid.y - h_mid.y));
        if (dist > 1.0f) return dist;
    }
    return std::max(1.0f, det.box.height * 0.30f);
}

// Resize image preserving aspect ratio and pad to target_size with (114, 114, 114).
inline cv::Mat letterbox_image(const cv::Mat& src, LetterboxInfo& info, cv::Size target_size = cv::Size(640, 640)) {
    info.src_width = src.cols;
    info.src_height = src.rows;
    info.target_width = target_size.width;
    info.target_height = target_size.height;

    const float scale_x = static_cast<float>(target_size.width) / static_cast<float>(src.cols);
    const float scale_y = static_cast<float>(target_size.height) / static_cast<float>(src.rows);
    info.scale = std::min(scale_x, scale_y);

    const int new_w = static_cast<int>(std::round(src.cols * info.scale));
    const int new_h = static_cast<int>(std::round(src.rows * info.scale));

    info.pad_x = (target_size.width - new_w) / 2;
    info.pad_y = (target_size.height - new_h) / 2;

    cv::Mat resized;
    if (new_w != src.cols || new_h != src.rows) {
        cv::resize(src, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);
    } else {
        resized = src;
    }

    cv::Mat canvas(target_size, src.type(), cv::Scalar(114, 114, 114));
    resized.copyTo(canvas(cv::Rect(info.pad_x, info.pad_y, new_w, new_h)));
    return canvas;
}

inline cv::Point2f map_point_from_letterbox(cv::Point2f pt, const LetterboxInfo& info) {
    const float x = std::clamp((pt.x - static_cast<float>(info.pad_x)) / info.scale,
                               0.0f, static_cast<float>(info.src_width));
    const float y = std::clamp((pt.y - static_cast<float>(info.pad_y)) / info.scale,
                               0.0f, static_cast<float>(info.src_height));
    return {x, y};
}

inline cv::Rect2f map_box_from_letterbox(float cx, float cy, float w, float h, const LetterboxInfo& info) {
    const float left = (cx - w * 0.5f - static_cast<float>(info.pad_x)) / info.scale;
    const float top = (cy - h * 0.5f - static_cast<float>(info.pad_y)) / info.scale;
    const float width = w / info.scale;
    const float height = h / info.scale;
    const float clamped_l = std::clamp(left, 0.0f, static_cast<float>(info.src_width));
    const float clamped_t = std::clamp(top, 0.0f, static_cast<float>(info.src_height));
    const float clamped_r = std::clamp(left + width, 0.0f, static_cast<float>(info.src_width));
    const float clamped_b = std::clamp(top + height, 0.0f, static_cast<float>(info.src_height));
    return cv::Rect2f(clamped_l, clamped_t, std::max(0.0f, clamped_r - clamped_l), std::max(0.0f, clamped_b - clamped_t));
}

inline float compute_iou(const cv::Rect2f& a, const cv::Rect2f& b) {
    const float x1 = std::max(a.x, b.x);
    const float y1 = std::max(a.y, b.y);
    const float x2 = std::min(a.x + a.width, b.x + b.width);
    const float y2 = std::min(a.y + a.height, b.y + b.height);
    const float inter_w = std::max(0.0f, x2 - x1);
    const float inter_h = std::max(0.0f, y2 - y1);
    const float inter_area = inter_w * inter_h;
    const float union_area = a.area() + b.area() - inter_area;
    return union_area > 1e-6f ? (inter_area / union_area) : 0.0f;
}

// Parse YOLOv8-pose raw ONNX output ([1, 56, N] or [1, N, 56]) into NMS-filtered detections.
inline std::vector<PoseDetection> parse_yolov8_pose_output(
    const cv::Mat& raw_output,
    const LetterboxInfo& lb,
    const BiomechanicsConfig& cfg) {
    std::vector<PoseDetection> detections;
    if (raw_output.empty() || raw_output.dims < 2) {
        return detections;
    }

    cv::Mat contiguous = raw_output.isContinuous() ? raw_output : raw_output.clone();
    cv::Mat rows_mat;

    if (contiguous.dims == 3) {
        const int d1 = contiguous.size[1];
        const int d2 = contiguous.size[2];
        if (d1 == 56) {
            cv::Mat reshaped(56, d2, CV_32F, contiguous.data);
            rows_mat = reshaped.t(); // [N, 56]
        } else if (d2 == 56) {
            rows_mat = cv::Mat(d1, 56, CV_32F, contiguous.data);
        } else {
            return detections;
        }
    } else if (contiguous.dims == 2) {
        if (contiguous.rows == 56) {
            rows_mat = contiguous.t();
        } else if (contiguous.cols == 56) {
            rows_mat = contiguous;
        } else {
            return detections;
        }
    } else {
        return detections;
    }

    std::vector<cv::Rect> nms_boxes;
    std::vector<float> confidences;
    std::vector<PoseDetection> candidates;

    for (int i = 0; i < rows_mat.rows; ++i) {
        const float* row = rows_mat.ptr<float>(i);
        const float conf = row[4];
        if (conf < cfg.box_conf_threshold) {
            continue;
        }

        PoseDetection det;
        det.confidence = conf;
        det.box = map_box_from_letterbox(row[0], row[1], row[2], row[3], lb);

        for (int k = 0; k < 17; ++k) {
            const float kx = row[5 + 3 * k];
            const float ky = row[5 + 3 * k + 1];
            const float kc = row[5 + 3 * k + 2];
            det.keypoints[k] = map_point_from_letterbox(cv::Point2f(kx, ky), lb);
            det.keypoint_confs[k] = kc;
        }

        nms_boxes.emplace_back(
            static_cast<int>(std::round(det.box.x)),
            static_cast<int>(std::round(det.box.y)),
            static_cast<int>(std::round(det.box.width)),
            static_cast<int>(std::round(det.box.height)));
        confidences.push_back(conf);
        candidates.push_back(det);
    }

    std::vector<int> keep_indices;
    cv::dnn::NMSBoxes(nms_boxes, confidences, cfg.box_conf_threshold, cfg.nms_iou_threshold, keep_indices);

    detections.reserve(keep_indices.size());
    for (int idx : keep_indices) {
        detections.push_back(candidates[idx]);
    }
    return detections;
}

// Multi-person tracker that identifies and locks onto the active bowler (run-up motion + raised arm)
// so stationary umpires/batsmen do not hijack the target lock.
class SubjectTracker {
public:
    struct MatchResult {
        int detection_index = -1;
        int track_id = -1;
        bool track_reset = false;
    };

    MatchResult update(const std::vector<PoseDetection>& detections,
                       int frame_w,
                       int frame_h,
                       const BiomechanicsConfig& cfg) {
        MatchResult res;
        const float diag = std::max(1.0f, static_cast<float>(std::hypot(frame_w, frame_h)));

        // Associate detections with existing tracks
        std::vector<bool> det_used(detections.size(), false);
        for (auto& t : tracks_) {
            t.matched_det_idx = -1;
        }

        // Prioritize matching locked track first, then remaining tracks
        std::vector<size_t> track_order;
        track_order.reserve(tracks_.size());
        for (size_t i = 0; i < tracks_.size(); ++i) {
            if (tracks_[i].id == locked_track_id_) {
                track_order.push_back(i);
            }
        }
        for (size_t i = 0; i < tracks_.size(); ++i) {
            if (tracks_[i].id != locked_track_id_) {
                track_order.push_back(i);
            }
        }

        for (size_t ti : track_order) {
            auto& t = tracks_[ti];
            const cv::Point2f prev_c = box_center(t.box);
            int best_d = -1;
            float best_score = -1.0f;
            for (size_t di = 0; di < detections.size(); ++di) {
                if (det_used[di]) continue;
                const float iou = compute_iou(t.box, detections[di].box);
                const cv::Point2f cur_c = box_center(detections[di].box);
                const float dist_norm = static_cast<float>(std::hypot(cur_c.x - prev_c.x, cur_c.y - prev_c.y)) / diag;
                if (iou >= cfg.tracker_min_iou || dist_norm <= cfg.tracker_max_center_dist) {
                    const float score = iou * 2.0f + std::max(0.0f, 1.0f - dist_norm / cfg.tracker_max_center_dist);
                    if (score > best_score) {
                        best_score = score;
                        best_d = static_cast<int>(di);
                    }
                }
            }

            if (best_d != -1) {
                det_used[best_d] = true;
                const cv::Point2f cur_c = box_center(detections[best_d].box);
                const cv::Point2f prev_c2 = box_center(t.box);
                const float speed = static_cast<float>(std::hypot(cur_c.x - prev_c2.x, cur_c.y - prev_c2.y)) / diag;
                t.speed_ema = 0.40f * speed + 0.60f * t.speed_ema;
                t.box = detections[best_d].box;
                t.missed_frames = 0;
                t.frames_seen++;
                t.matched_det_idx = best_d;
                if (has_raised_arm(detections[best_d], cfg.kp_conf_threshold)) {
                    t.arm_up_frames++;
                } else {
                    t.arm_up_frames = std::max(0, t.arm_up_frames - 1);
                }
            } else {
                t.missed_frames++;
            }
        }

        // Remove expired tracks
        tracks_.erase(
            std::remove_if(tracks_.begin(), tracks_.end(), [&](const Track& t) {
                return t.missed_frames > cfg.tracker_max_missed_frames;
            }),
            tracks_.end());

        // Spawn new tracks for unmatched detections
        for (size_t di = 0; di < detections.size(); ++di) {
            if (det_used[di]) continue;
            Track nt;
            nt.id = next_track_id_++;
            nt.box = detections[di].box;
            nt.frames_seen = 1;
            nt.matched_det_idx = static_cast<int>(di);
            if (has_raised_arm(detections[di], cfg.kp_conf_threshold)) {
                nt.arm_up_frames = 1;
            }
            tracks_.push_back(nt);
        }

        if (tracks_.empty()) {
            if (locked_track_id_ != -1) {
                locked_track_id_ = -1;
                res.track_reset = true;
            }
            return res;
        }

        auto track_score = [&](const Track& t) -> float {
            const float area_norm = t.box.area() / std::max(1.0f, static_cast<float>(frame_w * frame_h));
            return t.speed_ema * 120.0f + static_cast<float>(std::min(t.arm_up_frames, 8)) * 0.6f + area_norm * 10.0f;
        };

        // Find current locked track and highest-scoring active track
        int locked_idx = -1;
        int best_idx = -1;
        float best_score = -1.0f;
        for (int i = 0; i < static_cast<int>(tracks_.size()); ++i) {
            if (tracks_[i].id == locked_track_id_) {
                locked_idx = i;
            }
            if (tracks_[i].matched_det_idx != -1) {
                const float sc = track_score(tracks_[i]);
                if (sc > best_score) {
                    best_score = sc;
                    best_idx = i;
                }
            }
        }

        if (locked_idx == -1) {
            if (best_idx != -1) {
                locked_track_id_ = tracks_[best_idx].id;
                res.detection_index = tracks_[best_idx].matched_det_idx;
                res.track_id = locked_track_id_;
                res.track_reset = true;
            } else if (locked_track_id_ != -1) {
                locked_track_id_ = -1;
                res.track_reset = true;
            }
            return res;
        }

        // Allow switching away from a stationary initial track only after sustained multi-frame evidence
        if (best_idx != -1 && best_idx != locked_idx) {
            const float locked_sc = track_score(tracks_[locked_idx]);
            const bool locked_stationary = (tracks_[locked_idx].speed_ema < 0.004f && tracks_[locked_idx].arm_up_frames == 0);
            const bool challenger_sustained = (tracks_[best_idx].frames_seen >= 3) &&
                (tracks_[best_idx].arm_up_frames >= 2 || tracks_[best_idx].speed_ema > 0.008f);
            if (locked_stationary && challenger_sustained && best_score > locked_sc * 1.5f) {
                locked_track_id_ = tracks_[best_idx].id;
                res.detection_index = tracks_[best_idx].matched_det_idx;
                res.track_id = locked_track_id_;
                res.track_reset = true;
                return res;
            }
        }

        res.detection_index = tracks_[locked_idx].matched_det_idx;
        res.track_id = locked_track_id_;
        res.track_reset = false;
        return res;
    }

    int current_track_id() const { return locked_track_id_; }

private:
    struct Track {
        int id = -1;
        cv::Rect2f box;
        float speed_ema = 0.0f;
        int arm_up_frames = 0;
        int frames_seen = 0;
        int missed_frames = 0;
        int matched_det_idx = -1;
    };

    static cv::Point2f box_center(const cv::Rect2f& r) {
        return {r.x + r.width * 0.5f, r.y + r.height * 0.5f};
    }

    static bool has_raised_arm(const PoseDetection& d, float kp_t) {
        const bool l_up = d.keypoint_confs[KeypointIndices::LEFT_SHOULDER] > kp_t &&
                          d.keypoint_confs[KeypointIndices::LEFT_WRIST] > kp_t &&
                          d.keypoints[KeypointIndices::LEFT_WRIST].y < d.keypoints[KeypointIndices::LEFT_SHOULDER].y;
        const bool r_up = d.keypoint_confs[KeypointIndices::RIGHT_SHOULDER] > kp_t &&
                          d.keypoint_confs[KeypointIndices::RIGHT_WRIST] > kp_t &&
                          d.keypoints[KeypointIndices::RIGHT_WRIST].y < d.keypoints[KeypointIndices::RIGHT_SHOULDER].y;
        return l_up || r_up;
    }

    std::vector<Track> tracks_;
    int locked_track_id_ = -1;
    int next_track_id_ = 1;
};

// Update an arm's biomechanical state for a single frame.
inline void update_arm_state(ArmState& arm,
                             bool keypoints_valid,
                             cv::Point2f shoulder,
                             cv::Point2f elbow,
                             cv::Point2f wrist,
                             float torso_scale,
                             double fps,
                             const BiomechanicsConfig& cfg) {
    if (!keypoints_valid) {
        arm.reset_window();
        return;
    }

    // Action window: wrist physically above shoulder in image coordinates (smaller Y)
    const bool inside_window = (wrist.y < shoulder.y);
    if (!inside_window) {
        arm.reset_window();
        return;
    }

    // Reject 2D foreshortening singularities where upper-arm or forearm projects near zero
    const float len_se = static_cast<float>(std::hypot(shoulder.x - elbow.x, shoulder.y - elbow.y));
    const float len_ew = static_cast<float>(std::hypot(wrist.x - elbow.x, wrist.y - elbow.y));
    const float min_bone_px = std::max(4.0f, torso_scale * cfg.min_bone_torso_ratio);
    if (len_se < min_bone_px || len_ew < min_bone_px) {
        return;
    }

    const float raw_angle = calculate_elbow_angle(shoulder, elbow, wrist);
    arm.raw_angle = raw_angle;

    if (!arm.window_active) {
        arm.window_active = true;
        arm.window_frames = 1;
        arm.has_smoothed = true;
        arm.smoothed_angle = raw_angle;
        arm.min_angle = raw_angle;
        arm.max_extension = 0.0f;
        arm.violation_in_window = false;
        return;
    }

    // Reject implausible single-frame keypoint swap spikes
    if (arm.has_smoothed && std::abs(raw_angle - arm.smoothed_angle) > cfg.max_angle_jump_deg) {
        return;
    }

    arm.window_frames++;
    const float alpha = std::clamp(cfg.smoothing_alpha, 0.05f, 1.0f);
    arm.smoothed_angle = alpha * raw_angle + (1.0f - alpha) * arm.smoothed_angle;

    arm.min_angle = std::min(arm.min_angle, arm.smoothed_angle);
    const float extension = std::max(0.0f, arm.smoothed_angle - arm.min_angle);
    arm.max_extension = std::max(arm.max_extension, extension);
    arm.peak_extension_session = std::max(arm.peak_extension_session, arm.max_extension);

    if (arm.window_frames >= cfg.min_window_frames && arm.max_extension > cfg.max_extension_deg) {
        if (!arm.violation_in_window) {
            arm.violation_events++;
            arm.violation_in_window = true;
        }
        arm.violation_triggered = true;
        arm.violation_val = std::max(arm.violation_val, arm.max_extension);
        arm.violation_persist_frames = std::max(1, static_cast<int>(std::round(fps * cfg.alert_persist_sec)));
    }
}

} // namespace biomech
