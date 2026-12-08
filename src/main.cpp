#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/dnn.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "biomechanics.hpp"

namespace {

struct CliOptions {
    std::string video_path = "test_bowler.mp4";
    std::string model_path = "yolov8n-pose.onnx";
    std::string output_path = "output.mp4";
    std::string csv_path;
    std::string json_path;
    bool headless = false;
    bool no_video_out = false;
    biomech::BiomechanicsConfig cfg;
};

void print_usage(const char* exe) {
    std::cout << "Fast-Bowling Biomechanics Engine (C++ / OpenCV DNN)\n"
              << "Usage:\n"
              << "  " << exe << " [video_path] [model_path] [options]\n\n"
              << "Options:\n"
              << "  -i, --input <path>       Input video path (default: test_bowler.mp4)\n"
              << "  -m, --model <path>       YOLOv8-Pose ONNX model path (default: yolov8n-pose.onnx)\n"
              << "  -o, --output <path>      Annotated output video path (default: output.mp4)\n"
              << "  --export-csv <path>      Export frame-by-frame telemetry CSV\n"
              << "  --export-json <path>     Export session summary JSON\n"
              << "  --threshold <deg>        ICC elbow extension limit in degrees (default: 15.0)\n"
              << "  --smooth <alpha>         EMA angle smoothing alpha in (0, 1] (default: 0.50)\n"
              << "  --conf <score>           Detection confidence threshold (default: 0.50)\n"
              << "  --headless               Disable GUI preview window\n"
              << "  --no-video-out           Skip writing annotated output video\n"
              << "  -h, --help               Show this help message\n";
}

bool parse_args(int argc, char** argv, CliOptions& opts) {
    int positional = 0;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return false;
        } else if ((arg == "-i" || arg == "--input") && i + 1 < argc) {
            opts.video_path = argv[++i];
        } else if ((arg == "-m" || arg == "--model") && i + 1 < argc) {
            opts.model_path = argv[++i];
        } else if ((arg == "-o" || arg == "--output") && i + 1 < argc) {
            opts.output_path = argv[++i];
        } else if (arg == "--export-csv" && i + 1 < argc) {
            opts.csv_path = argv[++i];
        } else if (arg == "--export-json" && i + 1 < argc) {
            opts.json_path = argv[++i];
        } else if (arg == "--threshold" && i + 1 < argc) {
            opts.cfg.max_extension_deg = std::stof(argv[++i]);
        } else if (arg == "--smooth" && i + 1 < argc) {
            opts.cfg.smoothing_alpha = std::stof(argv[++i]);
        } else if (arg == "--conf" && i + 1 < argc) {
            const float c = std::stof(argv[++i]);
            opts.cfg.box_conf_threshold = c;
            opts.cfg.kp_conf_threshold = c;
        } else if (arg == "--headless") {
            opts.headless = true;
        } else if (arg == "--no-video-out") {
            opts.no_video_out = true;
        } else if (!arg.empty() && arg[0] != '-') {
            if (positional == 0) opts.video_path = arg;
            else if (positional == 1) opts.model_path = arg;
            else if (positional == 2) opts.output_path = arg;
            positional++;
        } else {
            std::cerr << "Unknown or incomplete argument: " << arg << std::endl;
            print_usage(argv[0]);
            std::exit(2);
        }
    }
    return true;
}

void draw_glass_hud(cv::Mat& frame, const cv::Rect& rect, const cv::Scalar& color, double alpha) {
    const int x1 = std::max(0, rect.x);
    const int y1 = std::max(0, rect.y);
    const int x2 = std::min(frame.cols, rect.x + rect.width);
    const int y2 = std::min(frame.rows, rect.y + rect.height);
    if (x2 <= x1 || y2 <= y1) return;

    const cv::Rect safe_rect(x1, y1, x2 - x1, y2 - y1);
    cv::Mat roi = frame(safe_rect);
    cv::Mat color_mat(roi.size(), roi.type(), color);
    cv::addWeighted(color_mat, alpha, roi, 1.0 - alpha, 0.0, roi);
    cv::rectangle(frame, safe_rect, cv::Scalar(220, 220, 220), 1, cv::LINE_AA);
}

void draw_arm_skeleton(cv::Mat& frame,
                       const cv::Point2f& s,
                       const cv::Point2f& e,
                       const cv::Point2f& w,
                       const biomech::ArmState& arm,
                       const biomech::BiomechanicsConfig& cfg) {
    cv::Scalar arm_color = arm.window_active ? cv::Scalar(0, 225, 255) : cv::Scalar(60, 220, 80);
    if (arm.window_active && arm.max_extension > cfg.max_extension_deg) {
        arm_color = cv::Scalar(40, 40, 255);
    }
    cv::line(frame, s, e, arm_color, 4, cv::LINE_AA);
    cv::line(frame, e, w, arm_color, 4, cv::LINE_AA);
    cv::circle(frame, s, 5, cv::Scalar(255, 230, 60), -1, cv::LINE_AA);
    cv::circle(frame, e, 5, cv::Scalar(255, 230, 60), -1, cv::LINE_AA);
    cv::circle(frame, w, 5, cv::Scalar(255, 230, 60), -1, cv::LINE_AA);
}

void draw_arm_hud_row(cv::Mat& frame,
                      int x,
                      int y,
                      const std::string& label,
                      bool valid,
                      const biomech::ArmState& arm,
                      const biomech::BiomechanicsConfig& cfg) {
    if (!valid) {
        cv::putText(frame, label + "  TRACKING LOST", cv::Point(x, y),
                    cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(110, 110, 255), 1, cv::LINE_AA);
        return;
    }

    const float min_ang = (arm.min_angle >= 179.9f && !arm.window_active) ? 0.0f : arm.min_angle;
    const std::string telemetry_str = cv::format(
        "%s  Ang:%5.1f | Min:%5.1f | Ext:%5.1f",
        label.c_str(), arm.smoothed_angle, min_ang, arm.max_extension);
    cv::putText(frame, telemetry_str, cv::Point(x, y),
                cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(235, 235, 235), 1, cv::LINE_AA);

    std::string badge = "[IDLE]";
    cv::Scalar badge_color(160, 160, 160);
    if (arm.window_active && arm.max_extension > cfg.max_extension_deg) {
        badge = "[ILLEGAL]";
        badge_color = cv::Scalar(90, 90, 255);
    } else if (arm.window_active) {
        badge = "[ACTIVE]";
        badge_color = cv::Scalar(0, 230, 255);
    }
    cv::putText(frame, badge, cv::Point(x + 365, y),
                cv::FONT_HERSHEY_SIMPLEX, 0.45, badge_color, 1, cv::LINE_AA);
}

} // namespace

int main(int argc, char** argv) {
    CliOptions opts;
    if (!parse_args(argc, argv, opts)) {
        return 0;
    }

    std::cout << "Fast-Bowling Biomechanics Engine starting..." << std::endl;
    std::cout << "Loading Video: " << opts.video_path << std::endl;
    std::cout << "Loading Model: " << opts.model_path << std::endl;

    cv::dnn::Net net;
    try {
        net = cv::dnn::readNetFromONNX(opts.model_path);
    } catch (const cv::Exception& e) {
        std::cerr << "CRITICAL ERROR: Failed to load ONNX model: " << e.what() << std::endl;
        return 1;
    }
    net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);

    cv::VideoCapture cap(opts.video_path);
    if (!cap.isOpened()) {
        std::cerr << "CRITICAL ERROR: Could not open video file: " << opts.video_path << std::endl;
        return 1;
    }

    double fps = cap.get(cv::CAP_PROP_FPS);
    if (fps <= 0.0) fps = 30.0;
    const int delay = std::max(1, static_cast<int>(1000.0 / fps));

    int frame_w = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int frame_h = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    if (frame_w <= 0 || frame_h <= 0) {
        frame_w = 640;
        frame_h = 640;
    }

    cv::VideoWriter writer;
    if (!opts.no_video_out) {
        writer.open(opts.output_path, cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
                    fps, cv::Size(frame_w, frame_h));
        if (!writer.isOpened()) {
            std::cerr << "Warning: Could not open VideoWriter at: " << opts.output_path << std::endl;
        }
    }

    std::ofstream csv_file;
    if (!opts.csv_path.empty()) {
        csv_file.open(opts.csv_path);
        if (csv_file.is_open()) {
            csv_file << "frame,timestamp_s,bowler_detected,track_id,bowler_conf,"
                     << "left_valid,left_active,left_angle_deg,left_min_deg,left_ext_deg,"
                     << "right_valid,right_active,right_angle_deg,right_min_deg,right_ext_deg\n";
        } else {
            std::cerr << "Warning: Could not open CSV output: " << opts.csv_path << std::endl;
        }
    }

    const std::string window_name = "Fast-Bowling Biomechanics Engine";
    bool headless_mode = opts.headless;
    if (!headless_mode) {
        try {
            cv::namedWindow(window_name, cv::WINDOW_NORMAL);
        } catch (const cv::Exception&) {
            std::cout << "HEADLESS MODE: Display unavailable, running without GUI window." << std::endl;
            headless_mode = true;
        }
    }

    biomech::ArmState left_arm{"LEFT"};
    biomech::ArmState right_arm{"RIGHT"};
    biomech::SubjectTracker tracker;

    cv::Mat frame;
    bool is_paused = false;
    int frame_count = 0;

    while (true) {
        if (!is_paused) {
            cap >> frame;
            if (frame.empty()) {
                break;
            }
            frame_count++;
        }

        biomech::LetterboxInfo lb_info;
        cv::Mat padded = biomech::letterbox_image(frame, lb_info, cv::Size(640, 640));
        cv::Mat blob = cv::dnn::blobFromImage(padded, 1.0 / 255.0, cv::Size(640, 640),
                                              cv::Scalar(0, 0, 0), true, false);
        net.setInput(blob);

        std::vector<cv::Mat> outputs;
        try {
            net.forward(outputs, net.getUnconnectedOutLayersNames());
        } catch (const cv::Exception& e) {
            std::cerr << "CRITICAL FORWARD INFERENCE ERROR: " << e.what() << std::endl;
            break;
        }
        if (outputs.empty()) {
            continue;
        }

        const auto detections = biomech::parse_yolov8_pose_output(outputs[0], lb_info, opts.cfg);
        const auto match = tracker.update(detections, frame.cols, frame.rows, opts.cfg);
        if (match.track_reset) {
            left_arm.reset_track();
            right_arm.reset_track();
        }

        // Draw expanded non-overlapping telemetry HUD
        draw_glass_hud(frame, cv::Rect(15, 15, 480, 195), cv::Scalar(18, 22, 28), 0.72);
        cv::putText(frame,
                    cv::format("BIOMECHANICS TELEMETRY (ICC %.1f DEG RULE)", opts.cfg.max_extension_deg),
                    cv::Point(28, 42),
                    cv::FONT_HERSHEY_SIMPLEX, 0.52, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);

        bool left_valid = false;
        bool right_valid = false;
        float bowler_conf = 0.0f;

        if (match.detection_index != -1) {
            const auto& det = detections[match.detection_index];
            bowler_conf = det.confidence;
            const auto& kps = det.keypoints;
            const auto& kp_confs = det.keypoint_confs;

            // Face points
            for (int k = 0; k < 5; ++k) {
                if (kp_confs[k] > opts.cfg.kp_conf_threshold) {
                    cv::circle(frame, kps[k], 3, cv::Scalar(0, 255, 255), -1, cv::LINE_AA);
                }
            }

            // Torso & legs
            const std::pair<int, int> torso_pairs[] = {{5, 6}, {11, 12}, {5, 11}, {6, 12}};
            for (const auto& [a, b] : torso_pairs) {
                if (kp_confs[a] > opts.cfg.kp_conf_threshold && kp_confs[b] > opts.cfg.kp_conf_threshold) {
                    cv::line(frame, kps[a], kps[b], cv::Scalar(200, 200, 200), 2, cv::LINE_AA);
                }
            }
            const std::pair<int, int> leg_pairs[] = {{11, 13}, {13, 15}, {12, 14}, {14, 16}};
            for (const auto& [a, b] : leg_pairs) {
                if (kp_confs[a] > opts.cfg.kp_conf_threshold && kp_confs[b] > opts.cfg.kp_conf_threshold) {
                    cv::line(frame, kps[a], kps[b], cv::Scalar(255, 130, 40), 2, cv::LINE_AA);
                    cv::circle(frame, kps[b], 4, cv::Scalar(255, 130, 40), -1, cv::LINE_AA);
                }
            }

            left_valid = (kp_confs[biomech::KeypointIndices::LEFT_SHOULDER] > opts.cfg.kp_conf_threshold &&
                          kp_confs[biomech::KeypointIndices::LEFT_ELBOW] > opts.cfg.kp_conf_threshold &&
                          kp_confs[biomech::KeypointIndices::LEFT_WRIST] > opts.cfg.kp_conf_threshold);
            right_valid = (kp_confs[biomech::KeypointIndices::RIGHT_SHOULDER] > opts.cfg.kp_conf_threshold &&
                           kp_confs[biomech::KeypointIndices::RIGHT_ELBOW] > opts.cfg.kp_conf_threshold &&
                           kp_confs[biomech::KeypointIndices::RIGHT_WRIST] > opts.cfg.kp_conf_threshold);

            const float torso_scale = biomech::estimate_torso_scale(det, opts.cfg.kp_conf_threshold);
            biomech::update_arm_state(
                left_arm, left_valid,
                kps[biomech::KeypointIndices::LEFT_SHOULDER],
                kps[biomech::KeypointIndices::LEFT_ELBOW],
                kps[biomech::KeypointIndices::LEFT_WRIST],
                torso_scale, fps, opts.cfg);
            biomech::update_arm_state(
                right_arm, right_valid,
                kps[biomech::KeypointIndices::RIGHT_SHOULDER],
                kps[biomech::KeypointIndices::RIGHT_ELBOW],
                kps[biomech::KeypointIndices::RIGHT_WRIST],
                torso_scale, fps, opts.cfg);

            if (left_valid) {
                draw_arm_skeleton(frame,
                                  kps[biomech::KeypointIndices::LEFT_SHOULDER],
                                  kps[biomech::KeypointIndices::LEFT_ELBOW],
                                  kps[biomech::KeypointIndices::LEFT_WRIST],
                                  left_arm, opts.cfg);
            }
            if (right_valid) {
                draw_arm_skeleton(frame,
                                  kps[biomech::KeypointIndices::RIGHT_SHOULDER],
                                  kps[biomech::KeypointIndices::RIGHT_ELBOW],
                                  kps[biomech::KeypointIndices::RIGHT_WRIST],
                                  right_arm, opts.cfg);
            }

            draw_arm_hud_row(frame, 28, 74, "L-ARM:", left_valid, left_arm, opts.cfg);
            draw_arm_hud_row(frame, 28, 102, "R-ARM:", right_valid, right_arm, opts.cfg);

            cv::putText(frame,
                        cv::format("TRACK #%d  |  FRAME %d  |  VIOLATIONS: %d",
                                   match.track_id, frame_count,
                                   left_arm.violation_events + right_arm.violation_events),
                        cv::Point(28, 134), cv::FONT_HERSHEY_SIMPLEX, 0.44,
                        cv::Scalar(190, 220, 255), 1, cv::LINE_AA);

            cv::Rect box_i(static_cast<int>(det.box.x), static_cast<int>(det.box.y),
                           static_cast<int>(det.box.width), static_cast<int>(det.box.height));
            cv::rectangle(frame, box_i, cv::Scalar(240, 240, 240), 1, cv::LINE_AA);
            cv::putText(frame, cv::format("BOWLER #%d (%.2f)", match.track_id, bowler_conf),
                        cv::Point(box_i.x, std::max(15, box_i.y - 6)),
                        cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
        } else {
            cv::putText(frame, "BOWLER: NOT DETECTED", cv::Point(28, 82),
                        cv::FONT_HERSHEY_SIMPLEX, 0.52, cv::Scalar(110, 110, 255), 2, cv::LINE_AA);
        }

        // Alert banners (handled independently for both arms)
        const bool left_alert = (left_arm.violation_persist_frames > 0);
        const bool right_alert = (right_arm.violation_persist_frames > 0);
        if (left_alert || right_alert) {
            std::string alert_side;
            float alert_val = 0.0f;
            if (left_alert && right_alert) {
                alert_side = "LEFT & RIGHT";
                alert_val = std::max(left_arm.violation_val, right_arm.violation_val);
            } else if (left_alert) {
                alert_side = "LEFT";
                alert_val = left_arm.violation_val;
            } else {
                alert_side = "RIGHT";
                alert_val = right_arm.violation_val;
            }

            const int alert_w = std::min(450, std::max(260, frame.cols - 30));
            const int alert_h = 66;
            const bool fits_beside_hud = (frame.cols >= 510 + alert_w + 15);
            const int alert_x = fits_beside_hud ? std::max(510, (frame.cols - alert_w) / 2) : 15;
            const int alert_y = fits_beside_hud ? 20 : 220;
            draw_glass_hud(frame, cv::Rect(alert_x, alert_y, alert_w, alert_h), cv::Scalar(20, 20, 175), 0.85);
            cv::putText(frame, cv::format("ILLEGAL ACTION DETECTED (%s)", alert_side.c_str()),
                        cv::Point(alert_x + 18, alert_y + 26),
                        cv::FONT_HERSHEY_SIMPLEX, 0.56, cv::Scalar(220, 220, 255), 2, cv::LINE_AA);
            cv::putText(frame, cv::format("ELBOW EXTENSION: %.1f DEG (LIMIT: %.1f)", alert_val, opts.cfg.max_extension_deg),
                        cv::Point(alert_x + 18, alert_y + 50),
                        cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);

            if (left_alert) {
                left_arm.violation_persist_frames--;
                if (frame_count - left_arm.last_logged_frame > 30) {
                    std::cout << "[VIOLATION] Frame " << frame_count << " LEFT ARM extension: "
                              << std::fixed << std::setprecision(1) << left_arm.violation_val << " deg" << std::endl;
                    left_arm.last_logged_frame = frame_count;
                }
            }
            if (right_alert) {
                right_arm.violation_persist_frames--;
                if (frame_count - right_arm.last_logged_frame > 30) {
                    std::cout << "[VIOLATION] Frame " << frame_count << " RIGHT ARM extension: "
                              << std::fixed << std::setprecision(1) << right_arm.violation_val << " deg" << std::endl;
                    right_arm.last_logged_frame = frame_count;
                }
            }
        }

        cv::putText(frame, "[SPACE] Pause  |  [ESC] Exit", cv::Point(28, 192),
                    cv::FONT_HERSHEY_SIMPLEX, 0.43, cv::Scalar(200, 200, 200), 1, cv::LINE_AA);

        if (csv_file.is_open()) {
            csv_file << frame_count << "," << std::fixed << std::setprecision(3) << (frame_count / fps) << ","
                     << (match.detection_index != -1 ? 1 : 0) << "," << match.track_id << ","
                     << bowler_conf << ","
                     << (left_valid ? 1 : 0) << "," << (left_arm.window_active ? 1 : 0) << ","
                     << left_arm.smoothed_angle << "," << left_arm.min_angle << "," << left_arm.max_extension << ","
                     << (right_valid ? 1 : 0) << "," << (right_arm.window_active ? 1 : 0) << ","
                     << right_arm.smoothed_angle << "," << right_arm.min_angle << "," << right_arm.max_extension << "\n";
        }

        if (writer.isOpened()) {
            writer.write(frame);
        }

        if (!headless_mode) {
            try {
                cv::imshow(window_name, frame);
                const int key = cv::waitKey(is_paused ? 100 : delay);
                if (key == 27) break;
                if (key == 32) is_paused = !is_paused;
            } catch (const cv::Exception&) {
                headless_mode = true;
            }
        } else if (frame_count % 60 == 0) {
            std::cout << "Processed " << frame_count << " frames..." << std::endl;
        }
    }

    cap.release();
    if (writer.isOpened()) writer.release();
    if (csv_file.is_open()) csv_file.close();
    if (!opts.json_path.empty()) {
        std::ofstream json_file(opts.json_path);
        if (json_file.is_open()) {
            json_file << std::fixed << std::setprecision(2)
                      << "{\n"
                      << "  \"video_path\": \"" << opts.video_path << "\",\n"
                      << "  \"model_path\": \"" << opts.model_path << "\",\n"
                      << "  \"total_frames\": " << frame_count << ",\n"
                      << "  \"fps\": " << fps << ",\n"
                      << "  \"threshold_deg\": " << opts.cfg.max_extension_deg << ",\n"
                      << "  \"left_arm_peak_extension_deg\": " << left_arm.peak_extension_session << ",\n"
                      << "  \"left_arm_violation_events\": " << left_arm.violation_events << ",\n"
                      << "  \"right_arm_peak_extension_deg\": " << right_arm.peak_extension_session << ",\n"
                      << "  \"right_arm_violation_events\": " << right_arm.violation_events << "\n"
                      << "}\n";
            std::cout << "Exported JSON summary: " << opts.json_path << std::endl;
        } else {
            std::cerr << "Warning: Could not open JSON output: " << opts.json_path << std::endl;
        }
    }
    if (!headless_mode) cv::destroyAllWindows();

    std::cout << "\n=== Session Summary ===" << std::endl;
    std::cout << "Total Frames Processed : " << frame_count << std::endl;
    std::cout << "Left Arm Peak Ext (deg): " << std::fixed << std::setprecision(1) << left_arm.peak_extension_session
              << " (Violations: " << left_arm.violation_events << ")" << std::endl;
    std::cout << "Right Arm Peak Ext(deg): " << std::fixed << std::setprecision(1) << right_arm.peak_extension_session
              << " (Violations: " << right_arm.violation_events << ")" << std::endl;
    return 0;
}
