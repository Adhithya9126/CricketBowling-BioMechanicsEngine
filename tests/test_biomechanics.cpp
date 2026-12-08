#include "biomechanics.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

#define TEST_CHECK(cond)                                                                          \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            std::cerr << "TEST FAILED at line " << __LINE__ << ": " << #cond << std::endl;        \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (false)

namespace {

void test_elbow_angle_geometry() {
    // 180 deg straight arm
    const float straight = biomech::calculate_elbow_angle({0.0f, 0.0f}, {0.0f, 50.0f}, {0.0f, 100.0f});
    TEST_CHECK(std::abs(straight - 180.0f) < 1e-3f);

    // 90 deg bent arm
    const float right_angle = biomech::calculate_elbow_angle({0.0f, 0.0f}, {0.0f, 50.0f}, {50.0f, 50.0f});
    TEST_CHECK(std::abs(right_angle - 90.0f) < 1e-3f);

    // Degenerate zero-length vector returns neutral 180
    const float degenerate = biomech::calculate_elbow_angle({10.0f, 10.0f}, {10.0f, 10.0f}, {20.0f, 20.0f});
    TEST_CHECK(std::abs(degenerate - 180.0f) < 1e-3f);
}

void test_letterbox_round_trip() {
    cv::Mat img(1080, 1920, CV_8UC3, cv::Scalar(0, 0, 0));
    biomech::LetterboxInfo info;
    cv::Mat padded = biomech::letterbox_image(img, info, cv::Size(640, 640));

    TEST_CHECK(padded.cols == 640 && padded.rows == 640);
    TEST_CHECK(std::abs(info.scale - (640.0f / 1920.0f)) < 1e-5f);
    TEST_CHECK(info.pad_x == 0);
    TEST_CHECK(info.pad_y == 140); // (640 - 360) / 2

    const cv::Point2f mapped = biomech::map_point_from_letterbox({320.0f, 320.0f}, info);
    TEST_CHECK(std::abs(mapped.x - 960.0f) < 1.0f);
    TEST_CHECK(std::abs(mapped.y - 540.0f) < 1.0f);
}

void test_subject_tracker_prevents_identity_jump() {
    biomech::BiomechanicsConfig cfg;
    biomech::SubjectTracker tracker;

    biomech::PoseDetection bowler;
    bowler.box = cv::Rect2f(500.0f, 300.0f, 120.0f, 300.0f);
    bowler.confidence = 0.85f;

    biomech::PoseDetection umpire;
    umpire.box = cv::Rect2f(100.0f, 320.0f, 100.0f, 260.0f);
    umpire.confidence = 0.80f;

    auto m1 = tracker.update({bowler, umpire}, 1920, 1080, cfg);
    TEST_CHECK(m1.detection_index == 0);
    TEST_CHECK(m1.track_id == 1);
    TEST_CHECK(m1.track_reset);

    // Frame 2: umpire box grows larger than bowler, bowler moves slightly
    bowler.box = cv::Rect2f(510.0f, 305.0f, 118.0f, 298.0f);
    umpire.box = cv::Rect2f(95.0f, 315.0f, 160.0f, 340.0f);

    auto m2 = tracker.update({umpire, bowler}, 1920, 1080, cfg);
    TEST_CHECK(m2.detection_index == 1); // Locked onto bowler, NOT umpire!
    TEST_CHECK(m2.track_id == 1);
    TEST_CHECK(!m2.track_reset);
}

void test_icc_legal_vs_illegal_action() {
    biomech::BiomechanicsConfig cfg;
    cfg.smoothing_alpha = 1.0f; // Disable smoothing for exact deterministic threshold check
    cfg.min_window_frames = 3;
    cfg.max_extension_deg = 15.0f;

    const float torso_scale = 100.0f;

    biomech::ArmState legal_arm{"LEFT"};
    // Wrist above shoulder (y=100 < y=200), angle goes ~153 -> ~160 -> ~166 (extension ~13 deg <= 15)
    biomech::update_arm_state(legal_arm, true, {200, 200}, {200, 150}, {175, 100}, torso_scale, 30.0, cfg);
    biomech::update_arm_state(legal_arm, true, {200, 200}, {200, 150}, {182, 100}, torso_scale, 30.0, cfg);
    biomech::update_arm_state(legal_arm, true, {200, 200}, {200, 150}, {188, 100}, torso_scale, 30.0, cfg);
    TEST_CHECK(legal_arm.window_active);
    TEST_CHECK(!legal_arm.violation_triggered);
    TEST_CHECK(legal_arm.violation_events == 0);

    biomech::ArmState illegal_arm{"RIGHT"};
    // ~90 deg -> ~122 deg -> ~156 deg (> 15 deg extension with realistic inter-frame steps)
    biomech::update_arm_state(illegal_arm, true, {200, 200}, {200, 150}, {150, 150}, torso_scale, 30.0, cfg);
    biomech::update_arm_state(illegal_arm, true, {200, 200}, {200, 150}, {158, 120}, torso_scale, 30.0, cfg);
    biomech::update_arm_state(illegal_arm, true, {200, 200}, {200, 150}, {180, 105}, torso_scale, 30.0, cfg);
    TEST_CHECK(illegal_arm.violation_triggered);
    TEST_CHECK(illegal_arm.violation_events == 1);
    TEST_CHECK(illegal_arm.max_extension > 15.0f);
}

void test_spike_and_foreshortening_rejection() {
    biomech::BiomechanicsConfig cfg;
    cfg.smoothing_alpha = 0.5f;
    cfg.max_angle_jump_deg = 55.0f;
    cfg.min_bone_torso_ratio = 0.12f;

    const float torso_scale = 100.0f;

    biomech::ArmState arm{"RIGHT"};
    // Frame 1: ~170 deg (wrist above shoulder)
    biomech::update_arm_state(arm, true, {200, 200}, {200, 150}, {191, 100}, torso_scale, 30.0, cfg);
    // Frame 2: sudden keypoint swap glitch -> 90 deg (jump > 55 deg), should be rejected!
    biomech::update_arm_state(arm, true, {200, 200}, {200, 150}, {150, 150}, torso_scale, 30.0, cfg);
    // Frame 3: severely foreshortened forearm (< 12 px for torso_scale=100), should be rejected!
    biomech::update_arm_state(arm, true, {200, 200}, {200, 150}, {202, 148}, torso_scale, 30.0, cfg);
    TEST_CHECK(arm.window_frames == 1);
    TEST_CHECK(arm.max_extension == 0.0f);
}

} // namespace

int main() {
    test_elbow_angle_geometry();
    test_letterbox_round_trip();
    test_subject_tracker_prevents_identity_jump();
    test_icc_legal_vs_illegal_action();
    test_spike_and_foreshortening_rejection();
    std::cout << "All C++ biomechanics unit tests passed!" << std::endl;
    return 0;
}
