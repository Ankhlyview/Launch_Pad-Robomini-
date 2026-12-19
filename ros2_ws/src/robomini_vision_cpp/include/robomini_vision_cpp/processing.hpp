#ifndef ROBOMINI_VISION_CPP_PROCESSING_HPP
#define ROBOMINI_VISION_CPP_PROCESSING_HPP

#include <Eigen/Geometry>
#include <opencv2/opencv.hpp>
#include <optional>
#include <string>
#include <vector>

#include "robomini_vision_cpp/fitting.hpp"
#include "rune_geometry_cpp/geometry.hpp"

namespace robomini_vision_cpp
{

struct VisionUpdate
{
  double yaw{0.0};
  double pitch{0.0};
  int mode{1};
  bool fire{false};
  bool has_target{false};
  rune_geometry_cpp::Vec3 target{0.0, 0.0, 0.0};
  double theta{0.0};
  Eigen::Quaterniond orientation{1.0, 0.0, 0.0, 0.0};
  std::string state;
  cv::Mat debug;
  std::optional<std::string> event;
  std::optional<double> obs_theta;
  std::optional<double> pred_now;
  std::optional<double> horizon;
};

class RuneProcessor
{
public:
  RuneProcessor(const std::string & side, int mode, double ball_speed,
    double lead_ls, double lead_ekf, double ekf_init_seconds,
    double ekf_settle_seconds, double stable_seconds,
    double lost_grace_seconds, double track_tolerance, bool fire,
    double fire_tolerance, int window, int min_length, double ekf_r,
    std::optional<double> ekf_a0, std::optional<double> ekf_w0,
    const std::string & rune_mode, const std::vector<double> & ekf_q,
    double fixed_pred_time, double transpose_time,
    double target_timeout_seconds, bool debug);

  std::optional<VisionUpdate> update(const cv::Mat & image,
    const rune_geometry_cpp::Intrinsics & k, double yaw, double pitch,
    std::optional<double> stamp = std::nullopt);

  Fitting fit;

private:
  rune_geometry_cpp::Vec3 centerTarget() const;
  std::optional<std::string> event(const std::string & state);
  cv::Mat draw(const cv::Mat & image, const std::string & state) const;
  void resetLock();
  void resetAttempt();
  void startTargetAttempt(double now);
  bool targetSwitched(const std::optional<double> & obs_theta);
  bool targetTimedOut(double now) const;
  std::optional<VisionUpdate> waitingUpdate(const cv::Mat & image,
    double yaw, double pitch);
  std::optional<double> obsTheta() const;
  std::optional<double> predNow();
  void annotate(VisionUpdate & upd, std::optional<double> horizon = std::nullopt);
  std::optional<VisionUpdate> centerUpdate(const cv::Mat & image,
    double yaw, double pitch, const std::string & state);
  VisionUpdate moveUpdate(const cv::Mat & image, double yaw, double pitch, double now);
  VisionUpdate trackUpdate(const cv::Mat & image, double yaw, double pitch, double now);

  std::string side_;
  int mode_;
  double ball_speed_;
  double lead_ls_;
  double lead_ekf_;
  double ekf_init_seconds_;
  std::string rune_mode_;
  double ekf_settle_seconds_;
  double stable_seconds_;
  double lost_grace_seconds_;
  double track_tolerance_;
  bool fire_enabled_;
  double fire_tolerance_;
  bool debug_enabled_;
  double fixed_pred_time_;
  double target_timeout_seconds_;

  std::optional<double> stable_since;
  std::optional<double> ekf_ready_at;
  std::optional<double> last_theta;
  std::string last_state;
  std::optional<double> last_seen;
  std::optional<VisionUpdate> last_update;

  bool have_target_{false};
  std::optional<double> flight_time;
  std::optional<double> pred_stable_since;

  std::optional<double> target_start_time;
  bool target_has_fired_{false};
  bool waiting_next_target_{false};
  std::optional<double> last_obs_theta;
};

}  // namespace robomini_vision_cpp

#endif  // ROBOMINI_VISION_CPP_PROCESSING_HPP
