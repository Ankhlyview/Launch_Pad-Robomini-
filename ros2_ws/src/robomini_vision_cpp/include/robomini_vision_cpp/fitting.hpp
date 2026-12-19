#ifndef ROBOMINI_VISION_CPP_FITTING_HPP
#define ROBOMINI_VISION_CPP_FITTING_HPP

#include <Eigen/Dense>
#include <array>
#include <deque>
#include <optional>
#include <string>
#include <vector>

#include "rune_detection_cpp/detection.hpp"
#include "rune_geometry_cpp/geometry.hpp"
#include "robomini_vision_cpp/my_ekf.hpp"

namespace robomini_vision_cpp
{

struct Fitting
{
  Fitting(const std::string & side, int mode,
    const std::vector<double> & ekf_q,
    double ekf_r = 1e-2, double init_seconds = 2.5,
    double transpose_time = 0.05,
    std::optional<double> ekf_a0 = std::nullopt,
    std::optional<double> ekf_w0 = std::nullopt,
    bool rotating = true,
    int length = 60, int min_length = 20);

  void setK(const std::array<double, 9> & k);
  std::optional<double> getValue(const cv::Mat & img, double yaw, double pitch,
    std::optional<double> stamp);
  bool tryInitEKF();
  bool initEKF();
  std::optional<double> predict(double delta, bool is_only = false);
  std::optional<double> runEKF(double delta);
  double Omega(double delta) const;

  double windowSpan() const;
  double recentSpan(double seconds = 0.5) const;
  double deltaTheta(double theta, double ptheta) const;
  void changeDeltaAngle(double theta, double ptheta);
  void clipState();
  Eigen::Matrix4d fitCovariance(const std::vector<double> & ts,
    const std::vector<double> & zu,
    double a0, double w0, double lam0, double sig_theta) const;

  int mode;
  std::string side;
  int length;
  int min_length;
  double init_seconds;
  double min_init_samples;
  double theta_sign{-1.0};
  std::array<double, 9> k{};
  bool have_k{false};

  double origin_time{-1.0};
  double reset_gap{0.5};
  double transpose_time{0.05};

  std::deque<double> window_theta;
  std::deque<double> window_time;
  std::vector<rune_detection_cpp::Blade> last_blades;

  bool x_valid{false};
  Eigen::Vector4d X{Eigen::Vector4d::Zero()};
  Eigen::Matrix4d P{Eigen::Matrix4d::Identity()};
  bool ekf_ready{false};
  bool static_mode{false};
  bool rotating{true};

  std::optional<double> first_seen;
  double init_elapsed{0.0};
  double now{0.0};
  double ptime{0.0};
  double ptheta{0.0};
  double pred_theta{0.0};
  double Z{114.0};
  bool have_z{false};
  double delta_angle{0.0};
  std::optional<double> ekf_a0;
  std::optional<double> ekf_w0;

  double ekf_r;
  EKFofBuff ekf;
  rune_detection_cpp::Detect detect;

  static constexpr double kStep = 2.0 * M_PI / 5.0;
};

}  // namespace robomini_vision_cpp

#endif  // ROBOMINI_VISION_CPP_FITTING_HPP
