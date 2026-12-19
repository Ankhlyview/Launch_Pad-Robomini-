#include "robomini_vision_cpp/processing.hpp"

#include "rune_detection_cpp/detection.hpp"
#include "rune_geometry_cpp/geometry.hpp"

#include <algorithm>
#include <cmath>

namespace robomini_vision_cpp
{

RuneProcessor::RuneProcessor(const std::string & side, int mode, double ball_speed,
  double lead_ls, double lead_ekf, double ekf_init_seconds,
  double ekf_settle_seconds, double stable_seconds, double lost_grace_seconds,
  double track_tolerance, bool fire, double fire_tolerance, int window,
  int min_length, double ekf_r, std::optional<double> ekf_a0,
  std::optional<double> ekf_w0, const std::string & rune_mode,
  const std::vector<double> & ekf_q, double fixed_pred_time,
  double transpose_time, double target_timeout_seconds, bool debug)
: fit(side, mode, ekf_q, ekf_r, ekf_init_seconds, transpose_time, ekf_a0,
      ekf_w0, rune_mode == "small" || rune_mode == "big", window, min_length)
{
  side_ = side;
  mode_ = mode;
  ball_speed_ = ball_speed;
  lead_ls_ = lead_ls;
  lead_ekf_ = lead_ekf;
  ekf_init_seconds_ = ekf_init_seconds;
  rune_mode_ = rune_mode;
  ekf_settle_seconds_ = ekf_settle_seconds;
  stable_seconds_ = stable_seconds;
  lost_grace_seconds_ = lost_grace_seconds;
  track_tolerance_ = std::max(track_tolerance, fire_tolerance);
  fire_enabled_ = fire;
  fire_tolerance_ = fire_tolerance;
  debug_enabled_ = debug;
  fixed_pred_time_ = fixed_pred_time;
  target_timeout_seconds_ = target_timeout_seconds;
}

rune_geometry_cpp::Vec3 RuneProcessor::centerTarget() const
{
  const auto g = rune_geometry_cpp::geometryInit(side_);
  return rune_geometry_cpp::Vec3(0.0, g.plane_y, rune_geometry_cpp::kHubHeight);
}

std::optional<std::string> RuneProcessor::event(const std::string & state)
{
  if (state != last_state) {
    last_state = state;
    return state;
  }
  return std::nullopt;
}

cv::Mat RuneProcessor::draw(const cv::Mat & image, const std::string & state) const
{
  if (!debug_enabled_ || image.empty()) {return cv::Mat();}
  cv::Mat vis = rune_detection_cpp::drawBlades(image, fit.last_blades);
  cv::putText(vis, state, cv::Point(12, 28), cv::FONT_HERSHEY_SIMPLEX,
    0.7, cv::Scalar(0, 0, 0), 4, cv::LINE_AA);
  cv::putText(vis, state, cv::Point(12, 28), cv::FONT_HERSHEY_SIMPLEX,
    0.7, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
  if (mode_ == 1 && fit.x_valid) {
    const std::string text = "EKF a=" + std::to_string(fit.X[1]).substr(0, 5)
      + " w=" + std::to_string(fit.X[2]).substr(0, 5);
    cv::putText(vis, text, cv::Point(12, 54), cv::FONT_HERSHEY_SIMPLEX,
      0.55, cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
    cv::putText(vis, text, cv::Point(12, 54), cv::FONT_HERSHEY_SIMPLEX,
      0.55, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
  } else if (mode_ == 0) {
    const std::string text = "LS n=" + std::to_string(fit.window_theta.size());
    cv::putText(vis, text, cv::Point(12, 54), cv::FONT_HERSHEY_SIMPLEX,
      0.55, cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
    cv::putText(vis, text, cv::Point(12, 54), cv::FONT_HERSHEY_SIMPLEX,
      0.55, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
  }
  return vis;
}

void RuneProcessor::resetLock()
{
  have_target_ = false;
  flight_time.reset();
  pred_stable_since.reset();
}

void RuneProcessor::resetAttempt()
{
  resetLock();
  stable_since.reset();
  last_theta.reset();
  target_start_time.reset();
  target_has_fired_ = false;
  waiting_next_target_ = false;
  last_obs_theta.reset();
}

void RuneProcessor::startTargetAttempt(double now)
{
  resetLock();
  stable_since.reset();
  last_theta.reset();
  target_start_time = now;
  target_has_fired_ = false;
  waiting_next_target_ = false;
}

bool RuneProcessor::targetSwitched(const std::optional<double> & obs_theta)
{
  if (!obs_theta.has_value()) {return false;}
  if (!last_obs_theta.has_value()) {
    last_obs_theta = *obs_theta;
    return false;
  }
  const double jump = std::abs(rune_geometry_cpp::wrapPi(*obs_theta - *last_obs_theta));
  last_obs_theta = *obs_theta;
  return jump > 0.5 * (2.0 * M_PI / 5.0);
}

bool RuneProcessor::targetTimedOut(double now) const
{
  if (!fire_enabled_ || target_has_fired_ || !target_start_time.has_value()) {
    return false;
  }
  return (now - *target_start_time) >= target_timeout_seconds_;
}

std::optional<double> RuneProcessor::obsTheta() const
{
  if (fit.have_z) {return fit.theta_sign * fit.Z;}
  return std::nullopt;
}

std::optional<double> RuneProcessor::predNow()
{
  if (fit.window_theta.empty()) {return std::nullopt;}
  if (mode_ == 0) {
    return fit.theta_sign * fit.Omega(0.0);
  }
  if (!fit.ekf_ready) {return std::nullopt;}
  const auto v = fit.predict(0.0, true);
  if (!v) {return std::nullopt;}
  return fit.theta_sign * *v;
}

void RuneProcessor::annotate(VisionUpdate & upd, std::optional<double> horizon)
{
  upd.obs_theta = obsTheta();
  upd.pred_now = predNow();
  upd.horizon = horizon;
}

std::optional<VisionUpdate> RuneProcessor::centerUpdate(const cv::Mat & image,
  double yaw, double pitch, const std::string & state)
{
  double yaw_c = 0.0, pitch_c = 0.0;
  rune_geometry_cpp::aimAt(side_, centerTarget(), ball_speed_, yaw, pitch,
    yaw_c, pitch_c, 3);
  VisionUpdate upd;
  upd.yaw = yaw_c;
  upd.pitch = pitch_c;
  upd.mode = 1;
  upd.fire = false;
  upd.has_target = false;
  upd.state = state;
  upd.debug = draw(image, state);
  upd.event = event(state);
  annotate(upd);
  last_update = upd;
  return upd;
}

std::optional<VisionUpdate> RuneProcessor::waitingUpdate(const cv::Mat & image,
  double yaw, double pitch)
{
  if (mode_ == 1) {
    if (fit.ekf_ready) {
      fit.predict(lead_ekf_);
    } else if (fit.tryInitEKF()) {
      ekf_ready_at = fit.now;
    }
  }
  return centerUpdate(image, yaw, pitch, "WAIT_NEXT_TARGET");
}

std::optional<VisionUpdate> RuneProcessor::update(const cv::Mat & image,
  const rune_geometry_cpp::Intrinsics & k, double yaw, double pitch,
  std::optional<double> stamp)
{
  if (image.empty()) {return std::nullopt;}
  fit.setK(k);
  fit.getValue(image, yaw, pitch, stamp);
  const double now = fit.now;
  const bool has_target = fit.have_z && !fit.window_theta.empty();

  if (!has_target) {
    if (mode_ == 1 && fit.ekf_ready && fit.x_valid) {
      try {fit.runEKF(0.0);} catch (const std::exception &) {}
    }
    if (last_seen.has_value() && now - *last_seen <= lost_grace_seconds_ &&
        last_update.has_value()) {
      pred_stable_since.reset();
      stable_since.reset();
      VisionUpdate upd;
      upd.yaw = last_update->yaw;
      upd.pitch = last_update->pitch;
      upd.mode = 1;
      upd.fire = false;
      upd.has_target = false;
      upd.state = "HOLD";
      upd.debug = draw(image, "HOLD");
      upd.event = event("HOLD");
      last_update = upd;
      return upd;
    }
    stable_since.reset();
    last_theta.reset();
    last_seen.reset();
    resetAttempt();
    return centerUpdate(image, yaw, pitch, "LOST->CENTER");
  }

  last_seen = now;
  const auto obs = obsTheta();
  const bool switched = targetSwitched(obs);
  if (switched || !target_start_time.has_value()) {startTargetAttempt(now);}
  if (waiting_next_target_) {return waitingUpdate(image, yaw, pitch);}
  if (targetTimedOut(now)) {
    waiting_next_target_ = true;
    resetLock();
    return waitingUpdate(image, yaw, pitch);
  }

  if (mode_ == 1 && !fit.ekf_ready) {
    if (fit.tryInitEKF()) {
      ekf_ready_at = now;
      auto upd = centerUpdate(image, yaw, pitch, "EKF_INIT_DONE");
      if (upd) {
        upd->event = "EKF init done: a=" + std::to_string(fit.X[1])
          + " w=" + std::to_string(fit.X[2]) + " lambda=" + std::to_string(fit.X[3]);
      }
      return upd;
    }
    return centerUpdate(image, yaw, pitch, "EKF_INIT");
  }

  if (have_target_ && flight_time.has_value()) {
    return moveUpdate(image, yaw, pitch, now);
  }
  return trackUpdate(image, yaw, pitch, now);
}

VisionUpdate RuneProcessor::moveUpdate(const cv::Mat & image, double yaw,
  double pitch, double now)
{
  std::optional<double> theta_model = (mode_ == 0)
    ? fit.predict(lead_ls_) : fit.predict(lead_ekf_);
  if (!theta_model) {
    pred_stable_since.reset();
    return *centerUpdate(image, yaw, pitch, "WAIT_PREDICTION");
  }
  const double real_theta = fit.theta_sign * *theta_model;
  auto target = rune_geometry_cpp::targetPoint(side_, real_theta);
  std::optional<double> jump;
  if (last_theta.has_value()) {
    jump = std::abs(rune_geometry_cpp::wrapPi(real_theta - *last_theta));
  }
  last_theta = real_theta;
  if (jump.has_value() && *jump > 0.5 * (2.0 * M_PI / 5.0)) {
    resetLock();
    stable_since.reset();
    return *centerUpdate(image, yaw, pitch, "LOST->CENTER");
  }

  flight_time = rune_geometry_cpp::flightTimeNoair(side_, target, ball_speed_)
    + fixed_pred_time_;
  std::optional<double> theta_target = (mode_ == 0)
    ? fit.predict(*flight_time) : fit.predict(*flight_time, true);
  if (!theta_target) {theta_target = theta_model;}
  const double real_target = fit.theta_sign * *theta_target;
  target = rune_geometry_cpp::targetPoint(side_, real_target);
  double yaw_n = 0.0, pitch_n = 0.0;
  rune_geometry_cpp::aimAt(side_, target, ball_speed_, yaw, pitch, yaw_n, pitch_n, 3);

  const double err_yaw = rune_geometry_cpp::wrapPi(yaw_n - yaw);
  const double err_pitch = pitch_n - pitch;
  const bool aligned = std::abs(err_yaw) < track_tolerance_ &&
    std::abs(err_pitch) < track_tolerance_;
  bool stable = false;
  if (aligned) {
    if (!pred_stable_since.has_value()) {pred_stable_since = now;}
    stable = (now - *pred_stable_since) >= stable_seconds_;
  } else {
    pred_stable_since.reset();
  }
  const bool fire = fire_enabled_ && stable;
  if (fire) {target_has_fired_ = true;}
  const std::string state = fire ? "FIRE" : "STACK";
  VisionUpdate upd;
  upd.yaw = yaw_n;
  upd.pitch = pitch_n;
  upd.mode = fire ? 2 : 1;
  upd.fire = fire;
  upd.has_target = true;
  upd.target = target;
  upd.theta = real_target;
  upd.orientation = rune_geometry_cpp::targetQuaternion(side_, real_target);
  upd.state = state;
  upd.debug = draw(image, state);
  upd.event = event(state);
  annotate(upd, *flight_time);
  last_update = upd;
  return upd;
}

VisionUpdate RuneProcessor::trackUpdate(const cv::Mat & image, double yaw,
  double pitch, double now)
{
  bool track_ready = true;
  std::optional<double> theta_model;
  if (mode_ == 0) {
    if (static_cast<int>(fit.window_theta.size()) < fit.min_length) {
      track_ready = false;
      theta_model = fit.window_theta.back();
    } else {
      theta_model = fit.predict(lead_ls_);
    }
  } else {
    const bool settled = ekf_ready_at.has_value() &&
      (now - *ekf_ready_at >= ekf_settle_seconds_);
    track_ready = settled;
    theta_model = fit.predict(lead_ekf_);
  }
  if (!theta_model) {
    stable_since.reset();
    return *centerUpdate(image, yaw, pitch, "WAIT_PREDICTION");
  }
  const double real_theta = fit.theta_sign * *theta_model;
  auto target = rune_geometry_cpp::targetPoint(side_, real_theta);
  double yaw_c = 0.0, pitch_c = 0.0;
  rune_geometry_cpp::aimAt(side_, target, ball_speed_, yaw, pitch, yaw_c, pitch_c, 3);
  if (last_theta.has_value()) {
    if (std::abs(rune_geometry_cpp::wrapPi(real_theta - *last_theta)) >
      0.5 * (2.0 * M_PI / 5.0)) {
      stable_since.reset();
    }
  }
  last_theta = real_theta;
  const double err_yaw = rune_geometry_cpp::wrapPi(yaw_c - yaw);
  const double err_pitch = pitch_c - pitch;
  const bool aligned = std::abs(err_yaw) < track_tolerance_ &&
    std::abs(err_pitch) < track_tolerance_;
  bool stable = false;
  if (track_ready && aligned) {
    if (!stable_since.has_value()) {stable_since = now;}
    stable = (now - *stable_since) >= stable_seconds_;
  } else {
    stable_since.reset();
  }

  if (!stable) {
    const std::string state = track_ready ? "TRACK"
      : (mode_ == 1 ? "EKF_SETTLE" : "LS_WARMUP");
    VisionUpdate upd;
    upd.yaw = yaw_c;
    upd.pitch = pitch_c;
    upd.mode = 1;
    upd.fire = false;
    upd.has_target = true;
    upd.target = target;
    upd.theta = real_theta;
    upd.orientation = rune_geometry_cpp::targetQuaternion(side_, real_theta);
    upd.state = state;
    upd.debug = draw(image, state);
    upd.event = event(state);
    annotate(upd, mode_ == 0 ? lead_ls_ : lead_ekf_);
    last_update = upd;
    return upd;
  }

  const double flight = rune_geometry_cpp::flightTimeNoair(side_, target, ball_speed_);
  const double pred_time = std::max(0.0, flight) + fixed_pred_time_;
  flight_time = flight + fixed_pred_time_;
  std::optional<double> theta_target = (mode_ == 0)
    ? fit.predict(pred_time) : fit.predict(pred_time, true);
  if (!theta_target) {theta_target = theta_model;}
  const double real_target = fit.theta_sign * *theta_target;
  const auto target_pred = rune_geometry_cpp::targetPoint(side_, real_target);
  double yaw_n = 0.0, pitch_n = 0.0;
  rune_geometry_cpp::aimAt(side_, target_pred, ball_speed_, yaw, pitch,
    yaw_n, pitch_n, 3);
  have_target_ = true;
  pred_stable_since.reset();
  VisionUpdate upd;
  upd.yaw = yaw_n;
  upd.pitch = pitch_n;
  upd.mode = 1;
  upd.fire = false;
  upd.has_target = true;
  upd.target = target_pred;
  upd.theta = real_target;
  upd.orientation = rune_geometry_cpp::targetQuaternion(side_, real_target);
  upd.state = "STACK";
  upd.debug = draw(image, "STACK");
  upd.event = event("STACK");
  annotate(upd, pred_time);
  last_update = upd;
  return upd;
}

}  // namespace robomini_vision_cpp
