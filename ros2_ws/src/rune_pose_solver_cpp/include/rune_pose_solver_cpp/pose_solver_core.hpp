#ifndef RUNE_POSE_SOLVER_CPP_POSE_SOLVER_CORE_HPP
#define RUNE_POSE_SOLVER_CPP_POSE_SOLVER_CORE_HPP

#include <optional>
#include <string>
#include "rune_geometry_cpp/geometry.hpp"

namespace rune_pose_solver_cpp
{

struct AimSolution
{
  double theta;
  rune_geometry_cpp::Vec3 target;
  Eigen::Quaterniond orientation;
  double aim_yaw;
  double aim_pitch;
  double delta_yaw;
  double delta_pitch;
};

inline std::optional<AimSolution> solveAim(double pixel_u, double pixel_v,
  const rune_geometry_cpp::Intrinsics & k, const std::string & side,
  double current_yaw, double current_pitch, double ball_speed)
{
  rune_geometry_cpp::Vec3 point;
  if (!rune_geometry_cpp::pixelToPlane(pixel_u, pixel_v, k, side,
      current_yaw, current_pitch, point)) {
    return std::nullopt;
  }
  const double theta = rune_geometry_cpp::pointToTheta(side, point);
  const auto target = rune_geometry_cpp::targetPoint(side, theta);
  const auto orientation = rune_geometry_cpp::targetQuaternion(side, theta);
  double aim_yaw = 0.0, aim_pitch = 0.0;
  rune_geometry_cpp::aimAt(side, target, ball_speed, current_yaw, current_pitch,
    aim_yaw, aim_pitch, 3);
  return AimSolution{theta, target, orientation, aim_yaw, aim_pitch,
    rune_geometry_cpp::wrapPi(aim_yaw - current_yaw), aim_pitch - current_pitch};
}

}  // namespace rune_pose_solver_cpp

#endif  // RUNE_POSE_SOLVER_CPP_POSE_SOLVER_CORE_HPP
