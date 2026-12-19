#ifndef RUNE_GEOMETRY_CPP_GEOMETRY_HPP
#define RUNE_GEOMETRY_CPP_GEOMETRY_HPP

#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

namespace rune_geometry_cpp
{

using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;
using Quat = Eigen::Quaterniond;
using Intrinsics = std::array<double, 9>;

constexpr double kGravity = 9.81;
constexpr double kBallSpeed = 12.0;
constexpr double kOrbitalR = 0.350;
constexpr double kHubHeight = 0.928;
constexpr double kYawLimit = M_PI / 2.0;
constexpr double kPitchMin = -10.0 * M_PI / 180.0;
constexpr double kPitchMax = 45.0 * M_PI / 180.0;

struct TeamGeometry
{
  Vec3 base;
  double plane_y;
  Vec3 axis;
  Vec3 normal;
  double base_yaw;
  Vec3 forward;
};

inline const Vec3 & cameraOffset()
{
  static const Vec3 v(0.0, 0.036, 0.075);
  return v;
}
inline const Vec3 & muzzleOffset()
{
  static const Vec3 v(0.0, 0.095, 0.0);
  return v;
}
inline const Vec3 & pitchPivotOffset()
{
  static const Vec3 v(0.0, 0.0, 0.145);
  return v;
}
inline const Mat3 & rosInPl()
{
  static const Mat3 r = (Mat3() << 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0).finished();
  return r;
}

inline TeamGeometry geometryInit(const std::string & side)
{
  if (side == "blue") {
    return TeamGeometry{Vec3(0.0, -2.07, 0.495), -0.116,
      Vec3(0.0, 0.0, kHubHeight), Vec3(0.0, -1.0, 0.0), 0.0,
      Vec3(0.0, 1.0, 0.0)};
  }
  if (side == "red") {
    return TeamGeometry{Vec3(0.0, 2.07, 0.495), 0.116,
      Vec3(0.0, 0.0, kHubHeight), Vec3(0.0, 1.0, 0.0), M_PI,
      Vec3(0.0, -1.0, 0.0)};
  }
  throw std::runtime_error("unknown side: " + side);
}

inline double wrapPi(double angle)
{
  return std::fmod(angle + M_PI, 2.0 * M_PI) - M_PI;
}

inline Mat3 rotZ(double angle)
{
  const double s = std::sin(angle), c = std::cos(angle);
  return (Mat3() << c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0).finished();
}

inline Mat3 rotX(double angle)
{
  const double s = std::sin(angle), c = std::cos(angle);
  return (Mat3() << 1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c).finished();
}

struct CameraPose
{
  Vec3 position;
  double yaw;
  double pitch;
  Mat3 rotation;
};

inline Vec3 pitchLinkOrigin(const std::string & side, double yaw, double pitch)
{
  const auto g = geometryInit(side);
  const Vec3 pivot = g.base + pitchPivotOffset();
  const Mat3 rotation = rotZ(g.base_yaw + yaw) * rotX(pitch);
  return pivot + rotation * (g.base - pivot);
}

inline CameraPose cameraPose(const std::string & side, double yaw, double pitch)
{
  const auto g = geometryInit(side);
  const Mat3 rotation = rotZ(g.base_yaw + yaw) * rotX(pitch);
  const Vec3 position = pitchLinkOrigin(side, yaw, pitch) + rotation * cameraOffset();
  return CameraPose{position, yaw, pitch, rotation * rosInPl()};
}

inline bool pixelRay(double u, double v, const Intrinsics & k, Vec3 & ray)
{
  const double fx = k[0], fy = k[4], cx = k[2], cy = k[5];
  if (fx <= 0.0 || fy <= 0.0) {
    return false;
  }
  ray = Vec3((u - cx) / fx, (v - cy) / fy, 1.0);
  ray.normalize();
  return true;
}

inline bool rayPlane(const CameraPose & cam, const Vec3 & direction,
  double plane_y, Vec3 & out, double min_t = 1.0, double max_t = 20.0)
{
  if (std::abs(direction[1]) < 1e-9) {
    return false;
  }
  const double t = (plane_y - cam.position[1]) / direction[1];
  if (t < min_t || t > max_t) {
    return false;
  }
  out = cam.position + t * direction;
  return true;
}

inline bool pixelToPlane(double u, double v, const Intrinsics & k,
  const std::string & side, double yaw, double pitch, Vec3 & out)
{
  const auto cam = cameraPose(side, yaw, pitch);
  Vec3 ray;
  if (!pixelRay(u, v, k, ray)) {
    return false;
  }
  return rayPlane(cam, cam.rotation * ray, geometryInit(side).plane_y, out);
}

inline bool worldToPixel(const Vec3 & point, const Intrinsics & k,
  const std::string & side, double yaw, double pitch,
  double & u, double & v, double & depth)
{
  const auto cam = cameraPose(side, yaw, pitch);
  const Vec3 local = cam.rotation.transpose() * (point - cam.position);
  depth = local[2];
  if (depth < 1e-6) {
    return false;
  }
  u = k[2] + k[0] * local[0] / depth;
  v = k[5] + k[4] * local[1] / depth;
  return true;
}

inline Vec3 targetPoint(const std::string & side, double theta)
{
  const auto g = geometryInit(side);
  return Vec3(g.axis[0] + kOrbitalR * std::cos(theta),
    g.plane_y,
    g.axis[2] + kOrbitalR * std::sin(theta));
}

inline double pointToTheta(const std::string & side, const Vec3 & point)
{
  const auto g = geometryInit(side);
  return std::atan2(point[2] - g.axis[2], point[0] - g.axis[0]);
}

inline Quat targetQuaternion(const std::string & side, double theta)
{
  const auto g = geometryInit(side);
  const Vec3 x_axis(std::cos(theta), 0.0, std::sin(theta));
  const Vec3 z_axis = g.normal;
  Vec3 y_axis = z_axis.cross(x_axis);
  if (y_axis.norm() > 1e-12) {
    y_axis.normalize();
  }
  Mat3 rotation;
  rotation.col(0) = x_axis;
  rotation.col(1) = y_axis;
  rotation.col(2) = z_axis;
  return Quat(rotation).normalized();
}

inline double yawFromDeltaNoair(const std::string & side, double dx, double dy)
{
  const auto g = geometryInit(side);
  const double fx = g.forward[0], fy = g.forward[1];
  return std::atan2(fx * dy - fy * dx, fx * dx + fy * dy);
}

inline double pitchFromDeltaNoair(double horizontal, double dz, double speed)
{
  if (speed <= 0.0) {
    throw std::runtime_error("speed must be positive");
  }
  if (horizontal < 1e-6) {
    return dz > 0.0 ? kPitchMax : kPitchMin;
  }
  auto heightError = [&](double theta) {
      const double c = std::cos(theta);
      return horizontal * std::tan(theta)
             - 0.5 * kGravity * horizontal * horizontal / (speed * speed * c * c) - dz;
    };
  double lo = kPitchMin, hi = kPitchMax;
  if (heightError(lo) > 0.0) {return lo;}
  if (heightError(hi) < 0.0) {return hi;}
  for (int i = 0; i < 60; ++i) {
    const double mid = 0.5 * (lo + hi);
    if (heightError(mid) < 0.0) {lo = mid;} else {hi = mid;}
  }
  return 0.5 * (lo + hi);
}

inline Vec3 muzzlePosition(const std::string & side, double yaw, double pitch)
{
  const auto g = geometryInit(side);
  const Mat3 r_pl = rotZ(g.base_yaw + yaw) * rotX(pitch);
  return pitchLinkOrigin(side, yaw, pitch) + r_pl * muzzleOffset();
}

inline void aimAt(const std::string & side, const Vec3 & point, double speed,
  double yaw0, double pitch0, double & yaw, double & pitch, int iterations = 3)
{
  yaw = yaw0;
  pitch = pitch0;
  for (int i = 0; i < std::max(1, iterations); ++i) {
    const Vec3 muzzle = muzzlePosition(side, yaw, pitch);
    const Vec3 delta = point - muzzle;
    yaw = yawFromDeltaNoair(side, delta[0], delta[1]);
    const double horizontal = std::hypot(delta[0], delta[1]);
    pitch = pitchFromDeltaNoair(horizontal, delta[2], speed);
  }
  yaw = std::max(-kYawLimit, std::min(kYawLimit, yaw));
  pitch = std::max(kPitchMin, std::min(kPitchMax, pitch));
}

inline double flightTimeNoair(const std::string & side, const Vec3 & point,
  double speed = kBallSpeed)
{
  const auto g = geometryInit(side);
  const Vec3 muzzle = g.base + muzzleOffset();
  const double horizontal = std::hypot(point[0] - muzzle[0], point[1] - muzzle[1]);
  return std::max(0.0, horizontal / std::max(speed, 1e-6));
}

}  // namespace rune_geometry_cpp

#endif  // RUNE_GEOMETRY_CPP_GEOMETRY_HPP
