#ifndef ROBOMINI_VISION_CPP_MY_EKF_HPP
#define ROBOMINI_VISION_CPP_MY_EKF_HPP

#include <Eigen/Dense>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace robomini_vision_cpp
{
using Vec4 = Eigen::Vector4d;
using Mat4 = Eigen::Matrix4d;

class EKFofBuff
{
public:
  explicit EKFofBuff(double R = 1e-4, const std::vector<double> & q = {1e-8, 1e-8, 1e-8, 1e-8})
  : R_(R)
  {
    if (q.size() != 4) {throw std::runtime_error("q must have 4 entries");}
    Q_ = Eigen::Matrix4d::Zero();
    for (int i = 0; i < 4; ++i) {Q_(i, i) = q[i];}
    H_ << 1.0, 0.0, 0.0, 0.0;
  }

  static double wrap(double u) {return std::fmod(u + M_PI, 2.0 * M_PI) - M_PI;}
  double k0() const {return K0_;}

  Vec4 f(const Vec4 & X, double pt, double t) const
  {
    const double theta = X[0], a = X[1], w = X[2], lam = X[3];
    const double dt = t - pt;
    Vec4 out = X;
    if (std::abs(w) < 1e-9) {
      out[0] = theta + (K0_ - a) * dt + a * std::sin(lam) * dt;
    } else {
      out[0] = theta + (K0_ - a) * dt
        + a * (std::cos(w * pt + lam) - std::cos(w * t + lam)) / w;
    }
    return out;
  }

  Mat4 jacobian(const Vec4 & X, double pt, double t) const
  {
    const double a = X[1], w = X[2], lam = X[3];
    const double dt = t - pt;
    Mat4 F = Mat4::Identity();
    if (std::abs(w) < 1e-9) {
      const double c = std::cos(lam);
      F(0, 1) = -dt + std::sin(lam) * dt;
      F(0, 2) = 0.5 * a * dt * dt * c;
      F(0, 3) = a * dt * c;
    } else {
      const double phi_p = w * pt + lam, phi_t = w * t + lam;
      const double c_p = std::cos(phi_p), c_t = std::cos(phi_t);
      const double s_p = std::sin(phi_p), s_t = std::sin(phi_t);
      F(0, 1) = -dt + (c_p - c_t) / w;
      F(0, 2) = a * ((t * s_t - pt * s_p) / w - (c_p - c_t) / (w * w));
      F(0, 3) = a * (s_t - s_p) / w;
    }
    F(3, 2) = dt;
    return F;
  }

  void prediction(const Vec4 & X, const Mat4 & P, double pt, double t,
    Vec4 & Xout, Mat4 & Pout) const
  {
    Xout = f(X, pt, t);
    const Mat4 F = jacobian(X, pt, t);
    Pout = F * P * F.transpose() + Q_ * (t - pt);
    Pout = 0.5 * (Pout + Pout.transpose());
  }

  void update(const Vec4 & X, const Mat4 & P, double z, double pt, double t,
    Vec4 & Xout, Mat4 & Pout) const
  {
    Vec4 Xp; Mat4 Pp;
    prediction(X, P, pt, t, Xp, Pp);
    const double y = wrap(z - static_cast<double>(H_.transpose() * Xp));
    const double S = static_cast<double>(H_.transpose() * Pp * H_) + R_;
    const Eigen::Vector4d K = (Pp * H_) / S;
    Xout = Xp + K * y;
    const Mat4 A = Mat4::Identity() - K * H_.transpose();
    Pout = A * Pp * A.transpose() + R_ * (K * K.transpose());
    Pout = 0.5 * (Pout + Pout.transpose());
  }

  double predictTheta(const Vec4 & X, double t, double pret) const
  {
    return f(X, t, pret)[0];
  }

  double R() const {return R_;}
  const Mat4 & Q() const {return Q_;}

private:
  double R_;
  Mat4 Q_;
  Eigen::Vector4d H_;
  const double K0_ = 2.09;
};

}  // namespace robomini_vision_cpp

#endif  // ROBOMINI_VISION_CPP_MY_EKF_HPP
