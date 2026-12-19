#include "robomini_vision_cpp/fitting.hpp"

#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>

namespace robomini_vision_cpp
{

Fitting::Fitting(const std::string & side_in, int mode_in,
  const std::vector<double> & ekf_q, double r, double init_s,
  double transpose, std::optional<double> a0, std::optional<double> w0,
  bool is_rotating, int len, int min_len)
: mode(mode_in), side(side_in), length(len), min_length(min_len),
  init_seconds(init_s), min_init_samples(10), transpose_time(transpose),
  rotating(is_rotating), ekf_a0(a0), ekf_w0(w0), ekf_r(r),
  ekf(r, ekf_q), detect(side_in)
{
  if (!rotating) {static_mode = false;}
}

void Fitting::setK(const std::array<double, 9> & k_in)
{
  k = k_in;
  have_k = true;
}

std::optional<double> Fitting::getValue(const cv::Mat & img, double yaw,
  double pitch, std::optional<double> stamp)
{
  double raw_now = stamp.has_value() ? *stamp : static_cast<double>(std::time(nullptr));
  const bool timed = stamp.has_value();
  if (origin_time < 0.0) {origin_time = raw_now;}
  now = raw_now - origin_time - (timed ? 0.0 : transpose_time);

  last_blades = detect.detectProcess(img);
  if (!have_k) {
    have_z = false;
    Z = 114.0;
    return std::nullopt;
  }

  const rune_detection_cpp::Blade * target = nullptr;
  for (const auto & b : last_blades) {
    if (b.state == 1) {target = &b; break;}
  }
  if (target == nullptr) {
    have_z = false;
    Z = 114.0;
    if (!window_time.empty() && now - window_time.back() > reset_gap) {
      window_theta.clear();
      window_time.clear();
      if (!ekf_ready) {first_seen.reset();}
    }
    return std::nullopt;
  }

  rune_geometry_cpp::Vec3 point;
  if (!rune_geometry_cpp::pixelToPlane(target->center_x, target->center_y, k,
      side, yaw, pitch, point)) {
    have_z = false;
    Z = 114.0;
    return std::nullopt;
  }

  const double theta = theta_sign * rune_geometry_cpp::pointToTheta(side, point);
  if (!window_theta.empty()) {
    const double jump = deltaTheta(theta, window_theta.back());
    if (std::abs(jump) > 0.5 * kStep) {
      if (mode == 0 || !ekf_ready) {
        window_theta.clear();
        window_time.clear();
        if (mode == 1) {first_seen = now;}
      }
    }
  }
  if (!first_seen.has_value()) {first_seen = now;}
  have_z = true;
  Z = theta;
  window_theta.push_back(theta);
  window_time.push_back(now);
  while (static_cast<int>(window_theta.size()) > length) {window_theta.pop_front();}
  while (static_cast<int>(window_time.size()) > length) {window_time.pop_front();}
  return theta;
}

double Fitting::windowSpan() const
{
  if (window_time.size() < 2) {return 0.0;}
  return window_time.back() - window_time.front();
}

double Fitting::recentSpan(double seconds) const
{
  if (window_time.size() < 3) {return 0.0;}
  const double t_end = window_time.back();
  std::vector<double> vals;
  for (size_t i = 0; i < window_time.size(); ++i) {
    if (t_end - window_time[i] <= seconds) {vals.push_back(window_theta[i]);}
  }
  if (vals.size() < 3) {return 0.0;}
  const double base = vals[0];
  double lo = 0.0, hi = 0.0;
  for (double v : vals) {
    const double u = base + rune_geometry_cpp::wrapPi(v - base);
    lo = std::min(lo, u - base);
    hi = std::max(hi, u - base);
  }
  return hi - lo;
}

double Fitting::deltaTheta(double theta, double ptheta) const
{
  return rune_geometry_cpp::wrapPi(theta - ptheta);
}

void Fitting::changeDeltaAngle(double theta, double ptheta)
{
  const double jump = deltaTheta(theta - delta_angle, ptheta);
  if (std::abs(jump) > 0.5 * kStep) {
    delta_angle += kStep * std::round(jump / kStep);
  }
}

bool Fitting::tryInitEKF()
{
  if (mode != 1 || ekf_ready || !first_seen.has_value()) {return false;}
  if (now - *first_seen < init_seconds) {return false;}
  if (static_cast<int>(window_theta.size()) < std::max(5, static_cast<int>(min_init_samples))) {
    return false;
  }
  if (!initEKF()) {return false;}
  ekf_ready = true;
  static_mode = false;
  init_elapsed = now - *first_seen;
  return true;
}

Eigen::Matrix4d Fitting::fitCovariance(const std::vector<double> & ts,
  const std::vector<double> & zu, double a0, double w0, double lam0,
  double sig_theta) const
{
  const int m = static_cast<int>(ts.size());
  if (m < 5) {
    Eigen::Matrix4d P0 = Eigen::Matrix4d::Zero();
    P0.diagonal() << std::max(sig_theta * sig_theta, 1e-6), 0.08 * 0.08,
      0.05 * 0.05, 0.3 * 0.3;
    return P0;
  }
  const double t0 = ts[0];
  Eigen::VectorXd t(m);
  for (int i = 0; i < m; ++i) {t[i] = ts[i] - t0;}
  const double theta0 = zu[0];
  auto model = [&](double th0, double aa, double ww, double ll) {
      Eigen::VectorXd out(m);
      for (int i = 0; i < m; ++i) {
        out[i] = th0 + (2.09 - aa) * t[i]
          + (aa / ww) * (std::cos(ll) - std::cos(ww * t[i] + ll));
      }
      return out;
    };
  Eigen::MatrixXd J(m, 4);
  const Eigen::Vector4d p(theta0, a0, w0, lam0);
  const double eps = 1e-6;
  for (int j = 0; j < 4; ++j) {
    Eigen::Vector4d pp = p, pm = p;
    pp[j] += eps; pm[j] -= eps;
    J.col(j) = (model(pp[0], pp[1], pp[2], pp[3])
      - model(pm[0], pm[1], pm[2], pm[3])) / (2.0 * eps);
  }
  const Eigen::VectorXd residual = Eigen::Map<const Eigen::VectorXd>(zu.data(), m)
    - model(theta0, a0, w0, lam0);
  const double sigma2 = std::max(residual.squaredNorm() / std::max(1, m - 4), 1e-8);
  const Eigen::Matrix4d JtJ = J.transpose() * J;
  Eigen::JacobiSVD<Eigen::MatrixXd> svd(JtJ, Eigen::ComputeFullU | Eigen::ComputeFullV);
  const Eigen::VectorXd s = svd.singularValues();
  Eigen::VectorXd sinv(4);
  for (int i = 0; i < 4; ++i) {sinv[i] = (s[i] > 1e-12) ? 1.0 / s[i] : 0.0;}
  Eigen::Matrix4d cov = sigma2 * svd.matrixV() * sinv.asDiagonal() * svd.matrixU().transpose();
  const double floors[4] = {1e-6, 1e-4, 1e-6, 1e-4};
  const double caps[4] = {0.25, 0.0225, 0.0025, 1.0};
  for (int i = 0; i < 4; ++i) {
    cov(i, i) = std::min(std::max(cov(i, i), floors[i]), caps[i]);
  }
  cov = 0.5 * (cov + cov.transpose());
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix4d> eig(cov);
  Eigen::Vector4d ev = eig.eigenvalues();
  for (int i = 0; i < 4; ++i) {ev[i] = std::max(ev[i], 1e-10);}
  return eig.eigenvectors() * ev.asDiagonal() * eig.eigenvectors().transpose();
}

bool Fitting::initEKF()
{
  std::vector<double> ts(window_time.begin(), window_time.end());
  std::vector<double> zs(window_theta.begin(), window_theta.end());
  const int m = static_cast<int>(std::min(ts.size(), zs.size()));
  if (m < 5) {return false;}
  ts.resize(m); zs.resize(m);
  std::vector<double> zu(m);
  zu[0] = zs[0];
  for (int i = 1; i < m; ++i) {
    const double d = zs[i] - zs[i - 1];
    zu[i] = zu[i - 1] + d - kStep * std::round(d / kStep);
  }
  std::vector<double> dth(m - 1), dts(m - 1), sts(m - 1);
  for (int i = 0; i < m - 1; ++i) {
    dth[i] = zu[i + 1] - zu[i];
    dts[i] = ts[i + 1] - ts[i];
    sts[i] = ts[i] + ts[i + 1];
  }
  struct Best {double e2; double a; double w; double lam;};
  auto scan = [&](const std::vector<double> & a_vals,
                  const std::vector<double> & w_vals,
                  const std::vector<double> & lam_vals) {
      Best best{std::numeric_limits<double>::infinity(), 0.0, 0.0, 0.0};
      for (double aa : a_vals) {
        for (double ww : w_vals) {
          for (double ll : lam_vals) {
            double e2 = 0.0;
            for (int i = 0; i < m - 1; ++i) {
              const double base = dth[i] - (2.09 - aa) * dts[i];
              const double amp = (2.0 * aa / ww) * std::sin(ww * dts[i] / 2.0);
              const double phase = (ww * sts[i] / 2.0) + ll;
              const double e = base - amp * std::sin(phase);
              e2 += e * e;
            }
            if (e2 < best.e2) {best = Best{e2, aa, ww, ll};}
          }
        }
      }
      return best;
    };
  std::vector<double> a_grid, w_grid, l_grid;
  for (int i = 0; i < 11; ++i) {
    a_grid.push_back(0.78 + (1.045 - 0.78) * i / 10.0);
    w_grid.push_back(1.884 + (2.000 - 1.884) * i / 10.0);
  }
  for (int i = 0; i < 21; ++i) {l_grid.push_back(2.0 * M_PI * i / 21.0);}
  Best best = scan(a_grid, w_grid, l_grid);
  double da = 0.0130, dw = 0.0058, dl = 0.150;
  for (int r = 0; r < 2; ++r) {
    std::vector<double> av, wv, lv;
    for (int i = 0; i < 9; ++i) {
      av.push_back(std::max(0.78, std::min(1.045, best.a + da * (i - 4) / 4.0)));
      wv.push_back(std::max(1.884, std::min(2.000, best.w + dw * (i - 4) / 4.0)));
      lv.push_back(best.lam + dl * (i - 4) / 4.0);
    }
    best = scan(av, wv, lv);
    da /= 4.0; dw /= 4.0; dl /= 4.0;
  }
  double a0 = best.a, w0 = best.w, lam0 = best.lam;
  if (ekf_a0.has_value()) {a0 = *ekf_a0;}
  if (ekf_w0.has_value()) {w0 = *ekf_w0;}
  const double theta_end = zs.back();
  const double sig_theta = std::max(std::sqrt(2.0 * best.e2 / m), 1e-3);
  X = Eigen::Vector4d(theta_end, a0, w0, lam0);
  P = fitCovariance(ts, zu, a0, w0, lam0, sig_theta);
  if (ekf_a0.has_value()) {
    P.row(1).setZero(); P.col(1).setZero(); P(1, 1) = 1e-8;
  }
  if (ekf_w0.has_value()) {
    P.row(2).setZero(); P.col(2).setZero(); P(2, 2) = 1e-8;
  }
  x_valid = true;
  ptime = now = ts.back();
  ptheta = ekf.wrap(theta_end);
  pred_theta = ptheta;
  return true;
}

std::optional<double> Fitting::runEKF(double delta)
{
  if (!x_valid || now < ptime || !std::isfinite(now)) {return pred_theta;}
  if (have_z) {
    const double jump = deltaTheta(Z, ptheta);
    double z_used = 0.0;
    if (std::abs(jump) > 0.5 * kStep) {
      X[0] = Z;
      ptheta = ekf.wrap(Z);
      delta_angle = 0.0;
      P(0, 0) = std::max(P(0, 0), 1e-3);
      z_used = ekf.wrap(Z);
    } else {
      changeDeltaAngle(Z, ptheta);
      z_used = ekf.wrap(Z - delta_angle);
    }
    Eigen::Vector4d Xn; Eigen::Matrix4d Pn;
    ekf.update(X, P, z_used, ptime, now, Xn, Pn);
    X = Xn; P = Pn;
    clipState();
    ptheta = ekf.wrap(X[0]);
  } else {
    Eigen::Vector4d Xn; Eigen::Matrix4d Pn;
    ekf.prediction(X, P, ptime, now, Xn, Pn);
    X = Xn; P = Pn;
  }
  ptime = now;
  pred_theta = ekf.predictTheta(X, now, now + delta);
  return pred_theta;
}

void Fitting::clipState()
{
  const double bounds[2][3] = {
    {0.780, 1.045, 0.020},
    {1.884, 2.000, 0.005}
  };
  for (int j = 0; j < 2; ++j) {
    const int idx = j + 1;
    const double lo = bounds[j][0], hi = bounds[j][1], std = bounds[j][2];
    const double value = X[idx];
    const double bounded = std::min(std::max(value, lo), hi);
    if (bounded != value) {
      const double var = std::max(P(idx, idx), std * std);
      X[idx] = bounded;
      P.row(idx).setZero();
      P.col(idx).setZero();
      P(idx, idx) = var;
    }
  }
  P = 0.5 * (P + P.transpose());
}

std::optional<double> Fitting::predict(double delta, bool is_only)
{
  if (is_only) {
    if (!ekf_ready || !x_valid) {return std::nullopt;}
    return ekf.predictTheta(X, now, now + delta);
  }
  if (window_theta.empty()) {return std::nullopt;}
  if (mode == 1) {
    if (!ekf_ready) {return std::nullopt;}
    const double span = recentSpan(0.5);
    if (window_theta.size() < 3) {return window_theta.back();}
    if (rotating) {static_mode = false; return runEKF(delta);}
    if (static_mode) {
      if (span > 0.15) {
        const double last_t = window_time.back();
        const double last_th = window_theta.back();
        window_theta.clear(); window_time.clear();
        window_theta.push_back(last_th); window_time.push_back(last_t);
        ekf_ready = false; static_mode = false; first_seen = now;
        return std::nullopt;
      }
      return window_theta.back();
    }
    if (span < 0.05) {static_mode = true; return window_theta.back();}
    return runEKF(delta);
  }
  return Omega(delta);
}

double Fitting::Omega(double delta) const
{
  const int n = static_cast<int>(window_theta.size());
  if (n == 0) {return 10.0;}
  if (n < std::max(3, min_length)) {return window_theta.back();}
  const double t0 = window_time.front();
  double mean_t = 0.0, mean_th = 0.0;
  for (int i = 0; i < n; ++i) {
    mean_t += window_time[i]; mean_th += window_theta[i];
  }
  mean_t /= n; mean_th /= n;
  double num = 0.0, den = 0.0;
  for (int i = 0; i < n; ++i) {
    const double dt = window_time[i] - mean_t;
    num += dt * (window_theta[i] - mean_th);
    den += dt * dt;
  }
  const double slope = (std::abs(den) > 1e-12) ? num / den : 0.0;
  const double intercept = mean_th - slope * mean_t;
  return slope * (window_time.back() - t0 + delta) + intercept;
}

}  // namespace robomini_vision_cpp
