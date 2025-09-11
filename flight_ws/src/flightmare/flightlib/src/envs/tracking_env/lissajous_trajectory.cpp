#include "flightlib/envs/tracking_env/lissajous_trajectory.hpp"
#include <random>

namespace agi {

static inline Matrix<3,3> yawToR(Scalar yaw) {
  const Scalar c = std::cos(yaw), s = std::sin(yaw);
  Matrix<3,3> R; R << c,-s,0,  s,c,0,  0,0,1;
  return R;
}

// CUSTOM TRAJECTORY FOR THE ACTOR DRONE TO FOLLOW
// Lissajous curve, see e.g. https://en.wikipedia.org/wiki/Lissajous_curve
LissajousTrajectory::LissajousTrajectory(const Matrix<3,2>& bounds,
                                         Scalar duration,
                                         Scalar avg_speed,
                                         unsigned seed)
  : RandomTrajectory(bounds, duration, avg_speed, seed) {

  // Compute center of bounds
  center_ = bounds.rowwise().mean();

  // Scale amplitudes so that oscillations stay inside bounds (with margin)
  Eigen::Vector3d span = bounds.col(1) - bounds.col(0);
  Eigen::Vector3d margin = 0.1 * span;   // 10% margin

  Ax_ = 0.5 * (span.x() - margin.x());
  Ay_ = 0.5 * (span.y() - margin.y());
  Az_ = 0.5 * (span.z() - margin.z());

  // Randomize phases if seed provided
  if (seed) {
    randomizePhases_(seed);
  }
}

void LissajousTrajectory::randomizePhases_(unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<Scalar> U(0.0, 2.0*M_PI);
  phx_ = U(rng); phy_ = U(rng); phz_ = U(rng);

  std::normal_distribution<Scalar> N(0.0, 0.03);
  wx_ = std::max<Scalar>(0.05, wx_ + N(rng));
  wy_ = std::max<Scalar>(0.05, wy_ + N(rng));
  wz_ = std::max<Scalar>(0.05, wz_ + N(rng));
}

Setpoint LissajousTrajectory::getSetpoint(const QuadState& /*state*/, const Scalar t) {
  const Scalar X = center_.x() + Ax_ * std::sin(wx_ * t + phx_);
  const Scalar Y = center_.y() + Ay_ * std::sin(wy_ * t + phy_);
  const Scalar Z = center_.z() + Az_ * std::sin(wz_ * t + phz_);
  const Eigen::Vector3d pW(X, Y, Z);

  // velocity in XY
  const Scalar dX = Ax_ * wx_ * std::cos(wx_ * t + phx_);
  const Scalar dY = Ay_ * wy_ * std::cos(wy_ * t + phy_);

  Scalar yaw;
  if (face_tangent_) {
    const Scalar speed_xy = std::hypot((double)dX, (double)dY);
    if (speed_xy > 1e-6)
      yaw = std::atan2(dY, dX);
    else
      yaw = std::atan2(center_.y()-Y, center_.x()-X);
  } else if (face_center_) {
    yaw = std::atan2(center_.y()-Y, center_.x()-X);
  } else {
    yaw = 0.0;
  }

  Setpoint sp;
  sp.state.setZero();
  sp.state.p = pW;
  sp.state.q(Eigen::Quaternion<Scalar>(yawToR(yaw)));
  sp.state.v = Vector<3>(dX, dY, Az_ * wz_ * std::cos(wz_ * t + phz_));
  sp.state.w.setZero();
  return sp;
}

Setpoint LissajousTrajectory::getStartSetpoint() {
  return getSetpoint(QuadState(), Scalar(0));
}

Setpoint LissajousTrajectory::getEndSetpoint() {
  // Lissajous curve has no natural "end", but we can return t=duration_
  return getSetpoint(QuadState(), duration_);
}

} // namespace agi