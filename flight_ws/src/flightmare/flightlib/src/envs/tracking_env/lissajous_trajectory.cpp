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
: RandomTrajectory(bounds, duration, avg_speed, seed) 
{
std::mt19937 rng(seed ? seed : std::random_device{}());
std::uniform_real_distribution<Scalar> U01(0.0, 1.0);

Eigen::Vector3d minb = bounds.col(0);
Eigen::Vector3d maxb = bounds.col(1);
Eigen::Vector3d span = maxb - minb;

Eigen::Vector3d margin = 0.1 * span;   // 10% margin
// const Eigen::Vector3d shrink = Eigen::Vector3d::Constant(1.0);
// Eigen::Vector3d inner_min = minb + shrink;
// Eigen::Vector3d inner_max = maxb - shrink;

// pick random center inside bounds minus margin
for (int i = 0; i < 3; i++) {
center_[i] = minb[i] + margin[i] + U01(rng) * (span[i] - 2.0 * margin[i]);
}

// amplitudes = distance to closest bound (so it always fits)
Ax_ = std::min(center_.x() - minb.x(), maxb.x() - center_.x()) - margin.x();
Ay_ = std::min(center_.y() - minb.y(), maxb.y() - center_.y()) - margin.y();
Az_ = std::min(center_.z() - minb.z(), maxb.z() - center_.z()) - margin.z();

Ax_ = std::max<Scalar>(0.1, Ax_);  // avoid degenerate values
Ay_ = std::max<Scalar>(0.1, Ay_);
Az_ = std::max<Scalar>(0.1, Az_);

if (seed) {
randomizePhases_(seed);
}
}

LissajousTrajectory::LissajousTrajectory(const Matrix<3,2>& bounds,
  Scalar duration,
  Scalar avg_speed,
  unsigned seed,
  const Eigen::Vector3d& ego_init_p,
  const Eigen::Matrix3d& ego_init_R,
  const Eigen::Matrix3d& rotation_WC,
  const Eigen::Matrix3d& rotation_BC)
: RandomTrajectory(bounds, duration, avg_speed, seed)
{
  // Build the trajectory first (random center like above), compute actor start
  // p_actor0 at t=0, then place the CAMERA ~1.5m from actor while shrinking
  // radius to keep camera within world bounds. Also build a suggested camera
  // orientation so body +X looks approximately at the actor, with a small yaw
  // perturbation to avoid centering bias.
  // --- 1) Random center inside bounds (same logic as other ctor) ---
  std::mt19937 rng(seed ? seed : std::random_device{}());
  std::uniform_real_distribution<Scalar> U01(0.0, 1.0);

  Eigen::Vector3d minb = bounds.col(0);
  Eigen::Vector3d maxb = bounds.col(1);
  Eigen::Vector3d span = maxb - minb;
  Eigen::Vector3d margin = 0.1 * span;   // 10% margin to avoid walls

  for (int i = 0; i < 3; i++) {
    center_[i] = minb[i] + margin[i] + U01(rng) * (span[i] - 2.0 * margin[i]);
  }

  // amplitudes so trajectory remains inside bounds
  Ax_ = std::min(center_.x() - minb.x(), maxb.x() - center_.x()) - margin.x();
  Ay_ = std::min(center_.y() - minb.y(), maxb.y() - center_.y()) - margin.y();
  Az_ = std::min(center_.z() - minb.z(), maxb.z() - center_.z()) - margin.z();

  Ax_ = std::max<Scalar>(0.1, Ax_);
  Ay_ = std::max<Scalar>(0.1, Ay_);
  Az_ = std::max<Scalar>(0.1, Az_);

  if (seed) randomizePhases_(seed);

  // --- 2) Actor start at t=0 (this *will* be the initial actor pose) ---
  const Eigen::Vector3d p_actor0(
    center_.x() + Ax_ * std::sin(phx_),
    center_.y() + Ay_ * std::sin(phy_),
    center_.z() + Az_ * std::sin(phz_)
  );

  // --- 3) Choose camera position on ~1.5 m sphere around actor, but shrink
  //         the radius along the chosen direction to stay within bounds.
  std::uniform_real_distribution<Scalar> Uaz(-M_PI, M_PI);
  std::uniform_real_distribution<Scalar> Uel(-10.0 * M_PI/180.0, 10.0 * M_PI/180.0); // ±10°
  std::normal_distribution<Scalar>       Uzj(0.0, 0.15); // small z jitter

  const Scalar R_nominal = 1.5;     // desired distance
  const Scalar az = Uaz(rng);
  const Scalar el = Uel(rng);

  // Unit vector FROM actor TO camera (spherical coordinates)
  Eigen::Vector3d u_ac(
    std::cos(el) * std::cos(az),
    std::cos(el) * std::sin(az),
    std::sin(el)
  );

  // Compute maximum allowable radius along u_ac to keep camera in [minb+margin, maxb-margin]
  auto maxRadiusAlong = [&](const Eigen::Vector3d& p0,
                            const Eigen::Vector3d& dir,
                            const Eigen::Vector3d& lo,
                            const Eigen::Vector3d& hi) -> Scalar {
    // For each axis i, solve p0[i] + r * dir[i] ∈ [lo[i], hi[i]]
    // => r ∈ [(lo[i]-p0[i])/dir[i], (hi[i]-p0[i])/dir[i]] if dir[i] != 0
    // Take intersection over axes and keep r >= 0; return the smallest upper bound.
    Scalar r_max = std::numeric_limits<Scalar>::infinity();
    for (int i = 0; i < 3; ++i) {
      const Scalar di = dir[i];
      if (std::abs(di) < 1e-12) {
        // No movement along axis i; must already be inside the interval
        if (p0[i] < lo[i] || p0[i] > hi[i]) {
          return Scalar(0.0); // degenerate; shouldn't happen with valid p_actor0
        }
        continue;
      }
      const Scalar r1 = (lo[i] - p0[i]) / di;
      const Scalar r2 = (hi[i] - p0[i]) / di;
      const Scalar r_lo = std::min(r1, r2);
      const Scalar r_hi = std::max(r1, r2);
      // We need r in [r_lo, r_hi] AND r >= 0, so the admissible max is:
      if (r_hi < 0.0) return Scalar(0.0);         // whole interval behind us
      const Scalar local_max = std::max<Scalar>(0.0, r_hi);
      r_max = std::min(r_max, local_max);
    }
    if (!std::isfinite(r_max)) r_max = Scalar(0.0);
    return std::max<Scalar>(0.0, r_max);
  };

  // Shrinkable bounds use the inner box [minb+margin, maxb-margin]
  const Eigen::Vector3d lo = minb + margin;
  const Eigen::Vector3d hi = maxb - margin;

  // Available radius along this direction
  Scalar r_max_dir = maxRadiusAlong(p_actor0, u_ac, lo, hi);

  // Use the minimum of desired radius and directional limit (and keep a safety factor)
  const Scalar safety = 0.98; // small safety to avoid borderline cases
  Scalar R_used = std::min(R_nominal, safety * r_max_dir);

  // Final camera position
  cam_p_suggested_ = p_actor0 + R_used * u_ac;

  // Optional small z-level jitter (then clamp once more into [lo, hi])
  cam_p_suggested_.z() += Uzj(rng);
  for (int i = 0; i < 3; ++i) {
    cam_p_suggested_[i] = std::clamp(cam_p_suggested_[i], lo[i], hi[i]);
  }

  // --- 4) Camera orientation so that camera optical axis points toward actor ---

  // Desired world look direction
  Eigen::Vector3d f = (p_actor0 - cam_p_suggested_);
  if (f.norm() < 1e-9) f = Eigen::Vector3d(0,0,1);
  f.normalize();

  // World up hint (avoid collinearity with f)
  Eigen::Vector3d up_w(0,0,1);
  if (std::abs(f.dot(up_w)) > 0.99) {
    up_w = Eigen::Vector3d(0,1,0);
  }

  // Build an orthonormal world camera frame
  Eigen::Vector3d x_w = up_w.cross(f).normalized(); // right
  Eigen::Vector3d y_w = f.cross(x_w).normalized();  // up
  Eigen::Matrix3d R_WC;
  R_WC.col(0) = x_w;
  R_WC.col(1) = y_w;
  R_WC.col(2) = f;   // z-axis (optical axis) looks at actor

  // Convert to body orientation using extrinsics
  // R_BC is "camera->body", so R_CB = R_BC.transpose()
  Eigen::Matrix3d R_CB = rotation_BC.transpose();
  cam_R_WB_suggested_ = R_WC * R_CB;

  // --- 5) Optional small roll perturbation about optical axis ---
  // Axis of roll = optical axis in body frame
  std::mt19937 rng2(seed ? seed+1337 : std::random_device{}());
  const double roll_pert = std::uniform_real_distribution<double>(
      -15.0*M_PI/180.0, 15.0*M_PI/180.0)(rng2);
  Eigen::AngleAxisd rollAA(roll_pert, Eigen::Vector3d::UnitZ());
  cam_R_WB_suggested_ = cam_R_WB_suggested_ * rollAA.toRotationMatrix();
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