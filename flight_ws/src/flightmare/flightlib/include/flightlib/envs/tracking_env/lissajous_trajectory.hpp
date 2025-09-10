#pragma once
#include <random>
#include "agilib/reference/trajectory_reference/random_trajectory.hpp"

namespace agi {

class LissajousTrajectory : public RandomTrajectory {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  explicit LissajousTrajectory(const Eigen::Vector3d& center,
                               Scalar duration,
                               Scalar avg_speed,
                               unsigned seed = 0);

  Setpoint getSetpoint(const QuadState& state, const Scalar t) override;
  Setpoint getStartSetpoint() override;
  Setpoint getEndSetpoint() override;

 private:
  Eigen::Vector3d center_;

  // Amplitudes [m]
  Scalar Ax_ = 1.5, Ay_ = 1.0, Az_ = 0.3;

  // Angular frequencies [rad/s]
  Scalar wx_ = 0.35, wy_ = 0.57, wz_ = 0.22;

  // Phase offsets [rad]
  Scalar phx_ = 0.0, phy_ = M_PI/3.0, phz_ = M_PI/5.0;

  bool face_tangent_ = true;
  bool face_center_  = false;

  void randomizePhases_(unsigned seed);
};

} // namespace agi
