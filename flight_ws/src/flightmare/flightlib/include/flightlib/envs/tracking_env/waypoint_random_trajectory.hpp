#pragma once
#include <random>
#include <vector>

#include "agilib/reference/trajectory_reference/random_trajectory.hpp"

namespace agi {

// Simple waypoint-based random trajectory:
// - sample N waypoints inside bounds
// - move straight between them at ~constant speed
// - loop forever if loop=true
class WaypointRandomTrajectory : public RandomTrajectory {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  explicit WaypointRandomTrajectory(const Matrix<3,2>& bounds,
                                    const Scalar duration,
                                    const Scalar avg_speed,
                                    const int seed = 0,
                                    const int num_waypoints = 12,
                                    const bool loop = true);

  // ReferenceBase API
  Setpoint getSetpoint(const QuadState& state, const Scalar t) override;
  Setpoint getStartSetpoint() override;
  Setpoint getEndSetpoint() override;

 private:
  void generateWaypoints_(int N);
  void buildCumulativeLengths_();

  // We keep our own state; we do not depend on base internals.
  Matrix<3,2> bounds_;
  Scalar duration_;
  Scalar speed_;
  bool loop_;

  std::mt19937 rng_;
  std::uniform_real_distribution<Scalar> U01_{Scalar(0), Scalar(1)};

  std::vector<Vector<3>, Eigen::aligned_allocator<Vector<3>>> wps_; // waypoints
  std::vector<Scalar> cumlen_;   // cumulative lengths, size = num_segments+1
  Scalar total_len_ = Scalar(0);

  static inline Scalar clamp01(Scalar x) {
    return std::max<Scalar>(0, std::min<Scalar>(1, x));
  }
};

} // namespace agi
