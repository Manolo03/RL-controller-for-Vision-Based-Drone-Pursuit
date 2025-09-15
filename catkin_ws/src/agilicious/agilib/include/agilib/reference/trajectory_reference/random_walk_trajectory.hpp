#pragma once

#include <cmath>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

#include "agilib/math/types.hpp"
#include "agilib/reference/reference_base.hpp"
#include "agilib/utils/logger.hpp"


namespace agi {

class RandomWalkTrajectory : public ReferenceBase {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  RandomWalkTrajectory(const Matrix<3, 2>& bounds, const Scalar duration,
                       const Scalar avg_speed, const int seed = 0);
  Setpoint getSetpoint(const QuadState& state, const Scalar t) override;
  Setpoint getStartSetpoint() override;
  Setpoint getEndSetpoint() override;

 private:
  Scalar sampleAcc(Scalar position, Scalar vel, Scalar acc, Scalar min_bound,
                   Scalar max_bound);
  Setpoint generateNextSetpoint(const Setpoint& current_setpoint);

  const Matrix<3, 2> bounds_;
  std::mt19937 rg_;
  std::uniform_real_distribution<Scalar> uniform_dist_{0.0, 1.0};
  SetpointVector points_;
  Scalar acc_scale_ = 5.0;
  Scalar dt_ = 0.02;
  const bool z_fixed_ = true;
};


}  // namespace agi
