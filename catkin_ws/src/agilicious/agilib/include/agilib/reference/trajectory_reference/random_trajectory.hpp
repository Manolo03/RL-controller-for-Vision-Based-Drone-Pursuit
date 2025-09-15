#pragma once

#include <cmath>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

#include "agilib/math/types.hpp"
#include "agilib/reference/reference_base.hpp"
#include "agilib/utils/cubic_spline.hpp"
#include "agilib/utils/logger.hpp"


namespace agi {

class RandomTrajectory : public ReferenceBase {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  RandomTrajectory(const Matrix<3, 2>& bounds, const Scalar duration,
                   const Scalar avg_speed, const int seed = 0);
  Setpoint getSetpoint(const QuadState& state, const Scalar t) override;
  Setpoint getStartSetpoint() override;
  Setpoint getEndSetpoint() override;


 private:
  Matrix<3, Dynamic> samplePoints(const Scalar avg_speed,
                                  const Scalar duration);

  const Matrix<3, 2> bounds_;
  std::mt19937 rg_;
  std::uniform_real_distribution<Scalar> uniform_dist_{0.0, 1.0};

  std::vector<CubicSpline> splines_;
};


}  // namespace agi
