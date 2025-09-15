#pragma once

#include "agilib/math/math.hpp"
#include "agilib/simulator/model_base.hpp"
#include "agilib/simulator/model_motor_params.hpp"

namespace agi {

class ModelMotor : public ModelBase {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  ModelMotor(Quadrotor quad, const MotorParameters& params = MotorParameters());

  bool run(const Ref<const Vector<QS::SIZE>>,
           Ref<Vector<QS::SIZE>>) const override;

 private:
  MotorParameters params_;
  const Vector<4> motor_direction_{-1, -1, 1, 1};
};


}  // namespace agi
