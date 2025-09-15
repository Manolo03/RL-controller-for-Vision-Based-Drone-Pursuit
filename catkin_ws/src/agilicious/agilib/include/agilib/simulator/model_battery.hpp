#pragma once

#include "agilib/math/math.hpp"
#include "agilib/simulator/model_base.hpp"
#include "agilib/simulator/model_battery_params.hpp"

namespace agi {

class ModelBattery : public ModelBase {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  ModelBattery(Quadrotor quad,
               const BatteryParameters& params = BatteryParameters());

  bool run(const Ref<const Vector<QS::SIZE>>,
           Ref<Vector<QS::SIZE>>) const override;

 private:
  BatteryParameters params_;
};

}  // namespace agi
