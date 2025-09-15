#pragma once

#include "agilib/math/math.hpp"
#include "agilib/simulator/model_base.hpp"
#include "agilib/simulator/model_rotor_simple_augmentation_params.hpp"

namespace agi {

class ModelRotorSimpleAugmentation : public ModelBase {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  ModelRotorSimpleAugmentation(Quadrotor quad,
                               const RotorSimpleAugmentationParameters& params =
                                 RotorSimpleAugmentationParameters());

  bool run(const Ref<const Vector<QS::SIZE>>,
           Ref<Vector<QS::SIZE>>) const override;

 private:
  RotorSimpleAugmentationParameters
    params_;  // Dummy to do it better in the future
};


}  // namespace agi
