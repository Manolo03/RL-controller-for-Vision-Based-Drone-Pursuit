#pragma once

#include "agilib/math/math.hpp"
#include "agilib/math/gravity.hpp"
#include "agilib/simulator/model_base.hpp"

namespace agi {

class ModelScale : public ModelBase {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  ModelScale(Quadrotor quad) : ModelBase(quad) {}
  bool run(const Ref<const Vector<QS::SIZE>>,
           Ref<Vector<QS::SIZE>>) const override;
};


}  // namespace agi
