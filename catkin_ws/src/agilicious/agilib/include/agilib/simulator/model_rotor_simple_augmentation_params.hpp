#pragma once

#include "agilib/base/parameter_base.hpp"
#include "agilib/math/types.hpp"
#include "agilib/utils/logger.hpp"

namespace agi {

struct RotorSimpleAugmentationParameters : public ParameterBase {
  RotorSimpleAugmentationParameters();

  using ParameterBase::load;
  bool load(const Yaml& node) override;

  bool valid() const override;
  friend std::ostream& operator<<(std::ostream& os,
                                  const RotorSimpleAugmentationParameters& p);


  Scalar scale_force_ = NAN;
  Scalar scale_torque_ = NAN;
  Vector<6> fx_;
  Vector<6> fy_;
  Vector<10> fz_;
  Vector<3> tx_;
  Vector<3> ty_;
  Vector<2> tz_;
};

}  // namespace agi
