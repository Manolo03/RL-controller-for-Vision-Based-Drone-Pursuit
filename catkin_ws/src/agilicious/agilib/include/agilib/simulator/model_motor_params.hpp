#pragma once

#include "agilib/base/parameter_base.hpp"
#include "agilib/math/types.hpp"
#include "agilib/utils/logger.hpp"

namespace agi {

struct MotorParameters : public ParameterBase {
  MotorParameters();

  using ParameterBase::load;
  bool load(const Yaml& node) override;

  bool valid() const override;

  Scalar time_constant_ = NAN;  // time constant of the motor+propeller
  Scalar inertia_ = NAN;        // inertia of motor+propeller
  Scalar propeller_drag_coeff_ = NAN;
  Scalar pwr_linear_coeff_ = NAN;
  Scalar pwr_cubic_coeff_ = NAN;
  Scalar pwr_sixth_coeff_ = NAN;
};

}  // namespace agi
