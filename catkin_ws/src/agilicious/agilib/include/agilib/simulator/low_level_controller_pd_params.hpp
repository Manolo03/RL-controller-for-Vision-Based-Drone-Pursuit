#pragma once

#include "agilib/base/parameter_base.hpp"
#include "agilib/math/types.hpp"
#include "agilib/utils/logger.hpp"

namespace agi {

struct LowLevelControllerPDParams : public ParameterBase {
  LowLevelControllerPDParams();

  using ParameterBase::load;
  bool load(const Yaml& node) override;

  bool valid() const override;

  // Directly put the values from the BFL GUI there
  // PID Parameters
  ArrayVector<3> kp_{40, 40, 30};
  ArrayVector<3> kd_{20, 20, 0};

  // Directly put the values from the BFL GUI there
  // Lowpass Filter Settings
  Scalar freq_lpf_gyro_ = 250;
  Scalar freq_lpf_dterm = 170;

  // These two scaling factors make it roughly consistent
  // with how betaflight behaves. This controller therefore
  // becomes a simplified Betaflight Implementation
  static constexpr Scalar p_gain_scaling = 1.818e-3;
  static constexpr Scalar d_gain_scaling = -31.25e-6;
};

}  // namespace agi
