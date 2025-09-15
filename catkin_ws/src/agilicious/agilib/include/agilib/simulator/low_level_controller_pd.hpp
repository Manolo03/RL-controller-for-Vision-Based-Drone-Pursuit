#pragma once

#include <algorithm>
#include <fstream>
#include <iostream>

#include "agilib/simulator/low_level_controller_base.hpp"
#include "agilib/simulator/low_level_controller_pd_params.hpp"
#include "agilib/utils/low_pass_filter.hpp"

namespace agi {

class LowLevelControllerPD : public LowLevelControllerBase {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  LowLevelControllerPD(Quadrotor quad, const Scalar ctrl_dt,
                               const LowLevelControllerPDParams& params,
                               const std::string& name = "Simple PD");
  bool setCommand(const Command& cmd) override;
  bool setState(const QuadState& state) override;
  void run() override;
  bool updateQuad(const Quadrotor& quad) override;

 private:
  // Quadrotor properties: allocation in BFL style
  // 1, -1,  1,  1,
  // 1, -1, -1, -1,
  // 1,  1,  1, -1,
  // 1,  1, -1,  1
  const Matrix<4, 4> B_allocation_ =
    (Matrix<4, 4>() << 1, -1, -1, -1, 1, 1, 1, -1, 1, -1, 1, 1, 1, 1, -1, 1)
      .finished();
  
  std::shared_ptr<LowPassFilter<3>> gyro_lpf_;
  std::shared_ptr<LowPassFilter<3>> dterm_lpf_;
  LowLevelControllerPDParams params_;
};


}  // namespace agi
