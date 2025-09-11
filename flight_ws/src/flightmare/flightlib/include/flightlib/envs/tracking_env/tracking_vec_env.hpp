#pragma once

// yaml cpp
#include <agilib/utils/yaml.hpp>

#include "flightlib/envs/vec_env_base.hpp"
#include "flightlib/envs/tracking_env/tracking_env.hpp"

namespace flightlib {

class TrackingVecEnv : public VecEnvBase<TrackingEnv> {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  TrackingVecEnv();
  TrackingVecEnv(const std::string& cfg);
  ~TrackingVecEnv();

  bool getActorState(Ref<MatrixRowMajor<>> quadstate) const;
  void setTestMode(bool test_mode);

 private:
};

}  // namespace flightlib
