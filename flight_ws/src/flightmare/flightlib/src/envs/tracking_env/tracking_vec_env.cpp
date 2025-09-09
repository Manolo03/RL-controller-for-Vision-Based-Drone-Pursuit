#include "flightlib/envs/tracking_env/tracking_vec_env.hpp"

namespace flightlib {

TrackingVecEnv::TrackingVecEnv()
  : TrackingVecEnv(fs::path(
      getenv("FLIGHTMARE_PATH") +
      std::string("/flightpy/configs/tracking/config_tracking.yaml"))) {}


TrackingVecEnv::TrackingVecEnv(const std::string& cfg) : VecEnvBase(cfg) {}

TrackingVecEnv::~TrackingVecEnv() {}

void TrackingVecEnv::setTestMode(bool test_mode) {
#pragma omp parallel for schedule(dynamic)
  for (int i = 0; i < this->num_envs_; i++) {
    this->envs_[i]->setTestMode(test_mode);
  }
}

}  // namespace flightlib
