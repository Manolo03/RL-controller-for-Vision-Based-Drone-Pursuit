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

bool TrackingVecEnv::getActorState(
  Ref<MatrixRowMajor<>> quad_state) const {
  bool valid = true;
#pragma omp parallel for schedule(dynamic) reduction(& : valid)
  for (int i = 0; i < this->num_envs_; i++) {
    valid &= this->envs_[i]->getActorState(quad_state.row(i));
  }
  return valid;
}

}  // namespace flightlib
