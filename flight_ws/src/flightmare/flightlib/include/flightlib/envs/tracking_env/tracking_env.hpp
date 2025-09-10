#pragma once

// std lib
#include <agilib/math/types.hpp>
#include <agilib/utils/yaml.hpp>
#include <functional>

// flightlib
#include "flightlib/envs/env_base.hpp"

using namespace agi;

namespace flightlib {

namespace trackingenv {
enum RacingState : int {
  // flight modes
  kEpisodeDone = -1,
  kFlying = 0,
  kCrashWorld = 1,
  kTargetLost = 2,

  // observation dimension
  // 3 position
  // 6 rotation matrix
  // 3 velocity
  // 3 omega
  kObs = 0,
  kObsPos = 0,
  kObsRot = 3,
  kObsVel = 9,
  kObsOme = 12,
  kNObsPrevAct = 15,

  kNObs = 15 + 4, // 15 for current state, 4 for action dim
  kNObsPos = 3,
  kNObsRot = 6,
  kNObsVel = 3,
  kNObsOme = 3,
};

}  // namespace trackingenv

class TrackingEnv : public EnvBase {
 private:
  bool loadRewardCoeff_(const Yaml &node_, const std::string &key, Scalar &dest);

 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  // ------ Constructors ------
  // Default constructor
  TrackingEnv();

  // Constructor from yaml string (used from Python). If the string is not a
  // valid file path, it is loaded as a string. You can pass something like
  // "flightpy/configs/tracking/config_tracking.yaml" or the content of the file
  // as a string, e.g. environment:
  //   sim_dt: 0.01
  //   max_t: 30
  //   tracks: racing/tracks/track1.yaml
  //   init_state_buffer_size: 100
  //   ...
  TrackingEnv(const std::string &cfg, const int env_id);

  // Constructor from yaml node (used from Python)
  TrackingEnv(const Yaml &node, const int env_id);

  // Destructor
  ~TrackingEnv();
  // ----------------------------------------------


  // ------ Public OpenAI-gym-style functions ------
  bool step(const Ref<const Vector<>> act, Ref<Vector<>> obs,
            Ref<Vector<>> reward) override final;
  bool stepSimulation(const Ref<const Vector<>> act);
  bool getObs(Ref<Vector<>> obs) override;
  bool computeReward(Ref<Vector<>> reward);
  bool updateFlightmode();
  bool isTerminalState(Scalar &reward) const override;

  bool reset(Ref<Vector<>> obs) override;
  bool reset();
  void curriculumUpdate() override;
  void updateExtraInfo(void) override;
  void setTestMode(bool test_mode);
  // ----------------------------------------------


  // ------ Load parameters from the YAML file ------
  bool load(const Yaml &env_cfg) override;

  // Curriculum parameters (how to change the environment over time)
  bool loadCurriculum(const Yaml &node) { return true; }

  // Reward components (progress, view, state omega, etc.)
  bool loadRewardComponents(const Yaml &node);

  // ----------------------------------------------


  // The inherited classes should use the provided implementation
  int getFlightmode() const { return flight_mode_; }
  const std::vector<std::string> getRewardNames() const {
    std::vector<std::string> reward_names;
    reward_names.push_back("pos_tracking");
    reward_names.push_back("lin_vel_tracking");
    reward_names.push_back("ang_vel_tracking");
    reward_names.push_back("thrust_tracking");
    reward_names.push_back("body_rate_tracking");
    // reward_names.push_back("thrust_rate_cost");
    // reward_names.push_back("body_rate_cost");
    reward_names.push_back("total_rew");
    return reward_names;
  }


 protected:
  int flight_mode_;

  // This might be helpful for the tracking task!
  // std::shared_ptr<RandomTrajectory> random_reference_;
  // Scalar vel_max_ = 1;

  // Timing
  Timer step_timer{"Step"};
  Timer reset_timer{"Reset"};
  Timer obs_timer{"Observation"};
  NestedTimer timer_sim{step_timer.nest("Simulation")};
  NestedTimer timer_rew{step_timer.nest("Reward")};
  NestedTimer timer_mode{step_timer.nest("Flightmode")};
  NestedTimer timer_obs{step_timer.nest("Observation")};


  // rewards
  size_t curriculum_updates_ = 0;
  size_t step_counter_ = 0;

  // Tracking
  Scalar pos_tracking_coeff_;
  Scalar lin_vel_tracking_coeff_;
  Scalar ang_vel_tracking_coeff_;
  Scalar thrust_tracking_coeff_;
  Scalar body_tracking_coeff_;

  // penalties
  Scalar thrust_rate_coeff_;
  Scalar body_rate_coeff_;
  Scalar collision_coeff_;

  std::vector<std::string> reward_names_;
};

}  // namespace flightlib
