#pragma once

// std lib
#include <agilib/math/types.hpp>
#include <agilib/utils/yaml.hpp>

// flightlib
#include "flightlib/envs/env_base.hpp"
#include "flightlib/envs/tracking_env/waypoint_random_trajectory.hpp"
#include "flightlib/envs/tracking_env/lissajous_trajectory.hpp"
#include "flightlib/envs/tracking_env/actor_drone_path.hpp"

#include <Eigen/Dense>
#include <vector>
#include <random>
#include <cstdint>
#include <algorithm>
#include <cmath>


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
  // 4 previous action
  // 4 bounding box (xyxy)
  kObs = 0,
  kObsPos = 0,
  kObsRot = 3,
  kObsVel = 9,
  kObsOme = 12,
  kObsPrevAct = 15, // 4
  // kObsActorPos = 19, // 3
  kObsBBox = 19, // 4

  kNObsPos = 3,
  kNObsRot = 6,
  kNObsVel = 3,
  kNObsOme = 3,
  kNObsBBox = 4,

  // Index at which observations that require history to be saved
  kBufObsStart = 15, // End of current state. Everything else is persisted for simplicity
  kNBufObs = 4 + kNObsBBox, // + kNObsPos // Dimension of observations to save (prev action + actor pos)
  kObsBufferLength = 2, // Time length of the buffer. 0 means it's disabled
  kAvgEnabled = 1,

  kNObs = kBufObsStart + (kNBufObs * (kObsBufferLength+1)) + (kNBufObs * kAvgEnabled)

};

}  // namespace trackingenv

class TrackingEnv : public EnvBase {
 private:
  bool loadRewardCoeff_(const Yaml &node_, const std::string &key, Scalar &dest);
  protected:
  std::unique_ptr<ActorDronePath> actor_path_;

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
  bool getActorState(Ref<Vector<>> act) const;
  void logStepCSV(const std::string &log_dir, const int episode_id,const bool append);

  void placeCameraDrone(const Matrix<3, 2>& bounds, unsigned seed);

  void addAvgObs(Ref<Vector<>> obs);
  // ----------------------------------------------

  std::random_device rd;
  std::mt19937 gen;
  std::uniform_real_distribution<> noise_dist;


  // ------ Load parameters from the YAML file ------
  bool load(const Yaml &env_cfg) override;

  // Curriculum parameters (how to change the environment over time)
  bool loadCurriculum(const Yaml &node) { return true; }

  // Reward components (progress, view, state omega, etc.)
  bool loadRewardComponents(const Yaml &node);

  // Extra Info
  bool loadAdditionalParams(const Yaml &node);

  // ----------------------------------------------


  // The inherited classes should use the provided implementation
  int getFlightmode() const { return flight_mode_; }
  const std::vector<std::string> getRewardNames() const {
    std::vector<std::string> reward_names;
    reward_names.push_back("pos_tracking_xy");
    reward_names.push_back("pos_tracking_z");
    reward_names.push_back("bbox_center_offset");
    reward_names.push_back("bbox_center_motion");
    reward_names.push_back("lin_vel_tracking");
    reward_names.push_back("ang_vel_tracking");
    reward_names.push_back("lin_vel_tracking_actor_camera");
    reward_names.push_back("thrust_tracking");
    reward_names.push_back("body_rate_tracking");
    reward_names.push_back("thrust_rate_cost");
    reward_names.push_back("body_rate_cost");
    reward_names.push_back("total_rew");
    return reward_names;
  }


 protected:
  int flight_mode_;

  // This might be helpful for the tracking task!
  // std::shared_ptr<RandomTrajectory> random_reference_;
  // Scalar vel_max_ = 1;

  bool computeActorBBoxPixels_(Eigen::Vector4d& xyxy);
  std::vector<Eigen::Vector3d> actorCuboidBody_() const;

  // Timing
  Timer step_timer{"Step"};
  Timer reset_timer{"Reset"};
  Timer obs_timer{"Observation"};
  NestedTimer timer_sim{step_timer.nest("Simulation")};
  NestedTimer timer_rew{step_timer.nest("Reward")};
  NestedTimer timer_mode{step_timer.nest("Flightmode")};
  NestedTimer timer_obs{step_timer.nest("Observation")};

  // custom lissajous trajectory for the actor drone to follow
  // std::unique_ptr<LissajousTrajectory> random_reference_;

  // random agi trajectory for the target
  std::shared_ptr<RandomTrajectory> random_reference_;
  Scalar vel_max_ = 1.0;   // avg speed for AGI refs (can be tuned)

  // For any observations that require history
  std::deque<Eigen::VectorXd> obs_buffer_;
  bool addToObsBuffer(const Eigen::VectorXd &curr_obs);
  bool appendObsBufferToObs(Ref<Vector<>> obs);

  // Bounding Box Velocity Reward
  Eigen::Vector2d prev_bb_center_px_ = Eigen::Vector2d::Zero();
  Scalar prev_t_ = 0.0;

  int current_episode_id_ = 0;

  // bounding box
  Eigen::Vector4d last_bbox_px_;
  bool last_bbox_valid_ = false;

  // rewards
  size_t curriculum_updates_ = 0;
  size_t step_counter_ = 0;

  // Tracking
  Scalar pos_tracking_coeff_xy_;
  Scalar pos_tracking_coeff_z_;
  Scalar bbox_center_offset_coeff_;
  Scalar bbox_center_motion_coeff_;
  Scalar lin_vel_tracking_coeff_;
  Scalar ang_vel_tracking_coeff_;
  Scalar lin_vel_tracking_actor_camera_coeff_;
  Scalar thrust_tracking_coeff_;
  Scalar body_tracking_coeff_;

  // penalties
  Scalar thrust_rate_coeff_;
  Scalar body_rate_coeff_;
  Scalar collision_coeff_;

  std::vector<std::string> reward_names_;
};



}  // namespace flightlib
