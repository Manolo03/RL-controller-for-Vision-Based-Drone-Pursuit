//
// This is inspired by RaiGym, thanks.
// https://raisim.com/
//
#pragma once

// standard library
#include <unistd.h>

#include <cmath>
#include <memory>
#include <random>
#include <unordered_map>
#include <vector>

// flightlib
#include "flightlib/common/utils.hpp"
#include "flightlib/envs/env_base.hpp"
#include "flightlib/sensors/camera.hpp"

// agilib
#include "agilib/math/types.hpp"
#include "agilib/reference/trajectory_reference/random_trajectory.hpp"
#include "agilib/reference/trajectory_reference/random_walk_trajectory.hpp"
#include "agilib/simulator/quadrotor_simulator.hpp"
#include "agilib/simulator/simulator_params.hpp"
#include "agilib/types/command.hpp"
#include "agilib/types/quad_state.hpp"
#include "agilib/types/quadrotor.hpp"
#include "agilib/utils/file_utils.hpp"
#include "agilib/utils/logger.hpp"
#include "agilib/utils/yaml.hpp"

using namespace agi;

namespace flightlib {

class EnvBase {
 public:
  EnvBase() = default;
  EnvBase(const int env_id) : env_id_(env_id){};
  virtual ~EnvBase() = 0;

  // (pure virtual) public methods (has to be implemented by child classes)
  virtual bool load(const Yaml& node) = 0;
  virtual bool reset(Ref<Vector<>> obs) = 0;
  virtual bool step(const Ref<const Vector<>> act, Ref<Vector<>> obs,
                    Ref<Vector<>> reward) = 0;
  virtual bool getObs(Ref<Vector<>> obs) = 0;

  // (virtual) public methods (implementations are optional.)
  virtual void curriculumUpdate();
  virtual void updateExtraInfo();
  virtual bool isTerminalState(Scalar& reward) const;
  virtual bool getQuadAct(Ref<Vector<>> act) const;
  virtual bool getQuadState(Ref<Vector<>> act) const;
  virtual void setQuadState(const Ref<const Vector<>> state);
  virtual bool getQuadIMU(Ref<Vector<>> imu) const;

  // auxilirary functions
  inline void setSeed(const int seed) { rg_.seed(seed); };
  inline int getObsDim() const { return obs_dim_; };
  inline int getActDim() const { return act_dim_; };
  inline int getRewDim() const { return rew_dim_; };
  inline Scalar getSimTimeStep() const { return sim_dt_; };
  inline int getExtraInfoDim() const { return extra_info_.size(); };
  inline Scalar getMaxT() const { return max_t_; };


  // public variables
  std::unordered_map<std::string, float> extra_info_;

 protected:
  Logger logger_{"TrackingEnv"};

  bool yamlCheck(const bool valid, const std::string& category,
                 const std::string& key) const;

  // Dynamics randomization parameters (how much to randomize mass, inertia,
  // etc.)
  bool loadDynamicsRandomization(const Yaml& node);

  // Extra information (passed as a dict to the Python side)
  bool loadExtraInfo(const Yaml& env_cfg);

  // Environment parameters (size, simulation time step, etc.)
  bool loadEnvironment(const Yaml& env_cfg);

  // Quadrotor parameters (mass, inertia, drag, thrust, etc.)
  bool loadQuadrotor(const Yaml& node);

  // Camera parameters (field of view, resolution, etc.)
  bool loadCamera(const Yaml& node);


  // Any inherited function can provide its own implementation
  // Domain Randomization
  Scalar getRandomDelay();
  bool applyRandomMass();
  bool applyRandomInertia();
  bool applyRandomDrag();
  bool applyRandomThrust();
  bool applyRandomState(float rand_pos = 1.0, float rand_vel = 1.0,
                        float rand_att = 1.0, float rand_ome = 1.0);
  Vector<3> getRandomPositionDelta();

  int env_id_;
  Yaml node_;

  // environment parameters
  std::shared_ptr<QuadrotorSimulator> agi_simulator_;
  Quadrotor agi_quad_nominal_;
  std::shared_ptr<Camera> camera_;
  Matrix<3, 2> world_bounds_;

  // quadrotor parameters
  Scalar derated_thrust_max_;
  Vector<3> camera_rot_degree_;
  QuadState other_drone_quad_state_;
  QuadState agi_quad_state_;
  QuadState prev_agi_quad_state_;
  Command agi_cmd_;
  Command prev_agi_cmd_;

  // observation and action dimenstions (for Reinforcement learning)
  int obs_dim_;
  static constexpr int act_dim_ = 4;
  static constexpr int thrust_act_idx_ = 0;
  static constexpr int thrust_act_ndim_ = 1;
  static constexpr int body_rate_act_idx_ = 1;
  static constexpr int body_rate_act_ndim_ = 3;
  int rew_dim_;

  // robot observations and actions
  Vector<act_dim_> pi_act_;
  Vector<act_dim_> prev_pi_act_;
  Vector<act_dim_> act_mean_;
  Vector<act_dim_> act_std_;
  Vector<act_dim_> act_min_;
  Vector<act_dim_> act_max_;

  // control time step
  Scalar sim_dt_;
  Scalar max_t_;

  bool test_env_{false};

  // random variable generator
  std::normal_distribution<Scalar> norm_dist_{0.0, 1.0};
  std::uniform_real_distribution<Scalar> uniform_dist_{-1.0, 1.0};
  std::uniform_real_distribution<Scalar> uni_01_dist_{0.0, 1.0};
  std::random_device rd_;
  mutable std::mt19937 rg_{rd_()};

  // Domain Randomization
  Scalar mass_rd_coeff_{0.0};
  Scalar drag_rd_coeff_{0.0};
  Scalar thrust_rd_coeff_{0.0};
  Scalar inertia_rd_coeff_{0.0};
  Scalar delay_rd_coeff_{0.0};
  Scalar dynamics_randomization_{1.0};
  Vector<3> init_pos_rd_{0, 0, 0};
  Vector<3> init_vel_rd_{0, 0, 0};
  Vector<3> init_att_rd_{0, 0, 0};
  Vector<3> init_ome_rd_{0, 0, 0};
};

}  // namespace flightlib
