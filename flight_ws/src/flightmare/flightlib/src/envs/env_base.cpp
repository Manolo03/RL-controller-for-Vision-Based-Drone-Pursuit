#include "flightlib/envs/env_base.hpp"
#include <agilib/math/types.hpp>

namespace flightlib {

EnvBase::~EnvBase() {}

void EnvBase::curriculumUpdate() {}

void EnvBase::updateExtraInfo() {}

bool EnvBase::isTerminalState(Scalar& reward) const {
  reward = 0.f;
  return false;
}

bool EnvBase::yamlCheck(const bool valid, const std::string& category,
                        const std::string& key) const {
  if (!valid) {
    logger_.fatal(
      "Cannot load configuration. One of the keys %s | %s does not exist",
      category.c_str(), key.c_str());
    return false;
  }
  return true;
}


bool EnvBase::loadEnvironment(const Yaml& node) {
  // load environment
  bool valid = true;
  valid &= node_["environment"]["sim_dt"].getIfDefined(sim_dt_);
  valid &= node_["environment"]["max_t"].getIfDefined(max_t_);
  valid &= node_["environment"]["world_bounds"].getIfDefined(world_bounds_);
  yamlCheck(valid, "environment", "sim_dt, max_t, world_bounds");

  // print size of the world to check if the yaml is loaded correctly
  logger_.info("World size: %f x %f x %f",
               (world_bounds_(0, 1) - world_bounds_(0, 0)),
               (world_bounds_(1, 1) - world_bounds_(1, 0)),
               (world_bounds_(2, 1) - world_bounds_(2, 0)));
  return valid;
}

bool EnvBase::loadExtraInfo(const Yaml& node) {
  bool valid = true;
  std::vector<std::string> info_names;
  valid &= node_["extra_infos"]["components"].getIfDefined(info_names);
  yamlCheck(valid, "extra_infos", "components");

  if (valid) {
    for (std::string name : info_names) {
      extra_info_.insert({name, 0.0});
    }
  }
  return valid;
}

bool EnvBase::loadDynamicsRandomization(const Yaml& node) {
  bool valid = true;
  valid &= node_["randomization"]["dynamics_randomization_init"].getIfDefined(
    dynamics_randomization_);
  valid &= node_["randomization"]["random_mass"].getIfDefined(mass_rd_coeff_);
  valid &=
    node_["randomization"]["random_inertia"].getIfDefined(inertia_rd_coeff_);
  valid &= node_["randomization"]["random_drag"].getIfDefined(drag_rd_coeff_);
  valid &= node_["randomization"]["random_delay"].getIfDefined(delay_rd_coeff_);
  valid &=
    node_["randomization"]["random_thrust_map"].getIfDefined(thrust_rd_coeff_);
  valid &= node_["randomization"]["rand_init_pos"].getIfDefined(init_pos_rd_);
  valid &= node_["randomization"]["rand_init_vel"].getIfDefined(init_vel_rd_);
  valid &= node_["randomization"]["rand_init_att"].getIfDefined(init_att_rd_);
  valid &= node_["randomization"]["rand_init_ome"].getIfDefined(init_ome_rd_);
  yamlCheck(valid, "randomization",
            "dynamics_randomization_init, random_mass, random_inertia, "
            "random_drag, random_delay, rand_init_pos_[x,y,z], "
            "rand_init_vel_, rand_init_att_, rand_init_ome_");
  return valid;
}

bool EnvBase::loadCamera(const Yaml& node) {
  bool valid = true;
  valid &= node_["rgb_camera"]["r_BC"].getIfDefined(camera_rot_degree_);
  yamlCheck(valid, "rgb_camera", "r_BC");

  std::string camera_file;
  valid &= node_["rgb_camera"]["camera_config"].getIfDefined(camera_file);
  yamlCheck(valid, "rgb_camera", "camera_config");

  std::string camera_cfg_path = getenv("FLIGHTMARE_PATH") +
                                std::string("/flightpy/configs/") +
                                camera_file + ".yaml";
  if (!(file_exists(camera_cfg_path))) {
    logger_.error("Camera configuration file %s does not exists.",
                  camera_cfg_path.c_str());
    return false;
  }
  camera_ = std::make_shared<Camera>(camera_cfg_path, camera_rot_degree_);
  return valid;
}

bool EnvBase::loadQuadrotor(const Yaml& node) {
  const fs::path agi_param_directory =
    getenv("AGI_PATH") + std::string("/agilib/params/");
  std::string filename;
  if (!node_["environment"]["simulation_file"].getIfDefined(filename)) {
    filename = "simulation.yaml";
    std::cerr << "No simulation file defined. Using default: " << filename
              << std::endl;
  }

  SimulatorParams param(agi_param_directory / filename, agi_param_directory);
  agi_simulator_ = std::make_unique<QuadrotorSimulator>(param);
  agi_simulator_->getQuadrotor(&agi_quad_nominal_);
  if (env_id_ == 0) {
    logger_ << "Quadrotor from "
            << agi_param_directory / fs::path("quads") / filename << std::endl;
    logger_.info("Nominal quadrotor model");
    logger_ << agi_quad_nominal_ << std::endl;
  }

  // get maximum values for control signal normalization
  const Scalar mass = agi_quad_nominal_.m_;

  bool derated =
    node["environment"]["derated_thrust_max"].getIfDefined(derated_thrust_max_);
  const Scalar quad_max_force =
    (derated ? derated_thrust_max_ : agi_quad_nominal_.thrust_max_) * 4;
  const Vector<3> max_omega = agi_quad_nominal_.omega_max_;

  // compute the mean and standard deviation of the action
  act_mean_ << quad_max_force / (mass * 2), 0.0, 0.0, 0.0;
  act_std_ << quad_max_force / (mass * 2), max_omega[0], max_omega[1],
    max_omega[2];

  // compute min and  max control command
  act_min_ << 0.0, -max_omega[0], -max_omega[1], -max_omega[2];
  act_max_ << quad_max_force / mass, max_omega[0], max_omega[1], max_omega[2];

  logger_.info("Using %s quadrotor with max thrust %5.2f",
               derated ? "derated" : "nominal", quad_max_force);

  // some resets
  pi_act_.setZero();
  return true;
}


void EnvBase::setQuadState(const Ref<const Vector<>> vec_state) {
  if (vec_state.size() != QS::SIZE || !vec_state.allFinite()) {
    logger_.error("Cannot set Quadrotor state.");
  }
  agi_quad_state_.setZero();
  agi_quad_state_.t = 0;
  agi_quad_state_.x = vec_state;

  // reset agilib quad state
  if (!agi_simulator_->reset(agi_quad_state_)) {
    logger_.error("Cannot reset agi quadrotor");
  };

  agi_cmd_.t = 0.0;
}

bool EnvBase::getQuadAct(Ref<Vector<>> act) const {
  if (agi_cmd_.t >= 0.0 && pi_act_.allFinite() &&
      (act.size() == pi_act_.size())) {
    act = pi_act_;
    return true;
  }
  logger_.error("Cannot get quadrotor action");
  return false;
}

bool EnvBase::getQuadState(Ref<Vector<>> obs) const {
  if (agi_quad_state_.t >= 0.0 && (obs.rows() == QS::SIZE)) {
    obs << agi_quad_state_.x;
    return true;
  }
  logger_.error("Cannot get quadrotor states");
  return false;
}

bool EnvBase::getQuadIMU(Ref<Vector<>> imu) const {
  if (agi_quad_state_.t >= 0.0 && (imu.rows() == 6)) {
    imu << agi_simulator_->getIMUMeasurement();
    return true;
  }
  logger_.error("Cannot get quadrotor IMU");
  return false;
}

bool EnvBase::applyRandomMass() {
  const Scalar mass =
    agi_quad_nominal_.m_ *
    (1 + dynamics_randomization_ * uniform_dist_(rg_) * mass_rd_coeff_);
  Quadrotor agi_quad_dynamics = agi_simulator_->getQuadrotor();
  agi_quad_dynamics.m_ = mass;
  return agi_simulator_->updateQuad(agi_quad_dynamics);
}

bool EnvBase::applyRandomInertia() {
  const ArrayVector<3> rnd3 = ArrayVector<3>::NullaryExpr(
    [this]() { return this->uniform_dist_(this->rg_); });
  Vector<3> J = agi_quad_nominal_.J_.diagonal().array() *
                (ArrayVector<3>::Ones() +
                 dynamics_randomization_ * rnd3 * inertia_rd_coeff_);
  Quadrotor agi_quad_dynamics = agi_simulator_->getQuadrotor();
  agi_quad_dynamics.J_.diagonal() = J;
  agi_quad_dynamics.J_inv_ = agi_quad_dynamics.J_.inverse();
  return agi_simulator_->updateQuad(agi_quad_dynamics);
}

bool EnvBase::applyRandomDrag() {
  const ArrayVector<3> rnd3 = ArrayVector<3>::NullaryExpr(
    [this]() { return this->uniform_dist_(this->rg_); });
  const Vector<3> coeff_1 =
    agi_quad_nominal_.aero_coeff_1_.array() *
    (ArrayVector<3>::Ones() + dynamics_randomization_ * rnd3 * drag_rd_coeff_);
  const Scalar coeff_h =
    agi_quad_nominal_.aero_coeff_h_ *
    (1 + dynamics_randomization_ * uniform_dist_(rg_) * drag_rd_coeff_);

  Quadrotor agi_quad_dynamics = agi_simulator_->getQuadrotor();
  agi_quad_dynamics.aero_coeff_1_ = coeff_1;
  agi_quad_dynamics.aero_coeff_h_ = coeff_h;
  return agi_simulator_->updateQuad(agi_quad_dynamics);
}

bool EnvBase::applyRandomThrust() {
  const ArrayVector<3> rnd3 = ArrayVector<3>::NullaryExpr(
    [this]() { return this->uniform_dist_(this->rg_); });
  const Vector<3> thrust_map =
    agi_quad_nominal_.thrust_map_.array() *
    (ArrayVector<3>::Ones() +
     dynamics_randomization_ * rnd3 * thrust_rd_coeff_);

  Quadrotor agi_quad_dynamics = agi_simulator_->getQuadrotor();
  agi_quad_dynamics.thrust_map_ = thrust_map;
  agi_simulator_->updateQuad(agi_quad_dynamics);
  return true;
}

Scalar EnvBase::getRandomDelay() {
  return dynamics_randomization_ * (0.5 * (uniform_dist_(rg_) + 1)) *
         delay_rd_coeff_;
}

Vector<3> EnvBase::getRandomPositionDelta() {
  return dynamics_randomization_ * Vector<3>::Random().array() *
         init_pos_rd_.array();
}

bool EnvBase::applyRandomState(float rand_pos, float rand_vel, float rand_att,
                               float rand_ome) {
  // Randomly sample all points in the world bounds
  // agi_quad_state_.p += Vector<3>::Random().array() *
  //                       init_pos_rd_.array() * rand_pos)
  //                        .matrix();
  auto world_bounds_vec = 0.5 * (world_bounds_.col(1) - world_bounds_.col(0));
  agi_quad_state_.p += (Vector<3>::Random().array() * world_bounds_vec.array()).matrix();

  const Vector<3> rpy = Vector<3>::Random().array() * init_att_rd_.array() *
                        rand_att * M_PI / 180.0;
  agi_quad_state_.q((AngleAxis(rpy(0), Vector<3>::UnitX()) *
                     AngleAxis(rpy(1), Vector<3>::UnitY()) *
                     AngleAxis(rpy(2), Vector<3>::UnitZ())) *
                    agi_quad_state_.q());
  agi_quad_state_.v += (dynamics_randomization_ * Vector<3>::Random().array() *
                        init_vel_rd_.array() * rand_vel)
                         .matrix();
  agi_quad_state_.w += (dynamics_randomization_ * Vector<3>::Random().array() *
                        init_ome_rd_.array() * rand_ome)
                         .matrix() *
                       M_PI / 180.0;
  agi_simulator_->setState(agi_quad_state_);
  return true;
}


}  // namespace flightlib
