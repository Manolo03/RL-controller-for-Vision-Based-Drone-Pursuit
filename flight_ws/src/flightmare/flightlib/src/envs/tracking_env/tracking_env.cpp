#include "flightlib/envs/tracking_env/tracking_env.hpp"
#include <algorithm>

namespace flightlib {
namespace tre = trackingenv;

TrackingEnv::TrackingEnv()
  : TrackingEnv((fs::path(getenv("FLIGHTMARE_PATH")) /
                 fs::path("flightpy/configs/tracking/config_tracking.yaml"))
                  .string(),
                0) {}

TrackingEnv::TrackingEnv(const std::string& cfg, const int env_id)
  : EnvBase(env_id) {
  if (!(file_exists(cfg))) {
    logger_.info("Loading environment from string");
    load(Yaml(cfg));
  } else {
    logger_.warn("Loading environment from file %s", cfg.c_str());
    load(Yaml(fs::path(cfg)));
  }
}

TrackingEnv::TrackingEnv(const Yaml& node, const int env_id) : EnvBase(env_id) {
  load(node);
}

TrackingEnv::~TrackingEnv() {}

bool TrackingEnv::load(const Yaml& node) {
  logger_.updateName("EnvBase" + std::to_string(env_id_));
  logger_.info("Initializing Environment...");

  node_ = node;
  bool valid = true;
  obs_dim_ = tre::kNObs;

  valid &= loadEnvironment(node);
  valid &= loadQuadrotor(node);
  valid &= loadCamera(node);
  valid &= loadRewardComponents(node);
  valid &= loadDynamicsRandomization(node);
  valid &= loadExtraInfo(node);

  reset();
  return valid;
}

bool TrackingEnv::loadRewardCoeff_(const Yaml &node_, const std::string &key, Scalar &dest) {
  bool rval = node_["rewards"]["coeffs"][key].getIfDefined(dest);
  yamlCheck(rval, "rewards | coeffs", key);
  return rval;
}


bool TrackingEnv::loadRewardComponents(const Yaml& node) {
  bool valid = true;
  valid &= node_["rewards"]["components"].getIfDefined(reward_names_);
  yamlCheck(valid, "rewards", "components");

  // --- Vision reward coeffs ---
  loadRewardCoeff_(node_, "bbox_center_coeff", bbox_center_coeff_);
  loadRewardCoeff_(node_, "bbox_area_coeff", bbox_area_coeff_);
  loadRewardCoeff_(node_, "bbox_visible_bonus", bbox_visible_bonus_);
  loadRewardCoeff_(node_, "bbox_lost_penalty", bbox_lost_penalty_);

  // --- Action regularization coeffs ---
  loadRewardCoeff_(node_, "action_effort_coeff", action_effort_coeff_);
  loadRewardCoeff_(node_, "action_smooth_coeff", action_smooth_coeff_);

  // --- Penalties ---
  loadRewardCoeff_(node_, "collision_coeff", collision_coeff_);

  // --- BBox tolerances ---
  node_["rewards"]["bbox"]["center_tol"].getIfDefined(bbox_center_tol_);
  node_["rewards"]["bbox"]["area_star"].getIfDefined(bbox_area_star_);
  node_["rewards"]["bbox"]["area_tol"].getIfDefined(bbox_area_tol_);

  rew_dim_ = reward_names_.size();
  return valid;
}


bool TrackingEnv::step(const Ref<const Vector<>> act, Ref<Vector<>> obs,
                       Ref<Vector<>> reward) {
  ScopedTicToc scoped_tic{step_timer};

  timer_sim->tic();
  stepSimulation(act);
  timer_sim->toc();

  if (random_reference_) {
    // Pass the actor’s previous state; the ref will give you a Setpoint
    const auto sp = random_reference_->getSetpoint(other_drone_quad_state_, agi_cmd_.t);
    other_drone_quad_state_ = sp.state;
  }

  // update camera pose for projection
  camera_->updatePose(agi_quad_state_.R(), agi_quad_state_.p, Eigen::Vector3d::Zero());

  // build actor corners in WORLD, project, compute bbox pixels
  last_bbox_valid_ = computeActorBBoxPixels_(last_bbox_px_);  // helper below

  timer_obs->tic();
  getObs(obs);
  timer_obs->toc();

  timer_mode->tic();
  updateFlightmode();
  timer_mode->toc();

  timer_rew->tic();
  computeReward(reward);
  timer_rew->toc();

  prev_pi_act_ = pi_act_;
  prev_agi_quad_state_ = agi_quad_state_;
  prev_agi_cmd_ = agi_cmd_;

  ++step_counter_;
  return true;
}

bool TrackingEnv::stepSimulation(const Ref<const Vector<>> act) {
  if (!act.allFinite() || act.rows() != act_dim_ || sim_dt_ <= 0) {
    logger_.error("Step Failed.");
    return false;
  }

  if (!agi_quad_state_.valid()) {
    logger_.error("QuadState is not valid in Environment %i", env_id_);
    std::cerr << agi_quad_state_ << std::endl;
  }

  flight_mode_ = tre::kFlying;

  // compute actual control command
  pi_act_ = act.cwiseProduct(act_std_) + act_mean_;

  // clip control action
  pi_act_.cwiseMax(act_min_).cwiseMin(act_max_);


  //  simulate agilicious quadrotor
  timer_sim->tic();
  agi_cmd_.t += sim_dt_;
  agi_cmd_.collective_thrust = pi_act_[0];
  agi_cmd_.omega = pi_act_.segment<3>(1);

  if (!agi_cmd_.valid()) {
    agi_cmd_.t = 0;
    agi_cmd_.collective_thrust = 9.81;
    agi_cmd_.omega.setZero();
  }


  if (!agi_simulator_->run(agi_cmd_, sim_dt_)) {
    logger_.error("Cannot run quadrotor simulator!");
  }
  agi_simulator_->getState(&agi_quad_state_);
  // camera_->updatePose(agi_quad_state_.R(), agi_quad_state_.p);

  return true;
}


bool TrackingEnv::reset() {
  ScopedTicToc scoped_tic{reset_timer};

  // Place quad in the middle of the arena
  agi_quad_state_.setZero();
  agi_quad_state_.p =
    world_bounds_.col(0) + 0.5 * (world_bounds_.col(1) - world_bounds_.col(0));

  if (!test_env_) {
    // perturb starting point but "gently" except position
    applyRandomState(1.0, 0.25, 0.2, 0.2);
  }

  // This might be helpful for the tracking task!
  // random_reference_ = std::make_unique<RandomTrajectory>(
  // 0.8 * world_bounds_, max_t_, vel_max_, 1e6 * env_id_ + time(nullptr));
  //
  // other_drone_quad_state_ = random_reference_->getStartSetpoint().state;

  const Eigen::Vector3d ctr = agi_quad_state_.p;
  unsigned seed = 1e6 * env_id_ + (unsigned)time(nullptr);
  // random_reference_ = std::make_unique<LissajousTrajectory>(ctr, seed);
  random_reference_ = std::make_unique<WaypointRandomTrajectory>(
    0.8 * world_bounds_, max_t_, vel_max_, seed);
  other_drone_quad_state_ = random_reference_->getStartSetpoint().state;
  last_bbox_valid_ = false;

  // reset agilib quad state
  if (!agi_simulator_->reset(agi_quad_state_)) {
    logger_.error("Cannot reset agi quadrotor");
  };
  agi_cmd_.t = 0.0;

  // Reset the last action
  prev_pi_act_.setZero();

  flight_mode_ = tre::kFlying;
  return true;
}


bool TrackingEnv::reset(Ref<Vector<>> obs) { return reset(); }

bool TrackingEnv::getObs(Ref<Vector<>> obs) {
  ScopedTicToc scoped_tic{obs_timer};
  if (obs.size() != tre::kNObs) {
    logger_.error("Observation dimension mismatch. %d != %d", obs.size(),
                  tre::kNObs);
    return false;
  }

  obs.segment<tre::kNObs>(0).setZero();
  obs.segment<tre::kNObsPos>(tre::kObsPos) = agi_quad_state_.p;
  obs.segment<tre::kNObsRot>(tre::kObsRot) =
    Map<Vector<>>(agi_quad_state_.R().data(), agi_quad_state_.R().size())
      .segment<tre::kNObsRot>(0);
  obs.segment<tre::kNObsVel>(tre::kObsVel) = agi_quad_state_.v;
  obs.segment<tre::kNObsOme>(tre::kObsOme) = agi_quad_state_.w;
  obs.segment<TrackingEnv::act_dim_>(tre::kNObsPrevAct) = prev_pi_act_;
  const double W = camera_->getWidth();
  const double H = camera_->getHeight();
  Eigen::Vector4d bb_norm = last_bbox_px_;
  bb_norm[0] /= W; bb_norm[2] /= W;
  bb_norm[1] /= H; bb_norm[3] /= H;

  obs.segment<tre::kNObsBBox>(tre::kObsBBox) = last_bbox_valid_
      ? bb_norm
      : Eigen::Vector4d::Zero();

  if (!obs.array().isFinite().all()) {
    logger_.error("Observation is not finite");
    std::cerr << agi_quad_state_ << std::endl;
    std::cerr << other_drone_quad_state_ << std::endl;
    std::cerr << obs << std::endl;
  }
  return true;
}

bool TrackingEnv::computeReward(Ref<Vector<>> reward) {
  // ===== Vision-based terms from the bounding box =====
  const Scalar W = camera_->getWidth();
  const Scalar H = camera_->getHeight();

  // Tunables (loaded in loadRewardComponents)
  const Scalar center_tol      = bbox_center_tol_;
  const Scalar area_star       = bbox_area_star_;
  const Scalar area_tol        = bbox_area_tol_;
  const Scalar w_center        = bbox_center_coeff_;
  const Scalar w_area          = bbox_area_coeff_;
  const Scalar w_visible_bonus = bbox_visible_bonus_;
  const Scalar w_lost_penalty  = bbox_lost_penalty_;

  Scalar r_center = Scalar(0), r_area = Scalar(0), r_visible = Scalar(0);

  if (last_bbox_valid_) {
    // center (normalized to [0,1])
    const Scalar uc = (last_bbox_px_[0] + last_bbox_px_[2]) / (Scalar(2) * W);
    const Scalar vc = (last_bbox_px_[1] + last_bbox_px_[3]) / (Scalar(2) * H);

    // area (normalized by image area)
    const Scalar A  = ((last_bbox_px_[2]-last_bbox_px_[0]) *
                       (last_bbox_px_[3]-last_bbox_px_[1])) / (W*H);

    // center error → [0,1]
    const Scalar du = uc - Scalar(0.5);
    const Scalar dv = vc - Scalar(0.5);
    const Scalar e_center   = Eigen::numext::sqrt(du*du + dv*dv);
    const Scalar e_center_n = std::min<Scalar>(Scalar(1),
                              e_center / std::max<Scalar>(Scalar(1e-6), center_tol));
    r_center = w_center * (Scalar(1) - e_center_n);

    // scale error → [0,1]
    const Scalar e_area   = Eigen::numext::abs(A - area_star);
    const Scalar e_area_n = std::min<Scalar>(Scalar(1),
                              e_area / std::max<Scalar>(Scalar(1e-6), area_tol));
    r_area = w_area * (Scalar(1) - e_area_n);

    // small bonus while the target is visible
    r_visible = w_visible_bonus;
  } else {
    // small penalty when target is out of FOV (no positive vision signal)
    r_visible = -w_lost_penalty;
  }

  // ===== Control regularization (no world targets used) =====
  const Scalar effort_coeff = action_effort_coeff_; // e.g. 0.05
  const Scalar smooth_coeff = action_smooth_coeff_; // e.g. 0.05

  const Scalar thrust_norm = std::max<Scalar>(Scalar(1e-6), act_std_[0]);
  const Eigen::Array<Scalar,3,1> rate_norm =
      act_std_.template segment<3>(1).array().abs() + Scalar(1e-6);

  const Scalar effort_thrust =
      std::min<Scalar>(Scalar(1), Eigen::numext::abs(pi_act_[0]) / thrust_norm);
  const Scalar effort_rates =
      std::min<Scalar>(Scalar(1),
        (pi_act_.template segment<3>(1).array() / rate_norm).matrix().norm());

  const Scalar p_effort = effort_coeff * (Scalar(0.5)*effort_thrust + Scalar(0.5)*effort_rates);

  // Smoothness
  const Eigen::Matrix<Scalar,4,1> dact = (pi_act_ - prev_pi_act_).template cast<Scalar>();
  const Scalar d_thrust =
      std::min<Scalar>(Scalar(1), Eigen::numext::abs(dact[0]) / thrust_norm);
  const Scalar d_rates =
      std::min<Scalar>(Scalar(1),
        (dact.template segment<3>(1).array().abs().matrix()
          .cwiseQuotient(rate_norm.matrix())).norm());

  const Scalar p_smooth = smooth_coeff * (Scalar(0.5)*d_thrust + Scalar(0.5)*d_rates);

  // ===== Sum up =====
  const Scalar r_bbox = r_center + r_area + r_visible;
  const Scalar penalties = p_effort + p_smooth;
  const Scalar total = r_bbox - penalties;

  // ["bbox_center","bbox_area","bbox_visible","-effort","-smooth","total"]
  reward.resize(6);
  reward << r_center, r_area, r_visible, -p_effort, -p_smooth, total;
  return true;
}


bool TrackingEnv::updateFlightmode() {
  flight_mode_ = tre::kFlying;

  if (agi_quad_state_.p(2) < world_bounds_(2, 0) ||
      agi_quad_state_.p(2) > world_bounds_(2, 1) ||
      agi_quad_state_.p(0) < world_bounds_(0, 0) ||
      agi_quad_state_.p(0) > world_bounds_(0, 1) ||
      agi_quad_state_.p(1) < world_bounds_(1, 0) ||
      agi_quad_state_.p(1) > world_bounds_(1, 1)) {
    flight_mode_ = tre::kCrashWorld;
  }

  if (agi_cmd_.t > max_t_ && !test_env_) {
    flight_mode_ = tre::kEpisodeDone;
  }
  return true;
}

bool TrackingEnv::isTerminalState(Scalar& reward) const {
  switch (flight_mode_) {
    case tre::kEpisodeDone:
      reward = 0;
      return true;
    case tre::kFlying:
      reward = 0;
      return false;
    case tre::kCrashWorld:
      reward = collision_coeff_;
      return true;
    default:
      reward = 0;
      return false;
  }
}

void TrackingEnv::updateExtraInfo(void) {
  extra_info_["flightmode"] = flight_mode_;
  extra_info_["time"] = agi_cmd_.t;
}

void TrackingEnv::curriculumUpdate(void) {}

void TrackingEnv::setTestMode(bool test_mode) { test_env_ = test_mode; }

std::vector<Eigen::Vector3d> TrackingEnv::actorCuboidBody_() const {
  const double diag = 0.26, h = 0.08;
  const double side = diag / std::sqrt(2.0);
  const double a = 0.5*side, hz = 0.5*h;
  return {
    {+a,+a,+hz},{+a,-a,+hz},{-a,-a,+hz},{-a,+a,+hz},
    {+a,+a,-hz},{+a,-a,-hz},{-a,-a,-hz},{-a,+a,-hz}
  };
}

bool TrackingEnv::computeActorBBoxPixels_(Eigen::Vector4d& xyxy) {
  const auto cornersB = actorCuboidBody_();
  const int N = static_cast<int>(cornersB.size());

  Eigen::MatrixXd P(N,3);
  const auto R_WB = other_drone_quad_state_.R();
  const auto t_WB = other_drone_quad_state_.p;
  for (int i=0;i<N;++i)
    P.row(i) = (R_WB * cornersB[i] + t_WB).transpose();

  auto UVZ = camera_->projectPoints(P, /*is_homogeneous=*/false);

  double xmin=1e12,ymin=1e12,xmax=-1e12,ymax=-1e12; int used=0;
  for (int i=0;i<UVZ.rows();++i) {
    const double u=UVZ(i,0), v=UVZ(i,1);
    if (!std::isfinite(u) || !std::isfinite(v)) continue;
    xmin=std::min(xmin,u); ymin=std::min(ymin,v);
    xmax=std::max(xmax,u); ymax=std::max(ymax,v);
    ++used;
  }
  if (used==0) return false;

  const double W = camera_->getWidth();
  const double H = camera_->getHeight();

  xmin = std::clamp(xmin, 0.0, W - 1.0);
  ymin = std::clamp(ymin, 0.0, H - 1.0);
  xmax = std::clamp(xmax, 0.0, W - 1.0);
  ymax = std::clamp(ymax, 0.0, H - 1.0);

  if (xmax <= xmin || ymax <= ymin) return false;
  xyxy = {xmin,ymin,xmax,ymax};
  return true;
}

}  // namespace flightlib
