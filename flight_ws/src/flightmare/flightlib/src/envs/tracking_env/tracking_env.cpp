#include "flightlib/envs/tracking_env/tracking_env.hpp"

#include <agilib/math/types.hpp>
#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <fstream>
#include <iomanip>
#include <memory>

#include "flightlib/envs/tracking_env/actor_drone_path.hpp"

static inline void writeTrajectoryCSV(const agi::ActorDronePath& traj,
                                      const std::string& filepath,
                                      int N = 1500) {
  std::ofstream f(filepath);
  f << std::fixed << std::setprecision(6);
  f << "t,x,y,z\n";
  const double T = static_cast<double>(traj.duration());
  if (N < 2) N = 2;
  for (int i = 0; i < N; ++i) {
    double t = (T * i) / (N - 1);
    Eigen::Vector3d p = traj.sampleAt(t);
    f << t << "," << p.x() << "," << p.y() << "," << p.z() << "\n";
  }
}


namespace flightlib {
namespace tre = trackingenv;

static Scalar h_of(Scalar x, Scalar d_des=1.5) {
  const Scalar ax = std::abs(x);
  const Scalar d = std::abs(ax - d_des);
  return (ax < d_des)
        ? 8 * std::exp(-(d * d) * 0.5) - 7
        : Scalar(0.0);
}

static Scalar p_of(Scalar x, Scalar d_des=1.5) {
  const Scalar ax = std::abs(x);
  const Scalar d = std::abs(ax - d_des);
  return (ax >= d_des)
        ? std::exp(-(d * d) * 0.4)
        : Scalar(0.0);
}

TrackingEnv::TrackingEnv()
  : TrackingEnv((fs::path(getenv("FLIGHTMARE_PATH")) /
                 fs::path("flightpy/configs/tracking/config_tracking.yaml"))
                  .string(),
                0) {}

TrackingEnv::TrackingEnv(const std::string& cfg, const int env_id)
  : EnvBase(env_id), gen(rd()), noise_dist(-5, 5) {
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
  // valid &= loadAdditionalParams(node);

  reset();
  return valid;
}

bool TrackingEnv::loadAdditionalParams(const Yaml &node) {
  bool valid = true;
  return valid;
}

bool TrackingEnv::loadRewardCoeff_(const Yaml& node_, const std::string& key,
                                   Scalar& dest) {
  bool rval = node_["rewards"]["coeffs"][key].getIfDefined(dest);
  yamlCheck(rval, "rewards | coeffs", key);
  return rval;
}


bool TrackingEnv::loadRewardComponents(const Yaml& node) {
  bool valid = true;
  valid &= node_["rewards"]["components"].getIfDefined(reward_names_);
  yamlCheck(valid, "rewards", "components");

  // Tracking Rewards
  loadRewardCoeff_(node_, "pos_tracking_coeff_xy", pos_tracking_coeff_xy_);
  loadRewardCoeff_(node_, "pos_tracking_coeff_z", pos_tracking_coeff_z_);
  loadRewardCoeff_(node_, "bbox_center_offset_coeff", bbox_center_offset_coeff_);
  loadRewardCoeff_(node_, "bbox_center_motion_coeff", bbox_center_motion_coeff_);

  loadRewardCoeff_(node_, "lin_vel_tracking_coeff", lin_vel_tracking_coeff_);
  loadRewardCoeff_(node_, "ang_vel_tracking_coeff", ang_vel_tracking_coeff_);
  loadRewardCoeff_(node_, "lin_vel_tracking_actor_camera_coeff", lin_vel_tracking_actor_camera_coeff_);

  // Penalties
  loadRewardCoeff_(node_, "collision_coeff", collision_coeff_);
  loadRewardCoeff_(node_, "thrust_tracking_coeff", thrust_tracking_coeff_);
  loadRewardCoeff_(node_, "body_rate_tracking_coeff", body_tracking_coeff_);
  loadRewardCoeff_(node_, "thrust_rate_coeff", thrust_rate_coeff_);
  loadRewardCoeff_(node_, "body_rate_coeff", body_rate_coeff_);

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
    const auto sp =
      random_reference_->getSetpoint(other_drone_quad_state_, agi_cmd_.t);
    other_drone_quad_state_ = sp.state;
  }

  // update camera pose for projection
  camera_->updatePose(agi_quad_state_.R(), agi_quad_state_.p,
                      Eigen::Vector3d::Zero());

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

  if (last_bbox_valid_) {
    prev_bb_center_px_ = Eigen::Vector2d{
      0.5 * (last_bbox_px_[0] + last_bbox_px_[2]) / camera_->getWidth(),
      0.5 * (last_bbox_px_[1] + last_bbox_px_[3]) / camera_->getHeight()
    };
  }
  prev_t_ = agi_cmd_.t;

  prev_pi_act_ = pi_act_;
  prev_agi_quad_state_ = agi_quad_state_;
  prev_agi_cmd_ = agi_cmd_;

  // if (step_counter_ <= 2 && env_id_ <= 10 && current_episode_id_ <= 2)
  //   logStepCSV("/home/ubuntu/workspace/flight_ws/src/flightmare/flightpy/logs", current_episode_id_, true);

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


inline Eigen::Matrix<double, 3, 2> shrinkCentered(Eigen::Matrix<double, 3, 2> W,
                                                  double s) {
  const Eigen::Vector3d c = 0.5 * (W.col(0) + W.col(1));
  const Eigen::Vector3d r = 0.5 * (W.col(1) - W.col(0)) * s;
  W.col(0) = c - r;
  W.col(1) = c + r;
  return W;
}

void TrackingEnv::placeCameraDrone(const Matrix<3, 2>& bounds, unsigned seed) {
  // Place camera drone according to the other drone so that it's always visible in the first frame
  const Eigen::Vector3d p_actor0 = other_drone_quad_state_.p;

  std::mt19937 rng(seed ? seed : std::random_device{}());
  // --- 3) Choose camera position on ~1.5 m sphere around actor, but shrink
  //         the radius along the chosen direction to stay within bounds.
  std::uniform_real_distribution<Scalar> Uaz(-M_PI, M_PI);
  std::uniform_real_distribution<Scalar> Uel(-10.0 * M_PI/180.0, 10.0 * M_PI/180.0); // ±10°
  std::normal_distribution<Scalar>       Uzj(0.0, 0.15); // small z jitter

  const Scalar R_nominal = 1.5;     // desired distance
  const Scalar az = Uaz(rng);
  const Scalar el = Uel(rng);

  // Unit vector FROM actor TO camera (spherical coordinates)
  Eigen::Vector3d u_ac(
    std::cos(el) * std::cos(az),
    std::cos(el) * std::sin(az),
    std::sin(el)
  );

  // Compute maximum allowable radius along u_ac to keep camera in [minb+margin, maxb-margin]
  auto maxRadiusAlong = [&](const Eigen::Vector3d& p0,
                            const Eigen::Vector3d& dir,
                            const Eigen::Vector3d& lo,
                            const Eigen::Vector3d& hi) -> Scalar {
    // For each axis i, solve p0[i] + r * dir[i] ∈ [lo[i], hi[i]]
    // => r ∈ [(lo[i]-p0[i])/dir[i], (hi[i]-p0[i])/dir[i]] if dir[i] != 0
    // Take intersection over axes and keep r >= 0; return the smallest upper bound.
    Scalar r_max = std::numeric_limits<Scalar>::infinity();
    for (int i = 0; i < 3; ++i) {
      const Scalar di = dir[i];
      if (std::abs(di) < 1e-12) {
        // No movement along axis i; must already be inside the interval
        if (p0[i] < lo[i] || p0[i] > hi[i]) {
          return Scalar(0.0); // degenerate; shouldn't happen with valid p_actor0
        }
        continue;
      }
      const Scalar r1 = (lo[i] - p0[i]) / di;
      const Scalar r2 = (hi[i] - p0[i]) / di;
      const Scalar r_hi = std::max(r1, r2);
      // We need r in [r_lo, r_hi] AND r >= 0, so the admissible max is:
      if (r_hi < 0.0) return Scalar(0.0);         // whole interval behind us
      const Scalar local_max = std::max<Scalar>(0.0, r_hi);
      r_max = std::min(r_max, local_max);
    }
    if (!std::isfinite(r_max)) r_max = Scalar(0.0);
    return std::max<Scalar>(0.0, r_max);
  };

  // Shrinkable bounds use the inner box [minb+margin, maxb-margin]
  Eigen::Vector3d minb = bounds.col(0);
  Eigen::Vector3d maxb = bounds.col(1);
  Eigen::Vector3d span = maxb - minb;
  Eigen::Vector3d margin = 0.1 * span;  // 10% margin
  const Eigen::Vector3d lo = minb + margin;
  const Eigen::Vector3d hi = maxb - margin;

  // Available radius along this direction
  Scalar r_max_dir = maxRadiusAlong(p_actor0, u_ac, lo, hi);

  // Use the minimum of desired radius and directional limit (and keep a safety factor)
  const Scalar safety = 0.98; // small safety to avoid borderline cases
  Scalar R_used = std::min(R_nominal, safety * r_max_dir);

  // Final camera position
  Eigen::Vector3d cam_p_suggested_ = p_actor0 + R_used * u_ac;

  // Optional small z-level jitter (then clamp once more into [lo, hi])
  cam_p_suggested_.z() += Uzj(rng);
  for (int i = 0; i < 3; ++i) {
    cam_p_suggested_[i] = std::clamp(cam_p_suggested_[i], lo[i], hi[i]);
  }

  // --- 4) Camera orientation so that camera optical axis points toward actor ---

  // Desired world look direction
  Eigen::Vector3d f = (p_actor0 - cam_p_suggested_);
  if (f.norm() < 1e-9) f = Eigen::Vector3d(0,0,1);
  f.normalize();

  // World up hint (avoid collinearity with f)
  Eigen::Vector3d up_w(0,0,1);
  if (std::abs(f.dot(up_w)) > 0.99) {
    up_w = Eigen::Vector3d(0,1,0);
  }

  // Build an orthonormal world camera frame
  Eigen::Vector3d x_w = up_w.cross(f).normalized(); // right
  Eigen::Vector3d y_w = f.cross(x_w).normalized();  // up
  Eigen::Matrix3d R_WC;
  R_WC.col(0) = x_w;
  R_WC.col(1) = y_w;
  R_WC.col(2) = f;   // z-axis (optical axis) looks at actor

  // Convert to body orientation using extrinsics
  // R_BC is "camera->body", so R_CB = R_BC.transpose()
  Eigen::Matrix3d R_CB = camera_->getRotationBC().transpose();
  Eigen::Matrix3d cam_R_WB_suggested_ = R_WC * R_CB;

  // --- 5) Optional small roll perturbation about optical axis ---
  // Axis of roll = optical axis in body frame
  std::mt19937 rng2(seed ? seed+1337 : std::random_device{}());
  const double roll_pert = std::uniform_real_distribution<double>(
      -15.0*M_PI/180.0, 15.0*M_PI/180.0)(rng2);
  Eigen::AngleAxisd rollAA(roll_pert, Eigen::Vector3d::UnitZ());
  cam_R_WB_suggested_ = cam_R_WB_suggested_ * rollAA.toRotationMatrix();

  agi_quad_state_.p = cam_p_suggested_;
  agi_quad_state_.q(Eigen::Quaterniond(cam_R_WB_suggested_));
}

bool TrackingEnv::reset() {
  ScopedTicToc scoped_tic{reset_timer};

  agi_quad_state_.setZero();
  if (!test_env_) {
    // perturb starting point but "gently" except position
    applyRandomState(1.0, 0.25, 0.2, 0.2);
  }

  unsigned seed = 1e6 * env_id_ + (unsigned)time(nullptr);
  // Create trajectory that internally picks actor start + suggested camera pose
  auto margin_world_bounds = 0.8 * world_bounds_;

  // Apply trajectory to member
  // random_reference_ = std::make_unique<LissajousTrajectory>(0.8 * world_bounds_, max_t_, vel_max_, seed);
  random_reference_ = std::make_unique<WaypointRandomTrajectory>(
    0.8 * world_bounds_, max_t_, vel_max_, seed);
  // other_drone_quad_state_ = random_reference_->getStartSetpoint().state;
  // random_reference_ = std::make_unique<LissajousTrajectory>(
  //     margin_world_bounds, max_t_, vel_max_, seed);
  // 1. Actor initial state comes from trajectory
  other_drone_quad_state_ = random_reference_->getStartSetpoint().state;
  // 2. Ego (camera drone) suggested placement/orientation
  placeCameraDrone(margin_world_bounds, seed);

  // Create trajectory that internally picks actor start + suggested camera pose
  last_bbox_valid_ = false;
  // 3. Find the bounding box from the camera drone perspective
  camera_->updatePose(agi_quad_state_.R(), agi_quad_state_.p,
                      Eigen::Vector3d::Zero());

  last_bbox_valid_ = computeActorBBoxPixels_(last_bbox_px_);  // helper below

  // NOTE : added this part (to check)
  prev_bb_center_px_.setZero();
  prev_t_ = 0.0;

  obs_buffer_.clear();
  for (size_t i = 0; i < tre::kObsBufferLength; ++i) {
    obs_buffer_.push_back(Eigen::VectorXd::Zero(tre::kNBufObs));
  }

  // reset agilib quad state
  if (!agi_simulator_->reset(agi_quad_state_)) {
    logger_.error("Cannot reset agi quadrotor");
  };
  agi_cmd_.t = 0.0;

  // Reset the last action
  prev_pi_act_.setZero();
  current_episode_id_ += 1;
  step_counter_ = 0;

  // Used for camera drone initialization and projection validation
  // if (step_counter_ <= 2 && env_id_ <= 10 && current_episode_id_ <= 2)
  //   logStepCSV("/home/ubuntu/workspace/flight_ws/src/flightmare/flightpy/logs", current_episode_id_, true);

  flight_mode_ = tre::kFlying;
  return true;
}


bool TrackingEnv::reset(Ref<Vector<>> obs) { return reset(); }

bool TrackingEnv::addToObsBuffer(const Eigen::VectorXd &curr_obs) {
  obs_buffer_.push_front(curr_obs.segment<tre::kNBufObs>(tre::kBufObsStart));
  if (obs_buffer_.size() > tre::kObsBufferLength) {
    obs_buffer_.pop_back();
  }
  return true;
}

bool TrackingEnv::appendObsBufferToObs(Ref<Vector<>> obs) {
  size_t currEnd = tre::kBufObsStart + tre::kNBufObs;
  assert (obs_buffer_.size() == tre::kObsBufSize);
  // Eigen::MatrixXd bufMat(tre::kNBufObs, tre::kObsBufferLength);
  // Eigen::MatrixXd obsMat(tre::kNBufObs, tre::kObsBufferLength+1);
  // obsMat.col(0) = obs.segment<tre::kNBufObs>(tre::kBufObsStart);
  for (size_t i = 0; i < tre::kObsBufferLength; ++i) {
    obs.segment<tre::kNBufObs>(currEnd) = obs_buffer_[i];
    // bufMat.col(i) = obs_buffer_[i];
    // obsMat.col(i+1) = obs.segment<tre::kNBufObs>(currEnd);
    currEnd += tre::kNBufObs;
  }

  // Eigen::IOFormat cleanFmt(4, 0, " ", "\n");
  // std::cout << "BUF MAT:\n";
  // std::cout << bufMat.format(cleanFmt) << "\n\n";
  // std::cout << "OBS HIS MAT:\n";
  // std::cout << obsMat.format(cleanFmt) << "\n\n";

  return true;
}

void TrackingEnv::addAvgObs(Ref<Vector<>> obs) {
  if (!tre::kAvgEnabled) {
    return;
  }

  size_t currEnd = tre::kBufObsStart;
  size_t actual_end = tre::kBufObsStart + (trackingenv::kNBufObs * (trackingenv::kObsBufferLength +1));
  Vector<tre::kNBufObs> averageObs = Vector<tre::kNBufObs>::Zero();

  for (size_t i = 0; i < tre::kObsBufferLength + 1; ++i) {
    averageObs += obs.segment<tre::kNBufObs>(currEnd);
    currEnd += tre::kNBufObs;
  }
  averageObs /= (tre::kObsBufferLength + 1);
  assert(actual_end == currEnd);

  obs.segment<tre::kNBufObs>(actual_end) = averageObs;

}

bool TrackingEnv::getObs(Ref<Vector<>> obs) {
  ScopedTicToc scoped_tic{obs_timer};
  if (obs.size() != tre::kNObs) {
    logger_.error("Observation dimension mismatch. %d != %d", obs.size(),
                  tre::kNObs);
    return false;
  }

  // Ego current state
  obs.segment<tre::kNObs>(0).setZero();
  obs.segment<tre::kNObsPos>(tre::kObsPos) = agi_quad_state_.p;
  obs.segment<tre::kNObsRot>(tre::kObsRot) =
    Map<Vector<>>(agi_quad_state_.R().data(), agi_quad_state_.R().size())
      .segment<tre::kNObsRot>(0);
  obs.segment<tre::kNObsVel>(tre::kObsVel) = agi_quad_state_.v;
  obs.segment<tre::kNObsOme>(tre::kObsOme) = agi_quad_state_.w;

  // Ego previous action (memory)
  obs.segment<TrackingEnv::act_dim_>(tre::kObsPrevAct) = prev_pi_act_;

  // Actor Drone Position [Removed in favor of bounding boxes]
  // obs.segment<tre::kNObsPos>(tre::kObsActorPos) = other_drone_quad_state_.p;

  // Actor Drone Estimated Bounding Box
  const Scalar W = camera_->getWidth();
  const Scalar H = camera_->getHeight();
  Eigen::Vector4d bb_norm = last_bbox_px_;

  bb_norm[0] += std::clamp(noise_dist(gen), 0.0, W-1.0);
  bb_norm[1] += std::clamp(noise_dist(gen), 0.0, H-1.0);
  bb_norm[2] += std::clamp(noise_dist(gen), 0.0, W-1.0);
  bb_norm[3] += std::clamp(noise_dist(gen), 0.0, H-1.0);

  // Normalize it
  bb_norm[0] /= W; bb_norm[2] /= W;
  bb_norm[1] /= H; bb_norm[3] /= H;

  if (bb_norm[0] < 0 || bb_norm[0] > 1 ||
      bb_norm[1] < 0 || bb_norm[1] > 1 ||
      bb_norm[2] < 0 || bb_norm[2] > 1 ||
      bb_norm[3] < 0 || bb_norm[3] > 1 ) {
    assert(false);
  }


  obs.segment<tre::kNObsBBox>(tre::kObsBBox) = last_bbox_valid_
      ? bb_norm
      : Eigen::Vector4d::Zero();

  appendObsBufferToObs(obs);
  addToObsBuffer(obs);
  addAvgObs(obs);

  if (!obs.array().isFinite().all()) {
    logger_.error("Observation is not finite");
    std::cerr << agi_quad_state_ << std::endl;
    std::cerr << other_drone_quad_state_ << std::endl;
    std::cerr << obs << std::endl;
  }
  return true;
}

bool TrackingEnv::computeReward(Ref<Vector<>> reward) {
  const Vector<3> target_lin_vel = {0, 0, 0};
  const Vector<3> target_ang_vel = {0, 0, 0};

  const Vector<1> target_thrust(9.81);
  const Vector<3> target_body_rate = {0.0, 0.0, 0.0};




  // Position Tracking Rewards
  const Scalar d_des = 1.6;

  const Eigen::Vector3d delta = agi_quad_state_.p - other_drone_quad_state_.p;

  const Scalar d_xy = delta.head<2>().lpNorm<1>();  // L1 in XY
  const Scalar d_z  = std::abs(delta.z()); // L1 in Z

  const Scalar pos_tracking_reward_xy = pos_tracking_coeff_xy_ * 2/3 * (h_of(d_xy, d_des) + p_of(d_xy, d_des));
  const Scalar pos_tracking_reward_z = pos_tracking_coeff_z_ * 1/3 * std::exp(-(d_z * d_z) / (2.0 * 0.3 * 0.3));

  // Bounding Box Position Reward

  Scalar bbox_center_offset_reward = 0;
  if (last_bbox_valid_) {
    Eigen::Vector2d center_bb = { // normalized
    0.5 * (last_bbox_px_[0] + last_bbox_px_[2]) / camera_->getWidth(),
    0.5 * (last_bbox_px_[1] + last_bbox_px_[3]) / camera_->getHeight()
    };
    Eigen::Vector2d center_img = {0.5, 0.5}; // normalized image center

    const Scalar d_center = (center_bb - center_img).lpNorm<1>();
    bbox_center_offset_reward = bbox_center_offset_coeff_ *  ( 6.0 * std::exp(-(d_center * d_center) * 2.0) - 5.0); // TODO tune the gaussian parameters
  }




  // Bounding Box Motion Reward (Velocity of center in image space)
  Scalar bbox_center_motion_reward = 0.0;
  if (last_bbox_valid_ && prev_t_ > 0.0) {
    const Scalar dt = sim_dt_;  // oppure agi_cmd_.t - prev_t_
    Eigen::Vector2d curr_bb_center = { // normalized
    0.5 * (last_bbox_px_[0] + last_bbox_px_[2]) / camera_->getWidth(),
    0.5 * (last_bbox_px_[1] + last_bbox_px_[3]) / camera_->getHeight()
    };

    Eigen::Vector2d vel_bb = (curr_bb_center - prev_bb_center_px_) / dt;
    const Scalar vel_norm = vel_bb.lpNorm<1>();
    bbox_center_motion_reward = bbox_center_motion_coeff_ * (1.0 / dt) * std::exp(-(vel_norm * vel_norm) / (2.0 * 0.3 * 0.3 ));
  }






  const Scalar lin_vel_tracking_reward =
    lin_vel_tracking_coeff_ * (agi_quad_state_.v - target_lin_vel).norm();
  const Scalar ang_vel_tracking_reward =
    ang_vel_tracking_coeff_ * (agi_quad_state_.w - target_ang_vel).norm();

  Scalar lin_vel_tracking_actor_camera;
  if(d_xy+d_z<= 2.0 ){
      lin_vel_tracking_actor_camera =
      lin_vel_tracking_actor_camera_coeff_ * (agi_quad_state_.v - other_drone_quad_state_.v).norm();
  }else{
      lin_vel_tracking_actor_camera = 0;
  }

  // Action Cost to penalize high compensations and introduce stabilizations
  const Scalar thrust_tracking_reward =
    thrust_tracking_coeff_ *
    (this->pi_act_.segment(thrust_act_idx_, thrust_act_ndim_) - target_thrust)
      .norm();
  const Scalar body_rate_tracking_reward =
    body_tracking_coeff_ *
    (this->pi_act_.segment(body_rate_act_idx_, body_rate_act_ndim_) -
     target_body_rate)
      .norm();

  const Scalar thrust_rate_cost =
    thrust_rate_coeff_ *
    (this->pi_act_.segment(thrust_act_idx_, thrust_act_ndim_) -
     this->prev_pi_act_.segment(thrust_act_idx_, thrust_act_ndim_))
      .norm();
  const Scalar body_rate_cost =
    body_rate_coeff_ *
    (this->pi_act_.segment(body_rate_act_idx_, body_rate_act_ndim_) -
     this->prev_pi_act_.segment(body_rate_act_idx_, body_rate_act_ndim_))
      .norm();

  const Scalar total_reward = pos_tracking_reward_xy + pos_tracking_reward_z + bbox_center_offset_reward + bbox_center_motion_reward + lin_vel_tracking_reward + ang_vel_tracking_reward + lin_vel_tracking_actor_camera + thrust_tracking_reward + body_rate_tracking_reward + thrust_rate_cost + body_rate_cost;

  // NOTE: TOTAL REWARD ALWAYS AT THE END
  reward << pos_tracking_reward_xy, pos_tracking_reward_z, bbox_center_offset_reward, bbox_center_motion_reward, lin_vel_tracking_reward, ang_vel_tracking_reward, lin_vel_tracking_actor_camera, thrust_tracking_reward, body_rate_tracking_reward, thrust_rate_cost, body_rate_cost, total_reward;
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

  const Scalar W = camera_->getWidth();
  const Scalar H = camera_->getHeight();
  Eigen::Vector4d bb_norm = last_bbox_px_;

  // Normalize it
  bb_norm[0] /= W; bb_norm[2] /= W;
  bb_norm[1] /= H; bb_norm[3] /= H;

  if (bb_norm[0] < 0 || bb_norm[0] > 1 ||
      bb_norm[1] < 0 || bb_norm[1] > 1 ||
      bb_norm[2] < 0 || bb_norm[2] > 1 ||
      bb_norm[3] < 0 || bb_norm[3] > 1 ) {
    assert(false);
  }


  auto bbox = last_bbox_valid_ ? bb_norm : Eigen::Vector4d::Zero();
  extra_info_["bbox_0"] = bbox[0];
  extra_info_["bbox_1"] = bbox[1];
  extra_info_["bbox_2"] = bbox[2];
  extra_info_["bbox_3"] = bbox[3];
}

void TrackingEnv::curriculumUpdate(void) {}

void TrackingEnv::setTestMode(bool test_mode) { test_env_ = test_mode; }

std::vector<Eigen::Vector3d> TrackingEnv::actorCuboidBody_() const {
  const double diag = 0.26, h = 0.08;
  const double side = diag / std::sqrt(2.0);
  const double a = 0.5 * side, hz = 0.5 * h;
  return {{+a, +a, +hz}, {+a, -a, +hz}, {-a, -a, +hz}, {-a, +a, +hz},
          {+a, +a, -hz}, {+a, -a, -hz}, {-a, -a, -hz}, {-a, +a, -hz}};
}

bool TrackingEnv::computeActorBBoxPixels_(Eigen::Vector4d& xyxy) {
  const auto cornersB = actorCuboidBody_();
  const int N = static_cast<int>(cornersB.size());

  Eigen::MatrixXd P(N, 3);
  const auto R_WB = other_drone_quad_state_.R();
  const auto t_WB = other_drone_quad_state_.p;
  for (int i = 0; i < N; ++i)
    P.row(i) = (R_WB * cornersB[i] + t_WB).transpose();

  auto UVZ = camera_->projectPoints(P, /*is_homogeneous=*/false);

  double xmin = 1e12, ymin = 1e12, xmax = -1e12, ymax = -1e12;
  int used = 0;
  for (int i = 0; i < UVZ.rows(); ++i) {
    const double u  = UVZ(i, 0);
    const double v  = UVZ(i, 1);
    const double zc = UVZ(i, 2);   // depth in camera frame

    // Reject if invalid or behind camera
    if (!std::isfinite(u) || !std::isfinite(v) || !std::isfinite(zc) || zc <= 0.0)
      continue;

    xmin = std::min(xmin, u);
    ymin = std::min(ymin, v);
    xmax = std::max(xmax, u);
    ymax = std::max(ymax, v);
    ++used;
  }
  if (used == 0) return false;  // no valid projected corners

  const double W = camera_->getWidth();
  const double H = camera_->getHeight();

  xmin = std::clamp(xmin, 0.0, W - 1.0);
  ymin = std::clamp(ymin, 0.0, H - 1.0);
  xmax = std::clamp(xmax, 0.0, W - 1.0);
  ymax = std::clamp(ymax, 0.0, H - 1.0);

  if (xmax <= xmin || ymax <= ymin) return false;
  xyxy = {xmin, ymin, xmax, ymax};
  return true;
}

bool TrackingEnv::getActorState(Ref<Vector<>> obs) const {
  if (other_drone_quad_state_.t >= 0.0 && (obs.rows() == QS::SIZE)) {
    obs << other_drone_quad_state_.x;
    return true;
  }
  logger_.error("Cannot get actor states");
  return false;
}

void TrackingEnv::logStepCSV(const std::string& basepath, int episode_id, bool append) {
  // one CSV per env_id
  std::string filename = basepath + "/env" + std::to_string(env_id_) +
                         "_ep" + std::to_string(episode_id) + ".csv";

  static thread_local std::unordered_map<std::string,bool> header_written;

  std::ofstream f;
  if (append)
    f.open(filename, std::ios::app);
  else
    f.open(filename);

  if (!f.is_open()) {
    logger_.error("Could not open file: %s", filename.c_str());
    return;
  }

  if (!header_written[filename]) {
    f << "env_id,episode,step,t,"
      << "cam_x,cam_y,cam_z,cam_qx,cam_qy,cam_qz,cam_qw,"
      << "look_x,look_y,look_z,"
      << "actor_x,actor_y,actor_z,actor_qx,actor_qy,actor_qz,actor_qw,"
      << "bb_xmin,bb_ymin,bb_xmax,bb_ymax\n";
    header_written[filename] = true;
  }

  // values
  Eigen::Vector3d cam_p = agi_quad_state_.p;
  Eigen::Quaterniond cam_q = agi_quad_state_.q();

  // true optical axis in WORLD: R_WC * (0,0,1)
  Eigen::Vector3d look_dir = camera_->getRotation().transpose() * Eigen::Vector3d(0,0,1);
  look_dir.normalize();

  Eigen::Vector3d act_p = other_drone_quad_state_.p;
  Eigen::Quaterniond act_q = other_drone_quad_state_.q();

  Eigen::Vector4d bb = last_bbox_valid_ ? last_bbox_px_ : Eigen::Vector4d::Zero();

  f << env_id_ << ","
    << episode_id << ","
    << step_counter_ << ","
    << agi_cmd_.t << ",";
  f << cam_p.x() << "," << cam_p.y() << "," << cam_p.z() << ",";
  f << cam_q.x() << "," << cam_q.y() << "," << cam_q.z() << "," << cam_q.w() << ",";
  f << look_dir.x() << "," << look_dir.y() << "," << look_dir.z() << ",";
  f << act_p.x() << "," << act_p.y() << "," << act_p.z() << ",";
  f << act_q.x() << "," << act_q.y() << "," << act_q.z() << "," << act_q.w() << ",";
  f << bb.x() << "," << bb.y() << "," << bb.z() << "," << bb.w() << "\n";
}

}  // namespace flightlib
