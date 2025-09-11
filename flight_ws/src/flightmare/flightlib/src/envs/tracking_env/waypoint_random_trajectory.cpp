#include "flightlib/envs/tracking_env/waypoint_random_trajectory.hpp"
#include <algorithm>

namespace agi {

static inline Matrix<3,3> yawToR(Scalar yaw) {
  const Scalar c = std::cos(yaw), s = std::sin(yaw);
  Matrix<3,3> R; R << c,-s,0,  s,c,0,  0,0,1;
  return R;
}

WaypointRandomTrajectory::WaypointRandomTrajectory(const Matrix<3,2>& bounds,
                                                   const Scalar duration,
                                                   const Scalar avg_speed,
                                                   const int seed,
                                                   const int num_waypoints,
                                                   const bool loop)
: RandomTrajectory(bounds, duration, avg_speed, seed),  // call base (kept unused)
  bounds_(bounds),
  duration_(std::max<Scalar>(Scalar(1e-3), duration)),
  speed_(std::max<Scalar>(Scalar(0.05),   avg_speed)),
  loop_(loop) {
  rng_.seed(seed ? seed : std::random_device{}());
  generateWaypoints_(std::max(2, num_waypoints));
  buildCumulativeLengths_();
}

void WaypointRandomTrajectory::generateWaypoints_(int N) {
  wps_.clear(); wps_.reserve(N);

  const Vector<3> minb = bounds_.col(0);
  const Vector<3> maxb = bounds_.col(1);
  const Vector<3> span = (maxb - minb);
  const Vector<3> margin = span * Scalar(0.05); // stay inside a bit

  const Scalar min_sep = span.norm() * Scalar(0.02);
  int tries = 0;
  while ((int)wps_.size() < N && tries < 10000) {
    ++tries;
    Vector<3> p;
    for (int i=0;i<3;++i)
      p[i] = (minb[i] + margin[i]) + U01_(rng_) * std::max<Scalar>(Scalar(1e-6), (span[i]-2*margin[i]));

    bool ok = true;
    for (const auto& q : wps_) {
      if ((q - p).norm() < min_sep) { ok = false; break; }
    }
    if (ok) wps_.push_back(p);
  }

  // Fallback
  if (wps_.size() < 2) {
    wps_.clear();
    wps_.push_back(minb + span * Scalar(0.25));
    wps_.push_back(minb + span * Scalar(0.75));
  }
}

void WaypointRandomTrajectory::buildCumulativeLengths_() {
  cumlen_.clear();
  const int M = (int)wps_.size();
  const int num_segments = loop_ ? M : (M - 1);

  cumlen_.resize(std::max(1, num_segments) + 1);
  cumlen_[0] = Scalar(0);

  Scalar acc = Scalar(0);
  for (int k = 0; k < num_segments; ++k) {
    int i = k;
    int j = loop_ ? (k+1) % M : (k+1);
    acc += (wps_[j] - wps_[i]).norm();
    cumlen_[k+1] = acc;
  }
  total_len_ = std::max<Scalar>(acc, Scalar(1e-6)); // avoid zero
}

Setpoint WaypointRandomTrajectory::getSetpoint(const QuadState& /*state*/, const Scalar t_in) {
  const Scalar t = std::max<Scalar>(Scalar(0), t_in);
  const Scalar s_raw = speed_ * t;
  const Scalar s = loop_ ? std::fmod(s_raw, total_len_) : std::min(s_raw, total_len_);

  // Find segment k s.t. cumlen_[k] <= s < cumlen_[k+1]
  auto it = std::upper_bound(cumlen_.begin(), cumlen_.end(), s);
  int k = std::max(0, int(it - cumlen_.begin()) - 1);

  const int M = (int)wps_.size();
  const int num_segments = loop_ ? M : (M - 1);
  if (k >= num_segments) k = num_segments - 1; // clamp at last

  const int i = k;
  const int j = loop_ ? (k+1) % M : (k+1);

  const Vector<3> Pi = wps_[i];
  const Vector<3> Pj = wps_[j];
  const Vector<3> d  = Pj - Pi;

  const Scalar seg_len = std::max<Scalar>(cumlen_[k+1] - cumlen_[k], Scalar(1e-9));
  const Scalar alpha   = clamp01((s - cumlen_[k]) / seg_len);

  Vector<3> p = Pi + alpha * d;
  Vector<3> v = d * (speed_ / seg_len); // constant speed along segment

  Scalar yaw;
  if (std::hypot((double)v.x(), (double)v.y()) > 1e-9)
    yaw = std::atan2(v.y(), v.x());
  else
    yaw = std::atan2((Pj - p).y(), (Pj - p).x());

  Setpoint sp;
  sp.state.setZero();
  sp.state.p = p;
  sp.state.q(Eigen::Quaternion<Scalar>(yawToR(yaw)));
  sp.state.v = v;
  sp.state.w.setZero();
  return sp;
}

Setpoint WaypointRandomTrajectory::getStartSetpoint() {
  Setpoint sp;
  sp.state.setZero();
  sp.state.p = wps_.front();
  sp.state.q(Eigen::Quaternion<Scalar>(yawToR(Scalar(0))));
  return sp;
}

Setpoint WaypointRandomTrajectory::getEndSetpoint() {
  Setpoint sp;
  sp.state.setZero();
  sp.state.p = wps_.back();
  sp.state.q(Eigen::Quaternion<Scalar>(yawToR(Scalar(0))));
  return sp;
}

} // namespace agi
