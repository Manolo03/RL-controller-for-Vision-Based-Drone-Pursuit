#pragma once

#include <Eigen/Dense>
#include <random>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdint>

// agilib
#include "agilib/reference/trajectory_reference/random_trajectory.hpp"

namespace agi {

// ActorDronePath as a RandomTrajectory.
// - Random Catmull–Rom path inside bounds W_
// - Arc-length parameterization, approximate constant speed
// - Duration T_ chosen to respect v_max (>= L_/v_max) and be at least T_target_
// - When time exceeds T_, regenerate a new path (warm-start optionally) to continue
class ActorDronePath final : public RandomTrajectory {
 public:

  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  explicit ActorDronePath(const Matrix<3,2>& world_bounds,
                          const Scalar max_t,
                          const Scalar v_max,
                          const uint64_t seed,
                          const int n_interior = 6,
                          const Scalar alpha = Scalar(0.5))
  : RandomTrajectory(world_bounds, max_t, v_max, int(seed & 0x7fffffff)),
  W_(world_bounds),
  vmax_(std::max<Scalar>(Scalar(1e-6), v_max)),
  T_target_(std::max<Scalar>(Scalar(0.1), max_t)),
  rng_(static_cast<std::mt19937_64::result_type>(seed)),
  n_interior_(std::max(0, n_interior)),
  alpha_(alpha) {
    regenerate(false);
}

  Setpoint getSetpoint(const QuadState& state, const Scalar t) override {
    Scalar tt = t;
    if (tt > T_) {
    regenerate(true);
    tt = std::min(tt, T_);
    }
    const Vector<3> p = sampleAtImpl_(tt);

    Setpoint sp;
    sp.state = state; // propagate current orientation etc.
    sp.state.p = p; // set position along the path
    return sp;
}

  Setpoint getStartSetpoint() override {
    Setpoint sp;
    sp.state.setZero();
    sp.state.p = start_pos_;
    return sp;
}

  Setpoint getEndSetpoint() override {
    Setpoint sp;
    sp.state.setZero();
    sp.state.p = sampleAtImpl_(T_);
    return sp;
}

  // Convenience method to mimic the original "advance by dt" behavior.
  // Maintains internal time t_ and enforces per-step displacement <= v_max*dt.
  Vector<3> next(const Scalar dt) {
    Scalar dtt = dt <= Scalar(0) ? Scalar(0.01) : dt;
    t_ += dtt;

    if (t_ > T_) {
      regenerate(true); // continue smoothly from last position
      t_ = std::min(t_, T_);
    }

    // Constant-speed traversal along arc length s
    Scalar s = (L_ / std::max<Scalar>(Scalar(1e-9), T_)) * t_;
    s = std::clamp<Scalar>(s, Scalar(0), L_);

    int seg = 0; Scalar u = Scalar(0);
    mapArcLenToParam_(s, seg, u);

    Vector<3> p = evalPos_(segs_[seg], u);
    p = clampToBounds_(p);

    // Safety: enforce step size ≤ v_max * dt
    if (initialized_) {
      Vector<3> step = p - last_pos_;
      Scalar d = step.norm();
      const Scalar max_step = vmax_ * dtt * Scalar(1.02); // tiny slack
      if (d > max_step && d > Scalar(1e-9)) {
        p = last_pos_ + step * (max_step / d);
      }
    }

    last_pos_ = p;
    initialized_ = true;
    return p;
  }

  // Duration of the current generated path
  Scalar duration() const { return T_; }

  // Reset internal playhead to the start of the current path
  void resetTime() { t_ = Scalar(0); last_pos_ = start_pos_; }

  // Sample position at time t in [0, T_] without advancing internal time.
  Vector<3> sampleAt(const Scalar t) const {
    Scalar tt = std::clamp<Scalar>(t, Scalar(0), T_);
    return sampleAtImpl_(tt);
  }

 private:
  struct Cubic {
    // P(u) = a + b u + c u^2 + d u^3, u in [0,1]
    Vector<3> a, b, c, d;
    Scalar len = Scalar(0); // numeric arc length
    Scalar s0  = Scalar(0); // cumulative arc length before this segment
  };

  Matrix<3,2> W_; // bounds: col 0 = min, col 1 = max
  Scalar vmax_;
  Scalar T_target_;
  std::mt19937_64 rng_;
  int n_interior_;
  Scalar alpha_;

  std::vector<Cubic> segs_;
  Scalar L_ = Scalar(0); // total path length
  Scalar T_ = Scalar(1); // current path duration
  Scalar t_ = Scalar(0); // elapsed time along current path (for next())
  bool initialized_ = false;

  Vector<3> last_pos_ = Vector<3>::Zero();
  Vector<3> start_pos_ = Vector<3>::Zero();

  // ---- Geometry and path generation helpers ----

  Vector<3> clampToBounds_(const Vector<3>& p) const {
    Vector<3> q = p;
    q.x() = std::clamp<Scalar>(q.x(), W_(0,0), W_(0,1));
    q.y() = std::clamp<Scalar>(q.y(), W_(1,0), W_(1,1));
    q.z() = std::clamp<Scalar>(q.z(), W_(2,0), W_(2,1));
    return q;
  }

  Vector<3> randPoint_() {
    std::uniform_real_distribution<Scalar> dx(W_(0,0), W_(0,1));
    std::uniform_real_distribution<Scalar> dy(W_(1,0), W_(1,1));
    std::uniform_real_distribution<Scalar> dz(W_(2,0), W_(2,1));
    return {dx(rng_), dy(rng_), dz(rng_)};
  }

  static Vector<3> evalPos_(const Cubic& C, Scalar u) {
    const Scalar u2 = u*u, u3 = u2*u;
    return C.a + C.b*u + C.c*u2 + C.d*u3;
  }
  static Vector<3> evalDeriv_(const Cubic& C, Scalar u) {
    const Scalar u2 = u*u;
    return C.b + C.c*(Scalar(2)*u) + C.d*(Scalar(3)*u2);
  }

  void regenerate(bool warm_start) {
    // Build random waypoints inside bounds
    std::vector<Vector<3>, Eigen::aligned_allocator<Vector<3>>> wp;
    wp.reserve(static_cast<size_t>(n_interior_) + 2);
    if (warm_start && initialized_) wp.push_back(last_pos_);
    else                             wp.push_back(randPoint_());
    for (int i = 0; i < n_interior_; ++i) wp.push_back(randPoint_());
    wp.push_back(randPoint_());

    buildCR_(wp, alpha_);
    precomputeLengths_(200);

    // Set duration: respect v_max, fill at least T_target_
    if (L_ < Scalar(1e-9)) {
      T_ = T_target_;
    } else {
      const Scalar Tmin = L_ / vmax_;
      // Fill at least T_target_ while keeping speed <= v_max
      T_ = std::max(Tmin, T_target_);
      // Alternative policy (commented in your original):
      // if (Tmin <= T_target_) T_ = T_target_; else T_ = Tmin;
    }

    t_ = Scalar(0);
    start_pos_ = segs_.empty() ? randPoint_() : evalPos_(segs_.front(), Scalar(0));
    last_pos_  = start_pos_;
    initialized_ = true;
  }

  void buildCR_(const std::vector<Vector<3>, Eigen::aligned_allocator<Vector<3>>>& wp, Scalar alpha) {
    // Duplicate endpoints for clamped ends
    std::vector<Vector<3>, Eigen::aligned_allocator<Vector<3>>> P;
    P.reserve(wp.size() + 2);
    P.push_back(wp.front());
    P.insert(P.end(), wp.begin(), wp.end());
    P.push_back(wp.back());

    // Centripetal parameterization t_i
    const int n = static_cast<int>(P.size());
    std::vector<Scalar> t(n, Scalar(0));
    for (int i = 1; i < n; ++i) {
      t[i] = t[i-1] + std::pow((P[i] - P[i-1]).norm(), alpha);
    }

    segs_.clear();
    segs_.reserve(static_cast<size_t>(std::max(0, n - 3)));
    for (int i = 1; i <= n - 3; ++i) {
      const Vector<3>& P0 = P[i-1];
      const Vector<3>& P1 = P[i];
      const Vector<3>& P2 = P[i+1];
      const Vector<3>& P3 = P[i+2];

      Scalar t0 = t[i-1], t1 = t[i], t2 = t[i+1], t3 = t[i+2];

      auto sDiv = [](const Vector<3>& v, Scalar d) -> Vector<3> {
        return (std::abs(d) < 1e-12) ? Vector<3>::Zero() : Vector<3>(v / d);
      };

      // Catmull–Rom tangents (centripetal)
      Vector<3> m1 = sDiv(P2 - P1, t2 - t1) - sDiv(P1 - P0, t1 - t0);
      m1 *= (t2 - t1);
      Vector<3> m2 = sDiv(P3 - P2, t3 - t2) - sDiv(P2 - P1, t2 - t1);
      m2 *= (t2 - t1);

      Cubic C;
      C.a = P1;
      C.b = m1;
      C.c = Scalar(3)*(P2 - P1) - Scalar(2)*m1 - m2;
      C.d = Scalar(2)*(P1 - P2) + m1 + m2;
      segs_.push_back(C);
    }
  }

  void precomputeLengths_(int samples_per_segment) {
    L_ = Scalar(0);
    Scalar s0 = Scalar(0);
    for (auto& C : segs_) {
      const int M = std::max(16, samples_per_segment);
      Scalar len = Scalar(0);
      Scalar prev = evalDeriv_(C, Scalar(0)).norm();
      for (int i = 1; i <= M; ++i) {
        const Scalar u = Scalar(i) / Scalar(M);
        const Scalar cur = evalDeriv_(C, u).norm();
        len += Scalar(0.5) * (prev + cur) * (Scalar(1) / Scalar(M));
        prev = cur;
      }
      C.len = len;
      C.s0  = s0;
      s0 += len;
    }
    L_ = s0;

    // Degenerate guard
    if (segs_.empty()) {
      Cubic C;
      C.a.setZero(); C.b.setZero(); C.c.setZero(); C.d.setZero();
      C.len = Scalar(0); C.s0 = Scalar(0);
      segs_.push_back(C);
      L_ = Scalar(0);
    }
  }

  void mapArcLenToParam_(Scalar s, int& k, Scalar& u) const {
    if (s <= Scalar(0)) { k = 0; u = Scalar(0); return; }
    if (s >= L_)        { k = static_cast<int>(segs_.size()) - 1; u = Scalar(1); return; }

    // Binary search segment by cumulative length
    int lo = 0, hi = static_cast<int>(segs_.size()) - 1;
    while (lo < hi) {
      int mid = (lo + hi + 1) / 2;
      if (segs_[mid].s0 <= s) lo = mid; else hi = mid - 1;
    }
    k = lo;
    const Cubic& C = segs_[k];
    const Scalar s_local = s - C.s0;
    const Scalar Lseg = std::max<Scalar>(Scalar(1e-12), C.len);

    // Initial guess for u by proportion of segment length
    Scalar u_guess = std::clamp<Scalar>(s_local / Lseg, Scalar(0), Scalar(1));

    // Refine u with a few Newton steps using speed = ||dP/du||
    auto speed = [&](Scalar uu) {
      return std::max<Scalar>(Scalar(1e-9), evalDeriv_(C, uu).norm());
    };
    auto S = [&](Scalar uu) {
      // Composite trapezoid over 0..uu (fixed 16 sub-intervals)
      const int N = 16;
      Scalar sum = Scalar(0);
      Scalar prev = speed(Scalar(0));
      for (int i = 1; i <= N; ++i) {
        Scalar tt = uu * (Scalar(i) / Scalar(N));
        Scalar v = speed(tt);
        sum += Scalar(0.5) * (prev + v) * (uu / Scalar(N));
        prev = v;
      }
      return sum;
    };

    Scalar ucur = u_guess;
    for (int it = 0; it < 4; ++it) {
      Scalar f  = S(ucur) - s_local;
      Scalar fp = speed(ucur);
      Scalar du = -f / fp;
      ucur = std::clamp<Scalar>(ucur + du, Scalar(0), Scalar(1));
      if (std::abs(du) < Scalar(1e-4)) break;
    }
    u = ucur;
  }

  Vector<3> sampleAtImpl_(Scalar t) const {
    if (segs_.empty()) return Vector<3>::Zero();

    Scalar tt = std::clamp<Scalar>(t, Scalar(0), T_);
    Scalar s = (L_ / std::max<Scalar>(Scalar(1e-9), T_)) * tt;
    s = std::clamp<Scalar>(s, Scalar(0), L_);

    int seg = 0; Scalar u = Scalar(0);
    mapArcLenToParam_(s, seg, u);

    Vector<3> p = evalPos_(segs_[seg], u);
    // Hard clamp to bounds, matching the original
    Vector<3> q = p;
    q.x() = std::clamp<Scalar>(q.x(), W_(0,0), W_(0,1));
    q.y() = std::clamp<Scalar>(q.y(), W_(1,0), W_(1,1));
    q.z() = std::clamp<Scalar>(q.z(), W_(2,0), W_(2,1));
    return q;
  }
};

} // namespace agi