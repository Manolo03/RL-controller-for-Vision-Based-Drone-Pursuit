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
// - Random Hermite path inside bounds W_
// - Variable-speed traversal: strong slowdown in turns via tangent-angle severity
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
                          const Scalar alpha = Scalar(0.1))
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
    sp.state = state;
    sp.state.p = p;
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

  // Advances internal time and enforces per-step displacement <= v_max * dt.
  Vector<3> next(const Scalar dt) {
    Scalar dtt = dt <= Scalar(0) ? Scalar(0.01) : dt;
    t_ += dtt;

    if (t_ > T_) {
      regenerate(true);
      t_ = std::min(t_, T_);
    }

    // Variable-speed traversal along arc length via severity-aware S(t)
    Scalar s = timeToArcLen_(t_);

    int seg = 0; Scalar u = Scalar(0);
    mapArcLenToParam_(s, seg, u);

    Vector<3> p = evalPos_(segs_[seg], u);
    p = smoothRepelFromBounds_(p, 0.25, 0.2, 2);

    // Safety: enforce step size ≤ v_max * dt
    if (initialized_) {
      Vector<3> step = p - last_pos_;
      Scalar d = step.norm();
      const Scalar max_step = vmax_ * dtt * Scalar(1.02);
      if (d > max_step && d > Scalar(1e-9)) {
        p = last_pos_ + step * (max_step / d);
      }
    }

    last_pos_ = p;
    initialized_ = true;
    return p;
  }

  Scalar duration() const { return T_; }
  void resetTime() { t_ = Scalar(0); last_pos_ = start_pos_; }

  Vector<3> sampleAt(const Scalar t) const {
    Scalar tt = std::clamp<Scalar>(t, Scalar(0), T_);
    return sampleAtImpl_(tt);
  }

 private:
  struct Cubic {
    // P(u) = a + b u + c u^2 + d u^3, u in [0,1]
    Vector<3> a, b, c, d;
    Scalar len = Scalar(0); // numeric arc length on u∈[0,1]
    Scalar s0  = Scalar(0); // cumulative length before this segment
  };

  Matrix<3,2> W_;
  Scalar vmax_;
  Scalar T_target_;
  std::mt19937_64 rng_;
  int n_interior_;
  Scalar alpha_;

  std::vector<Cubic> segs_;
  Scalar L_ = Scalar(0);
  Scalar T_ = Scalar(1);
  Scalar t_ = Scalar(0);
  bool initialized_ = false;

  Vector<3> last_pos_ = Vector<3>::Zero();
  Vector<3> start_pos_ = Vector<3>::Zero();

  // ---------------- Variation controls ----------------
  // Use angle-based severity (turn_table_) to slow down in turns
  bool   allow_stops_         = true;            // allow v≈0
  int    kappa_samples_       = 512;             // samples along arc (also used for turn sampling)
  int    time_samples_        = 320;             // t grid resolution

  // Random time modulation (can set to 0 to disable)
  Scalar rand_mod_strength_   = Scalar(0.7);
  Scalar rmin_                = Scalar(0.0);
  Scalar rmax_                = Scalar(1.6);
  int    rand_bumps_          = 4;

  // Angle-based slowdown parameters (Primary control knobs)
  Scalar K_turn_              = Scalar(12.0);    // scale for turn severity
  Scalar p_turn_              = Scalar(2.6);     // exponent

  // Minimum speed fraction when allow_stops_ = false
  Scalar vmin_frac_curve_     = Scalar(0.02);

  // Time lookup buffers (t → s)
  std::vector<Scalar> time_grid_; // [0..T_], size = time_samples_ + 1
  std::vector<Scalar> S_of_t_;    // cumulative arc length, last equals L_

  // Severity tables (s → v)
  std::vector<Scalar> s_grid_;       // [0..L_], size = kappa_samples_ + 1
  std::vector<Scalar> turn_table_;   // angle-based turn severity (primary)
  std::vector<Scalar> v_of_s_;       // target speed from turn severity

  // ----------------- Helpers -----------------
  static inline Scalar ramp01(Scalar x) {
    return std::clamp<Scalar>(x, Scalar(0), Scalar(1));
  }

  Vector<3> smoothRepelFromBounds_(const Vector<3>& p,
                                   Scalar tol = Scalar(0.25),
                                   Scalar gain = Scalar(0.2),
                                   int power = 2) const {
    Vector<3> q = p;
    for (int j = 0; j < 3; ++j) {
      const Scalar a = W_(j,0), b = W_(j,1);
      const Scalar mid = Scalar(0.5) * (a + b);
      const Scalar rad = Scalar(0.5) * (b - a);
      const Scalar dist_norm = std::max<Scalar>(Scalar(1e-9), rad);
      const Scalar d_to_edge = Scalar(1) - (std::abs(p[j] - mid) / dist_norm);
      Scalar act = ramp01((Scalar(1) - d_to_edge / std::max(tol, Scalar(1e-6))));
      for (int k = 1; k < power; ++k) act *= act;
      q[j] = p[j] + gain * act * (mid - p[j]);
    }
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
    // 1) Waypoints
    std::vector<Vector<3>, Eigen::aligned_allocator<Vector<3>>> wp;
    wp.reserve(static_cast<size_t>(n_interior_) + 2);
    if (warm_start && initialized_) wp.push_back(last_pos_);
    else                             wp.push_back(randPoint_());
    for (int i = 0; i < n_interior_; ++i) wp.push_back(randPoint_());
    wp.push_back(randPoint_());

    // Light smoothing
    for (int it = 0; it < 1; ++it) {
      for (int i = 1; i + 1 < (int)wp.size(); ++i) {
        wp[i] = Scalar(0.25)*wp[i-1] + Scalar(0.5)*wp[i] + Scalar(0.25)*wp[i+1];
      }
    }

    // 2) Spline build and arc-length precompute
    buildCR_(wp, alpha_);
    precomputeLengths_(240);

    // 3) Duration from path length and vmax
    if (L_ < Scalar(1e-9)) {
      T_ = T_target_;
    } else {
      const Scalar Tmin = L_ / vmax_;
      T_ = std::max(Tmin, T_target_);
    }

    // 4) Build speed profile (angle-based)
    buildSpeedProfile_();

    t_ = Scalar(0);
    start_pos_ = segs_.empty() ? randPoint_() : evalPos_(segs_.front(), Scalar(0));
    last_pos_  = start_pos_;
    initialized_ = true;
  }

  // Hermite spline with shared, forward-facing bisector tangents
  void buildCR_(const std::vector<Vector<3>, Eigen::aligned_allocator<Vector<3>>>& wp, Scalar /*alpha_unused*/) {
    segs_.clear();
    if (wp.size() < 2) {
      Cubic C; C.a.setZero(); C.b.setZero(); C.c.setZero(); C.d.setZero(); C.len = Scalar(0); C.s0 = Scalar(0);
      segs_.push_back(C);
      return;
    }

    std::vector<Vector<3>, Eigen::aligned_allocator<Vector<3>>> W = wp;
    const int N = static_cast<int>(W.size());

    auto normSafe = [](const Vector<3>& v, Scalar eps) -> Scalar {
      const Scalar n2 = v.squaredNorm();
      if (n2 < eps*eps) return Scalar(0);
      return std::sqrt(n2);
    };
    auto safeNormalize = [&](const Vector<3>& v, Scalar eps) -> Vector<3> {
      Scalar n = normSafe(v, eps);
      if (n <= Scalar(0)) return Vector<3>::Zero();
      return v / n;
    };

    std::vector<Vector<3>, Eigen::aligned_allocator<Vector<3>>> T(N, Vector<3>::Zero());
    const Scalar eps = Scalar(1e-9);
    const Scalar tau = Scalar(0.8);

    for (int i = 0; i < N; ++i) {
      const int i_prev = (i == 0) ? 0 : i - 1;
      const int i_next = (i + 1 < N) ? i + 1 : N - 1;

      Vector<3> u = W[i]      - W[i_prev];
      Vector<3> v = W[i_next] - W[i];

      if (u.squaredNorm() < eps) u = v;
      if (v.squaredNorm() < eps) v = u;

      Vector<3> un = safeNormalize(u, eps);
      Vector<3> vn = safeNormalize(v, eps);

      Vector<3> b = un + vn;
      Scalar bnorm = b.norm();

      const Scalar l_in  = normSafe(u, eps);
      const Scalar l_out = normSafe(v, eps);
      const Scalar base  = Scalar(0.5) * (l_in + l_out);

      Scalar cosTheta = std::clamp(un.dot(vn), Scalar(-1), Scalar(1));
      Scalar theta = std::acos(cosTheta);
      Scalar angle_scale = std::sin(Scalar(0.5) * theta);

      Scalar s = tau * base * angle_scale;

      Vector<3> t_dir;
      if (bnorm < Scalar(1e-12)) {
        t_dir = (un.squaredNorm() > Scalar(0)) ? un : vn;
        s *= Scalar(0.5);
      } else {
        t_dir = b / bnorm;
      }
      if (t_dir.dot(v) < Scalar(0)) t_dir = -t_dir;

      T[i] = s * t_dir;
    }

    auto hermiteToPower = [](const Vector<3>& P1, const Vector<3>& T1,
                             const Vector<3>& P2, const Vector<3>& T2) -> Cubic {
      Cubic C;
      C.a = P1;
      C.b = T1;
      C.c = Scalar(3)*(P2 - P1) - Scalar(2)*T1 - T2;
      C.d = Scalar(2)*(P1 - P2) + T1 + T2;
      C.len = Scalar(0);
      C.s0  = Scalar(0);
      return C;
    };

    segs_.reserve(static_cast<size_t>(std::max(0, N - 1)));
    for (int i = 0; i + 1 < N; ++i) {
      const Vector<3>& P1 = W[i];
      const Vector<3>& P2 = W[i+1];
      Vector<3> T1 = T[i];
      Vector<3> T2 = T[i+1];

      const Scalar seg_len = (P2 - P1).norm();
      if (seg_len < Scalar(1e-6)) {
        Cubic C; C.a = P1; C.b.setZero(); C.c.setZero(); C.d.setZero(); C.len = Scalar(0); C.s0 = Scalar(0);
        segs_.push_back(C);
        continue;
      }

      const Scalar l1 = (i > 0)     ? (W[i] - W[i-1]).norm() : seg_len;
      const Scalar l2 = (i + 2 < N) ? (W[i+2] - W[i+1]).norm() : seg_len;
      const Scalar med = std::max<Scalar>(Scalar(1e-9), Scalar(0.5) * (l1 + l2));
      const Scalar damp = std::clamp(seg_len / med, Scalar(0.5), Scalar(2.0));
      T1 *= damp; T2 *= damp;

      segs_.push_back(hermiteToPower(P1, T1, P2, T2));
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

    if (segs_.empty()) {
      Cubic C; C.a.setZero(); C.b.setZero(); C.c.setZero(); C.d.setZero(); C.len = Scalar(0); C.s0 = Scalar(0);
      segs_.push_back(C);
      L_ = Scalar(0);
    }
  }

  // -------------------- Turn severity table (angle-based) --------------------
  // Builds s_grid_ and turn_table_ (angle change of tangents around each sample).
  void buildTurnSeverityTable_() {
    const int N = std::max(32, kappa_samples_);
    s_grid_.resize(N + 1);
    turn_table_.resize(N + 1);

    for (int i = 0; i <= N; ++i) {
      Scalar s = (L_ * Scalar(i)) / Scalar(N);
      s_grid_[i] = s;

      int seg = 0; Scalar u = Scalar(0);
      mapArcLenToParam_(s, seg, u);
      const Cubic& C = segs_[seg];

      auto tangent_at = [&](Scalar uu)->Vector<3> {
        Vector<3> t = evalDeriv_(C, uu);
        Scalar n = t.norm();
        if (n <= Scalar(1e-9)) return Vector<3>::UnitX();
        return t / n;
      };

      // Finite difference in param space to approximate local tangent change
      const Scalar du = Scalar(0.01);
      const Scalar u0 = std::clamp<Scalar>(u - du, Scalar(0), Scalar(1));
      const Scalar u1 = std::clamp<Scalar>(u + du, Scalar(0), Scalar(1));

      Vector<3> t0 = tangent_at(u0);
      Vector<3> t1 = tangent_at(u1);

      Scalar cosang = std::clamp<Scalar>(t0.dot(t1), Scalar(-1), Scalar(1));
      Scalar ang = std::acos(cosang); // radians in [0, pi]

      // Optional light smoothing proxy: small floor to avoid zero everywhere on straight lines
      turn_table_[i] = std::max<Scalar>(ang, Scalar(0));
    }

    // Light smoothing over s to avoid micro jitter while keeping peaks emphasized
    for (int it = 0; it < 1; ++it) {
      for (int i = 1; i + 1 < (int)turn_table_.size(); ++i) {
        turn_table_[i] = Scalar(0.2) * turn_table_[i-1]
                       + Scalar(0.6) * turn_table_[i]
                       + Scalar(0.2) * turn_table_[i+1];
      }
    }
  }

  void buildSpeedFromTurn_() {
    const int N = static_cast<int>(s_grid_.size());
    if (N == 0) return;
    v_of_s_.resize(N);

    const Scalar vmin = allow_stops_
                        ? Scalar(0)  // allow full stop
                        : std::clamp(vmin_frac_curve_ * vmax_, Scalar(0), vmax_ * Scalar(0.99));

    for (int i = 0; i < N; ++i) {
      const Scalar turn = std::max<Scalar>(Scalar(0), turn_table_[i]);
      // Slowdown law based on angle (radians):
      // v = vmax / (1 + K_turn * turn)^p_turn
      const Scalar denom = std::pow(Scalar(1) + K_turn_ * turn,
                                    std::max<Scalar>(Scalar(1e-3), p_turn_));
      Scalar v = vmax_ / std::max<Scalar>(Scalar(1e-6), denom);
      v_of_s_[i] = std::clamp(v, vmin, vmax_);
    }

    // Small smoothing over s to remove jitter
    for (int it = 0; it < 1; ++it) {
      for (int i = 1; i + 1 < N; ++i) {
        v_of_s_[i] = Scalar(0.25) * v_of_s_[i-1]
                   + Scalar(0.5)  * v_of_s_[i]
                   + Scalar(0.25) * v_of_s_[i+1];
        v_of_s_[i] = std::clamp(v_of_s_[i], vmin, vmax_);
      }
    }
  }

  Scalar speedFromTurn_(Scalar s) const {
    if (s_grid_.size() < 2) return vmax_;
    if (s <= Scalar(0)) return v_of_s_.front();
    if (s >= L_)        return v_of_s_.back();

    // Binary search for interval
    int lo = 0, hi = static_cast<int>(s_grid_.size()) - 2;
    while (lo <= hi) {
      int mid = (lo + hi) / 2;
      if (s_grid_[mid] <= s && s <= s_grid_[mid+1]) {
        Scalar s0 = s_grid_[mid], s1 = s_grid_[mid+1];
        Scalar w  = (s - s0) / std::max<Scalar>(Scalar(1e-9), (s1 - s0));
        return (Scalar(1) - w) * v_of_s_[mid] + w * v_of_s_[mid+1];
      }
      if (s < s_grid_[mid]) hi = mid - 1; else lo = mid + 1;
    }
    return v_of_s_.back();
  }

  // -------------------- Speed profile builder --------------------
  void buildSpeedProfile_() {
    // 1) Build angle-based severity turn_table_
    buildTurnSeverityTable_();

    // 2) Convert severity to v(s)
    buildSpeedFromTurn_();

    // 3) Time grid
    const int Nt = std::max(64, time_samples_);
    time_grid_.resize(Nt + 1);
    S_of_t_.resize(Nt + 1);
    for (int i = 0; i <= Nt; ++i) time_grid_[i] = (T_ * Scalar(i)) / Scalar(Nt);

    // 4) Random time modulation r(t) ∈ [rmin_, rmax_] (smooth few bumps)
    std::uniform_real_distribution<Scalar> unifPhase(Scalar(0), T_);
    const int K = std::max(1, rand_bumps_);
    std::vector<Scalar> centers; centers.reserve(K);
    std::vector<Scalar> widths;  widths.reserve(K);
    for (int k = 0; k < K; ++k) {
      centers.push_back(unifPhase(rng_));
      widths.push_back(std::max<Scalar>(Scalar(0.25) * T_, Scalar(0.4) * T_));
    }
    auto bump = [&](Scalar t, Scalar c, Scalar w) {
      Scalar x = (t - c) / std::max<Scalar>(Scalar(1e-6), w);
      return std::exp(-Scalar(0.5) * x * x);
    };
    auto r_of_t = [&](Scalar t) {
      Scalar r = Scalar(1);
      if (rand_mod_strength_ > Scalar(1e-9)) {
        for (int k = 0; k < K; ++k) {
          r += rand_mod_strength_ * (bump(t, centers[k], widths[k]) - Scalar(0.5));
        }
      }
      return std::clamp(r, std::min(rmin_, rmax_), std::max(rmin_, rmax_));
    };

    // 5) Integrate s'(t) = v_turn(s) * r(t) with midpoint method
    S_of_t_[0] = Scalar(0);
    Scalar s = Scalar(0);
    for (int i = 1; i <= Nt; ++i) {
      Scalar t0 = time_grid_[i-1];
      Scalar t1 = time_grid_[i];
      Scalar dt = t1 - t0;

      Scalar v0 = speedFromTurn_(s);
      Scalar rm0 = r_of_t(t0);
      Scalar s_mid = s + std::max<Scalar>(Scalar(0), v0 * rm0) * (dt * Scalar(0.5));

      Scalar v1 = speedFromTurn_(s_mid);
      Scalar rm1 = r_of_t(Scalar(0.5) * (t0 + t1));

      Scalar ds = dt * std::max<Scalar>(Scalar(0), v1 * rm1);
      s = std::clamp<Scalar>(s + ds, Scalar(0), L_);

      S_of_t_[i] = s;
    }

    // 6) Normalize to hit exactly L_ at T_
    if (S_of_t_.back() > Scalar(1e-9)) {
      const Scalar scale = L_ / S_of_t_.back();
      for (size_t i = 0; i < S_of_t_.size(); ++i) S_of_t_[i] *= scale;
    } else {
      for (size_t i = 0; i < S_of_t_.size(); ++i) S_of_t_[i] = (L_ * Scalar(i)) / Scalar(Nt);
    }
    S_of_t_.back() = L_;
  }

  // -------------------- Mapping utils --------------------
  // Invert S(t) to get s for a given t by segment search + linear interpolation
  Scalar timeToArcLen_(Scalar t) const {
    const Scalar tt = std::clamp<Scalar>(t, Scalar(0), T_);
    if (time_grid_.empty() || S_of_t_.empty() || time_grid_.size() != S_of_t_.size())
      return (L_ / std::max<Scalar>(Scalar(1e-9), T_)) * tt; // fallback to constant-speed

    const int N = static_cast<int>(time_grid_.size()) - 1;
    if (tt <= time_grid_.front()) return Scalar(0);
    if (tt >= time_grid_.back())  return L_;

    int lo = 0, hi = N;
    while (lo < hi) {
      int mid = (lo + hi + 1) / 2;
      if (time_grid_[mid] <= tt) lo = mid; else hi = mid - 1;
    }
    int i = lo;
    Scalar t0 = time_grid_[i], t1 = time_grid_[i+1];
    Scalar s0 = S_of_t_[i],    s1 = S_of_t_[i+1];
    Scalar w  = (tt - t0) / std::max<Scalar>(Scalar(1e-9), (t1 - t0));
    Scalar s  = s0 + w * (s1 - s0);
    return std::clamp<Scalar>(s, Scalar(0), L_);
  }

  // Map arc length s to (segment index k, local parameter u ∈ [0,1])
  void mapArcLenToParam_(Scalar s, int& k, Scalar& u) const {
    if (s <= Scalar(0)) { k = 0; u = Scalar(0); return; }
    if (s >= L_)        { k = static_cast<int>(segs_.size()) - 1; u = Scalar(1); return; }

    int lo = 0, hi = static_cast<int>(segs_.size()) - 1;
    while (lo < hi) {
      int mid = (lo + hi + 1) / 2;
      if (segs_[mid].s0 <= s) lo = mid; else hi = mid - 1;
    }
    k = lo;
    const Cubic& C = segs_[k];
    const Scalar s_local = s - C.s0;
    const Scalar Lseg = std::max<Scalar>(Scalar(1e-12), C.len);

    Scalar u_guess = std::clamp<Scalar>(s_local / Lseg, Scalar(0), Scalar(1));

    auto speed = [&](Scalar uu) {
      return std::max<Scalar>(Scalar(1e-9), evalDeriv_(C, uu).norm());
    };
    auto Sacc = [&](Scalar uu) {
      const int Nq = 16;
      Scalar sum = Scalar(0);
      Scalar prev = speed(Scalar(0));
      for (int i = 1; i <= Nq; ++i) {
        Scalar tt = uu * (Scalar(i) / Scalar(Nq));
        Scalar v = speed(tt);
        sum += Scalar(0.5) * (prev + v) * (uu / Scalar(Nq));
        prev = v;
      }
      return sum;
    };

    Scalar ucur = u_guess;
    for (int it = 0; it < 4; ++it) {
      Scalar f  = Sacc(ucur) - s_local;
      Scalar fp = speed(ucur);
      Scalar du = -f / fp;
      ucur = std::clamp<Scalar>(ucur + du, Scalar(0), Scalar(1));
      if (std::abs(du) < Scalar(1e-4)) break;
    }
    u = ucur;
  }

  Vector<3> sampleAtImpl_(Scalar t) const {
    if (segs_.empty()) return Vector<3>::Zero();

    Scalar s = timeToArcLen_(std::clamp<Scalar>(t, Scalar(0), T_));

    int seg = 0; Scalar u = Scalar(0);
    mapArcLenToParam_(s, seg, u);

    Vector<3> p = evalPos_(segs_[seg], u);
    return smoothRepelFromBounds_(p, 0.25, 0.2, 2);
  }
};

} // namespace agi