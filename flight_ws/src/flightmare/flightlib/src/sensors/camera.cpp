#include "flightlib/sensors/camera.hpp"
#include <limits>

namespace flightlib {

static inline Matrix<3,3> eulerZYX_to_R(const Vector<3>& rpy) {
  const double r = rpy(0);  // roll  about x
  const double p = rpy(1);  // pitch about y
  const double y = rpy(2);  // yaw   about z

  const double cr = std::cos(r), sr = std::sin(r);
  const double cp = std::cos(p), sp = std::sin(p);
  const double cy = std::cos(y), sy = std::sin(y);

  Matrix<3,3> R;
  // R = Rz(yaw) * Ry(pitch) * Rx(roll)
  R << cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr,
       sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr,
       -sp,        cp*sr,             cp*cr;
  return R;}

static inline Matrix<3,3> eulerZYXdeg_to_R(const Vector<3>& rpy_deg) {
    return eulerZYX_to_R(rpy_deg * (M_PI / 180.0));
}

// Double-sphere projection (Usenko et al., 3DV 2018)
static inline bool project_double_sphere(const Vector<3>& Pc,
  double xi, double alpha,
  double fx, double fy,
  double cx, double cy,
  Vector<2>& uv) {
const double X = Pc(0), Y = Pc(1), Z = Pc(2);

// DS model doesn't strictly require Z>0, but reject wildly behind-camera points
// to avoid numeric blowups in practice.
if (!std::isfinite(X) || !std::isfinite(Y) || !std::isfinite(Z)) return false;

const double r2  = X*X + Y*Y;
const double d1  = std::sqrt(r2 + Z*Z);
const double zxi = xi * d1 + Z;
const double d2  = std::sqrt(r2 + zxi*zxi);

const double denom = alpha * d2 + (1.0 - alpha) * zxi;
if (!std::isfinite(denom) || std::abs(denom) <= 1e-12) return false;

const double mx = X / denom;
const double my = Y / denom;

const double u = fx * mx + cx;
const double v = fy * my + cy;

if (!std::isfinite(u) || !std::isfinite(v)) return false;

uv(0) = u;
uv(1) = v;
return true;
}


Camera::Camera(const std::string& cfg_node,
               const Ref<const Vector<3>> rot_euler) {
  // load parameters from configuration node
  if (!(file_exists(cfg_node))) {
    loadParams(agi::Yaml(cfg_node));
  } else {
    logger_.info("Loading Camera YAML from file %s", cfg_node.c_str());
    loadParams(agi::Yaml(fs::path(cfg_node)));
  }
  rotation_BC_ = rot_euler;
}

Camera::Camera(const agi::Yaml& cfg_node,
               const Ref<const Vector<3>> rot_euler) {
  // load parameters from configuration node
  loadParams(cfg_node);
  rotation_BC_ = rot_euler;
}

Camera::~Camera() {}

bool Camera::loadParams(const agi::Yaml& cfg_node) {
  bool valid = true;

  valid &= cfg_node["cam0"]["resolution"][0].getIfDefined(width_);
  valid &= cfg_node["cam0"]["resolution"][1].getIfDefined(height_);

  if (!valid) {
    logger_.fatal(
      "Cannot load Camera configurations. Error... one of the resolution "
      "values doesn't exist in the config file.");
    return false;
  }

  valid &= cfg_node["cam0"]["intrinsics"][0].getIfDefined(xi_);
  valid &= cfg_node["cam0"]["intrinsics"][1].getIfDefined(alpha_);
  valid &= cfg_node["cam0"]["intrinsics"][2].getIfDefined(fx_);
  valid &= cfg_node["cam0"]["intrinsics"][3].getIfDefined(fy_);
  valid &= cfg_node["cam0"]["intrinsics"][4].getIfDefined(cx_);
  valid &= cfg_node["cam0"]["intrinsics"][5].getIfDefined(cy_);

  if (!valid) {
    logger_.fatal(
      "Cannot load Camera configurations. Error... one of the intrinsics "
      "values doesn't exist in the config file.");
    return false;
  }

  return true;
}

Matrix<3, 3> Camera::getRotation() const { return R_CW_; }
Vector<3> Camera::getTranslation() const { return translation_; }
Matrix<3, 3> Camera::getRotationBC() const { return eulerZYXdeg_to_R(rotation_BC_); }

void Camera::updatePose(const Ref<const Matrix<3, 3>> rotation,
                        const Ref<const Vector<3>> translation,
                        const Ref<const Vector<3>> rot_perturb) {
  // since we want the camera to look in x direction of quad instead of z,
  // rotate body frame to camera frame
    // Inputs:
  //   rotation    : R_WB (body -> world)
  //   translation : t_WB (body origin in world)
  //   rot_perturb : small extra Euler ZYX on top of body->camera (optional)
  //
  // We want camera pose:
  //   R_WC = R_WB * R_BC * R_perturb
  //   t_WC = t_WB + R_WB * t_BC   (here we assume t_BC = 0)
  //
  // Stored convention in this class:
  //   R_CW_ = R_WC^T  (world -> camera)
  //   translation_ = t_WC

  const Matrix<3,3> R_WB = rotation;
  const Vector<3>   t_WB = translation;

  const Matrix<3,3> R_BC = eulerZYXdeg_to_R(rotation_BC_);
  const Matrix<3,3> R_pert = eulerZYXdeg_to_R(rot_perturb);

  const Matrix<3,3> R_WC = R_WB * R_BC * R_pert;

  // If we have a lever arm t_BC, we can add it here:
  // Vector<3> t_BC(0,0,0);
  // translation_ = t_WB + R_WB * t_BC;
  translation_ = t_WB;

  R_CW_ = R_WC.transpose();
}

Matrix<Eigen::Dynamic, 3> Camera::projectPoints(
  const Ref<const Matrix<Eigen::Dynamic, 3>> points,
  bool is_homogeneous) const {

  // Interpret input as WORLD-frame points. Project to pixels.
  // Output:
  //   if is_homogeneous: [u, v, 1]
  //   else              : [u, v, Zc] (Z in camera frame for convenience)

  const int N = static_cast<int>(points.rows());
  Matrix<Eigen::Dynamic, 3> out(N, 3);
  out.setZero();

  for (int i = 0; i < N; ++i) {
    const Vector<3> Pw = points.row(i);
    // Pc = R_CW * (Pw - t_WC)
    const Vector<3> Pc = R_CW_ * (Pw - translation_);

    Vector<2> uv;
    const bool ok = project_double_sphere(Pc, xi_, alpha_, fx_, fy_, cx_, cy_, uv);

    if (ok) {
      out(i,0) = uv(0);
      out(i,1) = uv(1);
      out(i,2) = is_homogeneous ? 1.0 : Pc(2);  // 1 (homogeneous) or depth Zc
    } else {
      // Mark invalid: NaNs are convenient to filter downstream
      out(i,0) = std::numeric_limits<double>::quiet_NaN();
      out(i,1) = std::numeric_limits<double>::quiet_NaN();
      out(i,2) = std::numeric_limits<double>::quiet_NaN();
    }
  }
  return out;
}

}  // namespace flightlib