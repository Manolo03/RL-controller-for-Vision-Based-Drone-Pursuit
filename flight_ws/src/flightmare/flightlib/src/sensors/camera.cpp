#include "flightlib/sensors/camera.hpp"

namespace flightlib {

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

void Camera::updatePose(const Ref<const Matrix<3, 3>> rotation,
                        const Ref<const Vector<3>> translation,
                        const Ref<const Vector<3>> rot_perturb) {
  // since we want the camera to look in x direction of quad instead of z,
  // rotate body frame to camera frame
  std::cerr << "Not implemented yet" << std::endl;
}

Matrix<Eigen::Dynamic, 3> Camera::projectPoints(
  const Ref<const Matrix<Eigen::Dynamic, 3>> points,
  bool is_homogeneous) const {

  std::cerr << "Not implemented yet" << std::endl;
  return 0 * points;
}

}  // namespace flightlib
