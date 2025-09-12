#pragma once

// agilib
#include "agilib/math/types.hpp"
#include "agilib/utils/logger.hpp"
#include "agilib/utils/yaml.hpp"

// flightlib
#include "flightlib/common/utils.hpp"

using namespace agi;

namespace flightlib {

class Camera {
 public:
  Camera(const std::string& cfg_node, const Ref<const Vector<3>> rot_euler);
  Camera(const agi::Yaml& cfg_node, const Ref<const Vector<3>> rot_euler);
  ~Camera();

  bool loadParams(const agi::Yaml& cfg_node);

  // getters
  Scalar getWidth() const { return width_; };
  Scalar getHeight() const { return height_; };
  Matrix<3, 3> getRotation() const;
  Vector<3> getTranslation() const;
  Matrix<3, 3> getRotationBC() const;

  // update curren frame based on the pose
  void updatePose(const Ref<const Matrix<3, 3>> rotation,
                  const Ref<const Vector<3>> translation,
                  const Ref<const Vector<3>> rot_perturb = Vector<3>::Zero());

  Matrix<Eigen::Dynamic, 3> projectPoints(
    const Ref<const Matrix<Eigen::Dynamic, 3>> points,
    bool is_homogeneous = false) const;

 private:
  Logger logger_{"Camera"};
  int width_;
  int height_;

  // intrinsics
  Scalar fx_;
  Scalar fy_;
  Scalar cx_;
  Scalar cy_;
  Scalar xi_;
  Scalar alpha_;

  Vector<3> translation_;
  Matrix<3, 3> R_CW_;
  Vector<3> rotation_BC_{0.0, 0.0, 0.0};
};
}  // namespace flightlib
