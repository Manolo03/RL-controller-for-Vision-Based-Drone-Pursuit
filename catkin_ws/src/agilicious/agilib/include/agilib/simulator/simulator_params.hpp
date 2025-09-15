#pragma once

#include "agilib/base/module.hpp"
#include "agilib/base/parameter_base.hpp"
#include "agilib/math/integrator_base.hpp"
#include "agilib/math/integrator_euler.hpp"
#include "agilib/math/integrator_rk4.hpp"
#include "agilib/math/integrator_symplectic_euler.hpp"
#include "agilib/simulator/low_level_controller_base.hpp"
#include "agilib/simulator/low_level_controller_betaflight.hpp"
#include "agilib/simulator/low_level_controller_pd.hpp"
#include "agilib/simulator/low_level_controller_simple.hpp"
#include "agilib/simulator/model_base.hpp"
#include "agilib/simulator/model_battery.hpp"
#include "agilib/simulator/model_body_drag.hpp"
#include "agilib/simulator/model_init.hpp"
#include "agilib/simulator/model_lin_cub_drag.hpp"
#include "agilib/simulator/model_motor.hpp"
#include "agilib/simulator/model_propeller_bem.hpp"
#include "agilib/simulator/model_rigid_body.hpp"
#include "agilib/simulator/model_rotor_simple_augmentation.hpp"
#include "agilib/simulator/model_thrust_torque_simple.hpp"
#include "agilib/simulator/model_scale.hpp"
#include "agilib/types/quadrotor.hpp"
#include "agilib/utils/file_utils.hpp"
#include "agilib/utils/module_config.hpp"

namespace agi {
class SimulatorParams : public ParameterBase {
 public:
  SimulatorParams(const Quadrotor& quadrotor = Quadrotor());
  SimulatorParams(const fs::path& filename,
                  const fs::path& agi_param_directory = "");

  using ParameterBase::load;
  bool load(const Yaml& node) override;

  bool valid() const override;

  bool createModelPipeline(
    std::vector<std::shared_ptr<ModelBase>>& model_pipeline) const;
  bool createLowLevelController(
    std::shared_ptr<LowLevelControllerBase>& ctrl) const;
  bool createIntegrator(std::shared_ptr<IntegratorBase>& integrator,
                        DynamicsFunction dynamics_function) const;

  fs::path agi_param_directory_;
  fs::path ros_param_directory_;

  std::string controller_name_;
  fs::path controller_file_;

  std::string integrator_name_;
  Scalar sim_dt_;
  Scalar delay_;

  fs::path imu_file_;
  bool enable_imu_;

  fs::path quad_file_;
  Quadrotor quadrotor_;

 private:
  Logger logger_{"SimulatorParams"};
  std::vector<ModuleConfig> model_configs_;
};
}  // namespace agi
