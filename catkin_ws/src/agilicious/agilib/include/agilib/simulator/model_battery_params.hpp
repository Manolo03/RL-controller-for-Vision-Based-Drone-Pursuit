#pragma once

#include "agilib/base/parameter_base.hpp"
#include "agilib/math/types.hpp"
#include "agilib/utils/logger.hpp"

namespace agi {

struct BatteryParameters : public ParameterBase {
  BatteryParameters();

  using ParameterBase::load;
  bool load(const Yaml& node) override;

  bool valid() const override;

  Scalar cell_series_ = NAN;    // number of cells in series
  Scalar cell_parallel_ = NAN;  // number of cells in parallel
  Scalar cell_capacity_ = NAN;  // capacity of a single cell
  Scalar u_0_ = NAN;            // cell voltage at 100 charge
  Scalar time_constant_ = NAN;  // time constant of RC circuit
  Scalar tc_short_ = NAN;       // time constant of battery voltage itself

  // Those coefficients come from the work
  // "Range, Endurance and Optimal Speed Estimates for multicopters"
  Scalar power_coefficient_ = NAN;
  Scalar energy_coefficients_lin_ = NAN;
  Scalar energy_coefficients_square_ = NAN;
  Scalar energy_coefficients_cube_ = NAN;

  Scalar r_coeff_power_ = NAN;
  Scalar r_coeff_capacity_ = NAN;
  Scalar r_min_ = NAN;
};

}  // namespace agi
