#pragma once

#include <cstdlib>

#include "agilib/base/parameter_base.hpp"
#include "agilib/bridge/thrust_map.hpp"
#include "agilib/serial/serial_settings.hpp"

namespace agi {

struct CRSFParams : public ParameterBase {
  bool load(const fs::path& filename) override;
  bool load(const Yaml& node) override;

  friend std::ostream& operator<<(std::ostream& os, const CRSFParams& settings);

  static constexpr char START_DELIMITER = static_cast<char>(0xEA);
  static constexpr char END_DELIMITER = static_cast<char>(0xEE);

  SerialSettings serial_settings{"/dev/ttyUSB0", 416666, START_DELIMITER,
                                 END_DELIMITER};

  Scalar timeout{0.0};
  int n_timeouts_for_lock{4};  // dont know if should change it

  Vector<3> omega_max{1.0, 1.0, 1.0};
  ThrustMap thrust_map_;
};

}  // namespace agi
