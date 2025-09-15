#pragma once

#include "agilib/bridge/crsf/crsf_bridge_params.hpp"
#include "agilib/bridge/crsf/crsf_encoding.hpp"
#include "agilib/bridge/serial_bridge.hpp"
#include "agilib/types/feedback.hpp"

namespace agi {
class CRSFBridge : public SerialBridge {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  CRSFBridge(const Quadrotor& quad, const CRSFParams& params,
             const TimeFunction time_function);

 protected:
  using SerialBridge::sendCommand;
  virtual bool sendCommand(const Command& command, const bool active) override;
  void receiveCallback(const char* const buffer, const int length);

  Quadrotor quad_;
  CRSFEncoding encoding_;
};

}  // namespace  agi
