
"use strict";

let Setpoint = require('./Setpoint.js');
let RotorFeedbackStamped = require('./RotorFeedbackStamped.js');
let Command = require('./Command.js');
let UInt8Stamped = require('./UInt8Stamped.js');
let DebugMsg = require('./DebugMsg.js');
let QuadState = require('./QuadState.js');
let Reference = require('./Reference.js');
let Telemetry = require('./Telemetry.js');

module.exports = {
  Setpoint: Setpoint,
  RotorFeedbackStamped: RotorFeedbackStamped,
  Command: Command,
  UInt8Stamped: UInt8Stamped,
  DebugMsg: DebugMsg,
  QuadState: QuadState,
  Reference: Reference,
  Telemetry: Telemetry,
};
