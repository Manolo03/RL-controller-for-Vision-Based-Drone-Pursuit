
// pybind11
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

// flightlib
#include "flightlib/envs/env_base.hpp"
#include "flightlib/envs/tracking_env/tracking_env.hpp"
#include "flightlib/envs/tracking_env/tracking_vec_env.hpp"
#include "flightlib/envs/vec_env_base.hpp"

#include "agilib/math/types.hpp"


namespace py = pybind11;
using namespace flightlib;
PYBIND11_MODULE(flightgym, m) {
  py::class_<TrackingVecEnv>(m, "TrackingVecEnv_v0")
    .def(py::init<>())
    .def(py::init<const std::string&>())
    .def("reset",
         static_cast<bool (TrackingVecEnv::*)(agi::Ref<agi::MatrixRowMajor<>>)>(
           &TrackingVecEnv::reset),
         "reset")
    .def("step", &TrackingVecEnv::step)
    .def("setSeed", &TrackingVecEnv::setSeed)
    .def("isTerminalState", &TrackingVecEnv::isTerminalState)
    .def("curriculumUpdate", &TrackingVecEnv::curriculumUpdate)
    .def("setTestMode", &TrackingVecEnv::setTestMode)
    .def("getObs", &TrackingVecEnv::getObs)
    .def("getQuadAct", &TrackingVecEnv::getQuadAct)
    .def("getQuadState", &TrackingVecEnv::getQuadState)
    .def("getActorState", &TrackingVecEnv::getActorState)
    .def("setQuadState", &TrackingVecEnv::setQuadState)
    .def("getNumOfEnvs", &TrackingVecEnv::getNumOfEnvs)
    .def("getObsDim", &TrackingVecEnv::getObsDim)
    .def("getActDim", &TrackingVecEnv::getActDim)
    .def("getRewDim", &TrackingVecEnv::getRewDim)
    .def("getRewardNames", &TrackingVecEnv::getRewardNames)
    .def("getExtraInfoNames", &TrackingVecEnv::getExtraInfoNames)
    .def("__repr__", [](const TrackingVecEnv& a) {
      return "RPG Vision-based Drone Tracking Environment";
    });
}
