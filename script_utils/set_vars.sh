#!/bin/sh
export AGI_PATH=${HOME}/code/agilicious
export FLIGHTMARE_PATH=$(pwd)/../flight_ws/src/flightmare
export ENCODER_PATH=$(pwd)/../flight_ws/src/encoders
if [ -e $PYTHONPATH ]
then
  PYTHONPATH=""
fi
export PYTHONPATH=${PYTHONPATH}:${FLIGHTMARE_PATH}/flightpy
export PYTHONPATH=${PYTHONPATH}:${FLIGHTMARE_PATH}/flightpy/stable-baselines3
export PYTHONPATH=${PYTHONPATH}:${FLIGHTMARE_PATH}/flightpy/stable-baselines3-contrib
export PYTHONPATH=${PYTHONPATH}:${FLIGHTMARE_PATH}/flightrender/
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:${AGI_PATH}/agilib/externals/acados-src/lib
