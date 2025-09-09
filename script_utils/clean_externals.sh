#!/bin/bash

# RUN THIS AT YOUR OWN RISK
if [ -z $AGI_PATH ]
then
  echo "AGI_PATH not set, first run 'source set_vars.sh'"
  exit
fi

if [ -z $FLIGHTMARE_PATH ]
then
  echo "FLIGHTMARE_PATH not set, first run 'source set_vars.sh'"
  exit
fi

rm -rf $AGI_PATH/agilib/externals/acados-download
rm -rf $AGI_PATH/agilib/externals/acados-src
rm -rf $AGI_PATH/agilib/externals/eigen
rm -rf $FLIGHTMARE_PATH/flightlib/externals/cnpy*
rm -rf $FLIGHTMARE_PATH/flightlib/externals/eigen
