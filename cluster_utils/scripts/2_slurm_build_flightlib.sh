#!/bin/bash -l
#SBATCH --partition teaching
#SBATCH --job-name=build-flightlib
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=00:05:00
#SBATCH --account=vbdf.pilot.s3it.uzh
#SBATCH --output=logs/build_%j.out
#SBATCH --error=logs/build_%j.err

unset CLUSTER
unset LOCAL

if command -v module &> /dev/null; then
  CLUSTER=true
else
  LOCAL=true
fi

if [ $CLUSTER ]; then
  module load cmake/3.30.5
  module load gcc/11.2.0
  module load mamba
  source activate flight
fi

if [ $LOCAL ]; then
  CBASE=$(conda info --base)
  source "$CBASE/etc/profile.d/conda.sh"
  echo $CBASE
  conda activate end2end
fi

set -eo +u pipefail

# Navigate to build directory
cd $HOME/code/VBDF-2025-Team7/cluster_utils
source ./set_vars.sh
cd $HOME/code/VBDF-2025-Team7/flight_ws/src/flightmare/flightlib/build/


# Exit on errors and echo commands
echo "Starting build job on $(hostname) at $(date)"

# Clean build directory
echo "Cleaning build directory..."
if [[ -e "CMake*" ]]; then
  rm -r CMake*
fi

# Run CMake and build
echo "Running cmake and make ..."
if [ $CLUSTER ]; then
  cmake -DOpenCV_DIR=$HOME/opencv/lib/cmake/opencv4 ..
  make -j32
fi

if [ $LOCAL ]; then
  cmake ..
  make -j16
fi

echo "Build completed at $(date)"

pip install . -v
echo "Install completed at $(date)"
