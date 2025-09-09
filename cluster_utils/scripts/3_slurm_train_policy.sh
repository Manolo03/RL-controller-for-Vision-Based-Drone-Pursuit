#!/bin/bash -l
#SBATCH --partition teaching
#SBATCH --job-name=train-policy
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --gpus=V100:1
#SBATCH --constraint=GPUMEM16GB
#SBATCH --time=02:00:00
#SBATCH --account=vbdf.pilot.s3it.uzh
#SBATCH --output=logs/run_%j.out
#SBATCH --error=logs/run_%j.err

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

set -e +u pipefail

# Navigate to build directory
cd $HOME/code/VBDF-2025-Team7/cluster_utils
source ./set_vars.sh
cd $HOME/code/VBDF-2025-Team7/flight_ws/src/flightmare/flightpy/src/tracking/

# Exit on errors and echo commands
python train_tracking.py --result_dir $HOME/logs/policies
