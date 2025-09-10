#!/bin/bash -l
#SBATCH --partition teaching
#SBATCH --job-name=tensorboard
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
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
cd $HOME/logs/policies
tensorboard --logdir .
