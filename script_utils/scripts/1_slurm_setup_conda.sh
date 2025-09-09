#!/bin/bash -l
#SBATCH --partition teaching
#SBATCH --job-name=build-opencv
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --account=vbdf.pilot.s3it.uzh
#SBATCH --output=logs/conda_%j.out
#SBATCH --error=logs/conda_%j.err


unset CLUSTER
unset LOCAL

if command -v module &> /dev/null; then
  CLUSTER=true
else
  LOCAL=true
fi

set -euo pipefail

if [ $CLUSTER ]; then
  module load cmake/3.30.5
  module load gcc/11.2.0
  module load mamba
fi

conda create -n flight python=3.9 cmake=3.19.5
conda run -n flight conda install pytorch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 pytorch-cuda=12.1 -c pytorch -c nvidia
conda run -n flight conda install -c conda-forge tensorboard=2.6.0
conda run -n flight pip install gym ruamel.yaml==0.17.32 pandas matplotlib scikit-learn opencv-python==4.6.0.66 pyyaml einops timm wandb gymnasium numpy==1.24.3 importlib-metadata

cd $HOME/code/flight/encoders/drone_detect_yolov5
conda run -n flight pip install -r requirements.txt

