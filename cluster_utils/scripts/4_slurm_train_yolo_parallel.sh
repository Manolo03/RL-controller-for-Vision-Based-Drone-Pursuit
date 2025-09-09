#!/bin/bash -l
#SBATCH --partition teaching
#SBATCH --job-name=train-yolo
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --gpus=V100:3
#SBATCH --constraint=GPUMEM16GB
#SBATCH --time=01:00:00
#SBATCH --account=vbdf.pilot.s3it.uzh
#SBATCH --output=yolo_training/run_%j.out
#SBATCH --error=yolo_training/run_%j.err

unset CLUSTER
unset LOCAL

if command -v module &> /dev/null; then
  CLUSTER=true
else
  LOCAL=true
fi

echo "CUDA_VISIBLE_DEVICES"
echo $CUDA_VISIBLE_DEVICES
echo "SLURM_JOB_GPUS"
echo $SLURM_JOB_GPUS

nvidia-smi -L

set -eo +u pipefail

if [ $CLUSTER ]; then
  module load cmake/3.30.5
  module load gcc/11.2.0
  module load mamba
  source activate flight
fi

# Navigate to build directory
cd $HOME/code/flight/
source ./set_vars.sh
cd $HOME/code/flight/encoders/drone_detect_yolov5/

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

python -m torch.distributed.run --nproc_per_node 2 train.py --epochs 500 --data drone.yaml --img 1280 --device 0,1,2,3 --batch 24 --weights yolov5n.pt --cfg ./models/yolov5n.yaml --single-cls --cache ram
