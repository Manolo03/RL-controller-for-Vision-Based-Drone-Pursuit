### Installation
#### Getting the code
```
git clone git@github.com:uzh-rpg/flight.git && cd flight
git submodule update --init --recursive
cd agilicious && git checkout dh/flightmare && cd ..
cd flightmare && git checkout dh/master && cd ..
```

#### Creating a Conda Environment
To get rid of the cumbersome issues that stuff is not compatible, we don't create the conda environment from a yaml but instead manually all packages that are required.
```
conda create -n "flight" python=3.8.16
conda activate flight
conda install pytorch torchvision torchaudio pytorch-cuda=11.7 -c pytorch -c nvidia
conda install -c conda-forge tensorboard=2.6.0
pip install gym ruamel.yaml pandas matplotlib scikit-learn
```

If we want to use the environment set up including [habitat-sim](https://github.com/facebookresearch/habitat-sim), please
follow the following steps:
```
conda create -n fly-habitat python=3.9 cmake=3.14.0
conda activate fly-habitat
conda install pytorch torchvision torchaudio pytorch-cuda=11.7 -c pytorch -c nvidia 
conda install -c conda-forge tensorboard=2.6.0
pip install gym ruamel.yaml pandas matplotlib scikit-learn opencv-python pyyaml einops
```
First you need to build habitat-sim. Please follow the instructions [here](https://github.com/facebookresearch/habitat-sim/blob/main/BUILD_FROM_SOURCE.md)

Then you could build Agilicious and Flightmare with the following commands:
```
source set_vars.sh
cd flightmare/flightlib/build && cmake .. && make -j && pip install . -v && cd ../../../
```
