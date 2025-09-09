#!/usr/bin/env python3
import argparse
import datetime
import io
import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path
from subprocess import Popen
from typing import Union
from ruamel.yaml import YAML

import numpy as np
import torch
from rpg_baselines.torch.envs import vec_env_wrapper as wrapper
from rpg_baselines.torch.envs.vec_env_wrapper import FlightEnvVec

import wandb

def set_up_cfg_yaml(config):
    """
    Convert the yaml file to string so that the yaml loader from flightlib will
    like it.

    Args:
        config (dict): configuration.
    """
    yaml = YAML()
    yaml.indent(mapping=2, sequence=4, offset=2)

    config_stream = io.StringIO("")
    yaml.dump(config, config_stream)
    config_stream.seek(0)
    config_string = config_stream.read()
    config_stream.close()
    return config_string


def configure_seed(seed: int,
                   env: FlightEnvVec = None) -> None:
    """
    Configure the necessary seeds of numpy, random, and torch.

    Args:
        seed: seed to set.
        env (optional): environment.
    """
    print("[SEED] Set seed to {0}".format(seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # torch.backends.cudnn.benchmark = False
    # torch.backends.cudnn.deterministic = True

    if env is not None:
        env.seed(seed)


def set_random_seed(seed: int,
                    deterministic=False):
    """
    Set random seed.

    Args:
        seed (int): Seed to be used.
        deterministic (bool): Whether to set the deterministic option for
            CUDNN backend, i.e., set `torch.backends.cudnn.deterministic`
            to True and `torch.backends.cudnn.benchmark` to False.
            Default: False.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

