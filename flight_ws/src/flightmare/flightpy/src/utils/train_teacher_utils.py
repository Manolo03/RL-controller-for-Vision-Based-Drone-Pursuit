import os
import wandb
import datetime
import numpy as np

from pathlib import Path
from ruamel.yaml import YAML

np.finfo(np.dtype("float32"))
np.finfo(np.dtype("float64"))


def set_up_config(args):
    """
    Set up the configuration file for the training.

    Args:
        args: arguments from the command line.

    Returns:
        cfg: configuration file.
    """
    flightmare_path = Path(os.environ["FLIGHTMARE_PATH"])
    cfgs_folder = flightmare_path / args.basepath

    # get all paths to configuration files
    cfg_file = cfgs_folder / args.cfg_file

    # load the main config file
    cfg = YAML().load(open(cfg_file, "r"))

    # Overwrite yaml options with command line options
    cfg["environment"]["derated_thrust_max"] = args.thrust_max
    cfg["main"]["num_envs"] = args.num_envs

    return cfg


def wandb_init(config, result_dir):

    # initialize wandb
    timestamp = datetime.datetime.now().strftime("%m-%d-%H-%M-%S")

    # get PPO num path
    ppo_lists = [run for run in os.listdir(result_dir) if "PPO" in run]
    existing_runs = [run.split("_")[1] for run in ppo_lists]
    new_num = max([int(run) for run in existing_runs]) + 1 if len(existing_runs) > 0 else 0

    # set up the project name
    proj_name = f"PPO_{new_num}"

    wandb.init(name=proj_name, project="tracking", config=config)
