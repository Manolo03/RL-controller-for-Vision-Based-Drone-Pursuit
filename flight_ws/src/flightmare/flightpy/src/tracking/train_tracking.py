#!/usr/bin/env python3
import argparse
import os
from copy import deepcopy
from pathlib import Path

import torch
from flightgym import TrackingVecEnv_v0
from stable_baselines3.common.utils import get_linear_fn
from stable_baselines3.ppo.policies import MlpPolicy

from rpg_baselines.torch.envs import vec_env_wrapper as wrapper
from src.models.ppo import PPO
from src.utils.train_teacher_utils import set_up_config, wandb_init
from src.utils.train_utils import configure_seed, set_up_cfg_yaml


def arg_parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--use_wandb", action="store_true", default=False)
    parser.add_argument("--trial", type=int, default=None, help="trained weight path")
    parser.add_argument("--iter", type=int, default=None, help="trained weight path")
    parser.add_argument("--num_envs", type=int, default=100, help="number of evaluation envs.")
    parser.add_argument("--thrust_max", type=float, default=1.0, help="max thrust force") # TODO set to 1.0 default=2.5
    parser.add_argument(
        "--basepath", type=str, default="flightpy/configs/tracking", help="path to config files"
    )
    parser.add_argument(
        "--result_dir", type=str, default="../../../flightpilot/policies", help="where to save the results."
    )
    parser.add_argument(
        "--cfg_file", type=str, default="config_tracking.yaml", help="Config file name"
    )
    args = parser.parse_args()
    return args


def main():
    # initialization setup
    args = arg_parse()
    cfg = set_up_config(args)

    # initialize wandb
    if not args.use_wandb:
        os.environ["WANDB_MODE"] = "disabled"
    wandb_init(cfg, args.result_dir)

    # generate training and evaluation environments
    env = wrapper.FlightEnvVec(TrackingVecEnv_v0(set_up_cfg_yaml(cfg)))

    # set random seed
    configure_seed(args.seed, env=env)

    # create eval env
    eval_cfg = deepcopy(cfg)
    eval_cfg["main"]["num_envs"] = 1
    eval_cfg["main"]["test_env"] = "yes"

    eval_env = wrapper.FlightEnvVec(TrackingVecEnv_v0(set_up_cfg_yaml(eval_cfg)))

    # save the configuration and other files
    log_dir = Path(args.result_dir)

    if args.iter is not None and args.trial is not None:
        rms_path = log_dir / f"PPO_{args.trial}" / "RMS" / f"iter_{args.iter:05d}.npz"
        env.load_rms(rms_path)

    # PPO teacher model
    model = PPO(
        tensorboard_log=str(log_dir),
        policy=MlpPolicy,
        policy_kwargs=dict(
            activation_fn=torch.nn.ReLU,
            net_arch=[dict(pi=cfg["ppo"]["net_arch_pi"], vf=cfg["ppo"]["net_arch_vf"])],
            log_std_init=cfg["ppo"]["log_std_init"],
        ),
        env=env,
        use_tanh_act=True,
        gae_lambda=cfg["ppo"]["gae_lambda"],
        gamma=cfg["ppo"]["gamma"],
        n_steps=cfg["ppo"]["n_steps"],
        ent_coef=cfg["ppo"]["ent_coef"],
        vf_coef=cfg["ppo"]["vf_coef"],
        max_grad_norm=cfg["ppo"]["max_grad_norm"],
        batch_size=cfg["ppo"]["batch_size"],
        learning_rate=get_linear_fn(
            cfg["ppo"]["learning_rate"]["start"],
            cfg["ppo"]["learning_rate"]["end"],
            cfg["ppo"]["learning_rate"]["end_fraction"],
        ),
        clip_range=cfg["ppo"]["clip_range"],
        use_sde=False,  # don't use (gSDE), doesn't work
        eval_env=eval_env, 
        env_cfg=cfg,
        verbose=1,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),

    )

    if args.iter is not None and args.trial is not None:
        policy_path = log_dir / f"PPO_{args.trial}" / "Policy" / f"iter_{args.iter:05d}.pth"
        model.load_policy(policy_path)

    # train the model
    model.learn(total_timesteps=int(2 * 1e8), log_interval=(10, 100, 10), env_cfg=cfg) # TODO multiplied by 2 to get 8000 iterations


if __name__ == "__main__":
    main()
