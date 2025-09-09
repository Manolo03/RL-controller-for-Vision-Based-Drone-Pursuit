import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type, Union

import gym
import numpy as np
import torch
import wandb
from ruamel.yaml import YAML
from src.models.base_class import BaseAlgorithm
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.type_aliases import MaybeCallback, Schedule
from stable_baselines3.common.utils import safe_mean
from stable_baselines3.common.vec_env import VecEnv


class OnPolicyAlgorithm(BaseAlgorithm):
    """
    The base for On-Policy algorithms (ex: A2C/PPO).

    Args:
        policy: The policy model to use (MlpPolicy, CnnPolicy, ...)
        env: The environment to learn from (if registered in Gym, then str)
        learning_rate: The learning rate, it can be a function
            of the current progress remaining (from 1 to 0)
        n_steps: The number of steps to run for each environment per update
            (i.e. batch size is n_steps * n_env where n_env is number of
            environment copies running in parallel)
        gamma: Discount factor
        gae_lambda: Factor for trade-off of bias vs variance for
            Generalized Advantage Estimator. Equivalent to classic advantage
            when set to 1.
        ent_coef: Entropy coefficient for the loss calculation
        vf_coef: Value function coefficient for the loss calcula
        ram max_grad_norm: The maximum value for the gradient clip
        ram use_sde: Whether to use generalized State Dependent Exploration
            (gSDE) instead of action noise exploration (default: False)
        sde_sample_freq: Sample a new noise matrix every n steps when using
            gSDE Default: -1 (only sample at the beginning of the rollout)
        tensorboard_log: the log location for tensorboard (if None,
            no logging) or not in a Monitor wrapper.
        policy_kwargs: additional arguments to be passed to the policy
            on creation
        verbose: the verbosity level: 0 no output, 1 info, 2 debug
        seed: Seed for the pseudo random generators
        device: Device (cpu, cuda, ...) on which the code should be run.
            Setting it to auto, the code will be run on the GPU if possible.
        _init_setup_model: Whether or not to build the network at the
            creation of the instance
        supported_action_spaces: The action spaces supported by the algorithm.
    """

    def __init__(
            self,
            policy: Union[str, Type[ActorCriticPolicy]],
            env: Union[Any, str],
            learning_rate: Union[float, Schedule],
            n_steps: int,
            use_tanh_act: bool,
            gamma: float,
            gae_lambda: float,
            ent_coef: float,
            vf_coef: float,
            max_grad_norm: float,
            use_sde: bool,
            sde_sample_freq: int,
            tensorboard_log: Optional[str] = None,
            eval_env: Union[Any, str] = None,
            policy_kwargs: Optional[Dict[str, Any]] = None,
            verbose: int = 0,
            seed: Optional[int] = None,
            device: Union[torch.device, str] = "auto",
            _init_setup_model: bool = True,
            supported_action_spaces: Optional[Tuple[gym.spaces.Space,
                                                    ...]] = None,
    ):

        super(OnPolicyAlgorithm, self).__init__(
            policy=policy,
            env=env,
            learning_rate=learning_rate,
            policy_kwargs=policy_kwargs,
            verbose=verbose,
            device=device,
            use_sde=use_sde,
            sde_sample_freq=sde_sample_freq,
            support_multi_env=True,
            seed=seed,
            tensorboard_log=tensorboard_log,
            supported_action_spaces=supported_action_spaces,
        )

        self.n_steps = n_steps
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.use_tanh_act = use_tanh_act
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.rollout_buffer = None

        self.eval_env = eval_env

        if _init_setup_model:
            self._setup_model()

    def _setup_model(self) -> None:
        self._setup_lr_schedule()
        self.set_random_seed(self.seed)

        self.rollout_buffer = RolloutBuffer(
            self.n_steps,
            self.observation_space,
            self.action_space,
            self.device,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            n_envs=self.n_envs,
        )

        self.policy = self.policy_class(  # pytype:disable=not-instantiable
            self.observation_space,
            self.action_space,
            self.lr_schedule,
            use_sde=self.use_sde,
            **self.policy_kwargs  # pytype:disable=not-instantiable
        )

        if self.use_tanh_act:
            self.policy.action_net = torch.nn.Sequential(
                self.policy.action_net, torch.nn.Tanh()
            )

        self.policy = self.policy.to(self.device)

        self.curriculum_updated = 3

    def load_policy(self, policy_path):
        """
        Load pretrained policy.

        Args:
            policy_path (str): path to the pretrained policy
        """
        # print("POLICY---------------------------------")
        # print(self.policy.state_dict())
        # print("POLICY pth loaded---------------------------------")
        # print(torch.load(policy_path))

        saved_policy = torch.load(policy_path)["state_dict"]

        saved_action_net_dict = dict()
        for key in saved_policy.keys():
            if "policy_net" in key or "action_net" in key:
                saved_action_net_dict[key] = saved_policy[key]

        self.policy.load_state_dict(saved_action_net_dict, strict=False)

    def collect_rollouts(self,
                         env: VecEnv,
                         callback: BaseCallback,
                         rollout_buffer: RolloutBuffer,
                         n_rollout_steps: int,
                         ) -> bool:
        """
        Collect experiences using the current policy and fill a
        ``RolloutBuffer``.
        The term rollout here refers to the model-free notion and should not
        be used with the concept of rollout used in model-based RL or planning.

        Args:
            env: The training environment.
            callback: Callback that will be called at each step
                (and at the beginning and end of the rollout).
            rollout_buffer: Buffer to fill with rollouts.
            n_steps: Number of experiences to collect per environment.

        Returns:
            True if function returned with at least `n_rollout_steps`
            collected, False if callback terminated rollout prematurely.
        """
        assert self._last_obs is not None, \
            "No previous observation was provided"
        n_steps = 0
        rollout_buffer.reset()

        # sample new weights for the state dependent exploration, if use gSDE
        if self.use_sde:
            self.policy.reset_noise(env.num_envs)

        callback.on_rollout_start()

        while n_steps < n_rollout_steps:
            if (self.use_sde and self.sde_sample_freq > 0
                    and n_steps % self.sde_sample_freq == 0):
                # sample a new noise matrix
                self.policy.reset_noise(env.num_envs)

            # normalize observation (for RacingEnv)
            obs_norm = self._last_obs

            # forward the normalized observation into policy network
            with torch.no_grad():
                # convert to pytorch tensor
                obs_tensor = torch.as_tensor(obs_norm).to(self.device)
                actions, values, log_probs = self.policy.forward(obs_tensor)

            actions = actions.cpu().numpy()

            # Rescale and perform action
            clipped_actions = actions

            # clip the actions to avoid out of bound error
            if isinstance(self.action_space, gym.spaces.Box):
                clipped_actions = np.clip(actions,
                                          self.action_space.low,
                                          self.action_space.high)

            # step the actions in the environment
            new_obs, rewards, dones, infos = env.step(clipped_actions)

            # increase the timestamps counter
            self.num_timesteps += env.num_envs

            # give access to local variables
            callback.update_locals(locals())
            if callback.on_step() is False:
                return False

            self._update_info_buffer(infos)
            n_steps += 1

            if isinstance(self.action_space, gym.spaces.Discrete):
                # reshape in case of discrete action
                actions = actions.reshape(-1, 1)

            # feed into rollout buffer
            rollout_buffer.add(obs_norm,
                               actions,
                               rewards,
                               self._last_episode_starts,
                               values,
                               log_probs)

            self._last_obs = new_obs
            self._last_episode_starts = dones

        with torch.no_grad():
            # normalize observation
            obs_norm = self._last_obs

            # Compute value for the last timestep
            obs_tensor = torch.as_tensor(obs_norm).to(self.device)
            _, values, _ = self.policy.forward(obs_tensor)

        # compute the values in rollout buffer
        rollout_buffer.compute_returns_and_advantage(last_values=values,
                                                     dones=dones)
        callback.on_rollout_end()

        return True

    def train(self) -> None:
        """
        Consume current rollout data and update policy parameters.
        Implemented by individual algorithms.
        """
        raise NotImplementedError

    def eval(self, iteration) -> None:
        """
        Test the policy
        """
        raise NotImplementedError

    def update_statistics(self, iteration) -> None:
        """
        Update the statistics of the policy.

        Args:
            iteration (int): the current iteration number.
        """

        # time used for training
        time_elapsed = int((time.time_ns() - self.start_time) / 1e9)
        frequency = int(self.num_timesteps / time_elapsed)

        self.logger.record("Time/iterations",
                           iteration,
                           exclude="tensorboard")
        self.logger.record("Time/steps_per_second", frequency)
        self.logger.record("Time/time_elapsed",
                           f"{time_elapsed}s",
                           exclude="tensorboard")
        self.logger.record("Time/total_timesteps",
                           self.num_timesteps,
                           exclude="tensorboard")

        # log the rollout info
        if len(self.ep_info_buffer) > 0 and len(self.ep_info_buffer[0]) > 0:
            self.logger.record("Rollout/ep_rew_mean",
                               safe_mean([ep_info["r"]
                                          for ep_info in self.ep_info_buffer]))
            self.logger.record("Rollout/ep_len_mean",
                               safe_mean([ep_info["l"]
                                          for ep_info in self.ep_info_buffer]))

        for i in range(self.env.rew_dim - 1):
            reward = safe_mean([ep_info[self.env.reward_names[i]]
                                for ep_info in self.ep_info_buffer])
            wandb.log({f'Rewards/{self.env.reward_names[i]}': reward})
            self.logger.record(f"Rewards/{self.env.reward_names[i]}", reward)
        wandb.log({'Rewards/total_reward': safe_mean(
            [ep_info["r"] for ep_info in self.ep_info_buffer])})

        self.logger.dump(step=self.num_timesteps)

    def dump_setup_config(self, env_cfg):
        """
        Dump the setup config file to the log directory.

        Args:
            env_cfg (dict): the environment configuration.
        """
        # dump the environment config file to the PPO log directory
        new_cfg_dir = self.logger.get_dir() + "/config_tracking.yaml"
        with open(new_cfg_dir, "w") as outfile:
            YAML().dump(env_cfg, outfile)

        # copy quad config files
        agilicious_path = Path(os.environ["AGI_PATH"])
        sim_cfg_path = agilicious_path / "agilib/params/kolibri_simulation.yaml"

        # get quad config file
        quad_cfg_name = YAML().load(open(sim_cfg_path, "r"))["quadrotor"]
        quad_cfg_path = agilicious_path / "agilib/params/quads" / quad_cfg_name
        quad_cfg = YAML().load(open(quad_cfg_path, "r"))

        # overrite the thrust max
        quad_cfg["thrust_max"] = \
            self.env_cfg["environment"]["derated_thrust_max"]

        # dump the quad config file
        new_quad_cfg_path = self.logger.get_dir() + "/" + "quad_config.yaml"
        with open(new_quad_cfg_path, "w") as outfile:
            YAML().dump(quad_cfg, outfile)

    def learn(self,
              total_timesteps: int,
              callback: MaybeCallback = None,
              log_interval: Tuple = (10, 100),
              tb_log_name: str = "OnPolicyAlgorithm",
              reset_num_timesteps: bool = True,
              env_cfg: dict = None
              ) -> "OnPolicyAlgorithm":

        # initial setup
        iteration = 0
        total_timesteps, callback = self._setup_learn(total_timesteps,
                                                      callback,
                                                      reset_num_timesteps,
                                                      tb_log_name)

        # dump the configuration file in the policy folder
        self.dump_setup_config(env_cfg)
        callback.on_training_start(locals(), globals())

        while self.num_timesteps < total_timesteps:
            iteration += 1

            # collect rollout data
            continue_training = self.collect_rollouts(self.env,
                                                      callback,
                                                      self.rollout_buffer,
                                                      self.n_steps)
            if not continue_training:
                break

            # update the training progress
            self._update_current_progress_remaining(self.num_timesteps,
                                                    total_timesteps)
            if log_interval is not None and iteration % log_interval[0] == 0:
                self.update_statistics(iteration)

            # train the policy based on the details of the algorithm
            self.train()

            # every 10 progress reward steps, update curriculum
            if iteration % 10 == 0:
                self.env.curriculum_update()
                self.curriculum_updated += 1

            # update the RMS every 10 iterations
            if iteration % 10 == 0 and iteration <= 1000:
                self.env.update_rms()

            if log_interval is not None and iteration % log_interval[1] == 0:
                policy_path = self.logger.get_dir() + "/Policy/"
                if not os.path.exists(policy_path):
                    os.mkdir(policy_path)

                # save the model parameters
                self.policy.save(
                    policy_path + "iter_{0:05d}.pth".format(iteration))

                self.env.save_rms(save_dir=self.logger.get_dir() + "/RMS",
                                  n_iter=iteration)
                self.eval(iteration)

        callback.on_training_end()

        return self

    def _get_torch_save_params(self) -> Tuple[List[str], List[str]]:
        state_dicts = ["policy", "policy.optimizer"]

        return state_dicts, []
