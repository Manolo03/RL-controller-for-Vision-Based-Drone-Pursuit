import os
import warnings
from typing import Any, Callable, Dict, Optional, Type, Union

import matplotlib
import numpy as np
import pandas as pd
import torch
from gym import spaces
from rpg_baselines.torch.racing_utils.columns import quad_cmd_columns, quad_state_columns
from scipy.spatial.transform import Rotation as R
from src.models.on_policy_algorithm import OnPolicyAlgorithm
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.type_aliases import MaybeCallback
from stable_baselines3.common.utils import explained_variance, get_schedule_fn
from torch.nn import functional as F

import wandb

matplotlib.use("agg")


class PPO(OnPolicyAlgorithm):
    """
    Proximal Policy Optimization algorithm (PPO) (clip version)

    Paper: https://arxiv.org/abs/1707.06347
    Code: This implementation borrows code from OpenAI Spinning Up
    (https://github.com/openai/spinningup/)
    https://github.com/ikostrikov/pytorch-a2c-ppo-acktr-gail and
    and Stable Baselines
    (PPO2 from https://github.com/hill-a/stable-baselines)

    Introduction to PPO:
        https://spinningup.openai.com/en/latest/algorithms/ppo.html

    Args:
        policy: The policy model to use (MlpPolicy, CnnPolicy, ...)
        env: The environment to learn from (if registered in Gym,
            can be str)
        learning_rate: The learning rate, it can be a function
            of the current progress remaining (from 1 to 0)
        n_steps: The number of steps to run for each environment per update
            (i.e. rollout buffer size is n_steps * n_envs where n_envs is
            number of environment copies running in parallel)
            NOTE: n_steps * n_envs must be greater than 1 (because of the
            advantage normalization)
            See https://github.com/pytorch/pytorch/issues/29372
        batch_size: Minibatch size
        n_epochs: Number of epoch when optimizing the surrogate loss
        gamma: Discount factor
        gae_lambda: Factor for trade-off of bias vs variance for Generalized
            Advantage Estimator
        clip_range: Clipping parameter, it can be a function of the current
            progress remaining (from 1 to 0).
        clip_range_vf: Clipping parameter for the value function,
            it can be a function of the current progress remaining
            (from 1 to 0). This is a parameter specific to the OpenAI
            implementation. If None is passed (default), no clipping will be
            done on the value function.
            IMPORTANT: this clipping depends on the reward scaling.
        ent_coef: Entropy coefficient for the loss calculation
        vf_coef: Value function coefficient for the loss calculation
        max_grad_norm: The maximum value for the gradient clipping
        use_sde: Whether to use generalized State Dependent Exploration
            (gSDE) instead of action noise exploration (default: False)
        sde_sample_freq: Sample a new noise matrix every n steps when using
            gSDE Default: -1 (only sample at the beginning of the rollout)
        target_kl: Limit the KL divergence between updates,
            because the clipping is not enough to prevent large update
            see issue #213
            (cf https://github.com/hill-a/stable-baselines/issues/213)
            By default, there is no limit on the kl div.
        tensorboard_log: the log location for tensorboard (if None,
            no logging) used for evaluating the agent periodically.
            (Only available when passing string for the environment)
        policy_kwargs: additional arguments to be passed to the policy on
            creation
        verbose: the verbosity level: 0 no output, 1 info, 2 debug
        seed: Seed for the pseudo random generators
        device: Device (cpu, cuda, ...) on which the code should be run.
            Setting it to auto, the code will be run on the GPU if possible.
        _init_setup_model: Whether or not to build the network at the
            creation of the instance
    """

    def __init__(
        self,
        policy: Union[str, Type[ActorCriticPolicy]],
        env: Union[Any, str],
        learning_rate: Union[float, Callable] = 3e-4,
        n_steps: int = 2048,
        use_tanh_act: bool = True,
        batch_size: Optional[int] = 64,
        n_epochs: int = 10,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: Union[float, Callable] = 0.2,
        clip_range_vf: Union[None, float, Callable] = None,
        ent_coef: float = 0.0,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        use_sde: bool = False,
        sde_sample_freq: int = -1,
        target_kl: Optional[float] = None,
        tensorboard_log: Optional[str] = None,
        eval_env: Union[Any, str] = None,
        policy_kwargs: Optional[Dict[str, Any]] = None,
        verbose: int = 0,
        seed: Optional[int] = None,
        device: Union[torch.device, str] = "auto",
        env_cfg: str = None,
        _init_setup_model: bool = True,
    ):

        super(PPO, self).__init__(
            policy,
            env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            gamma=gamma,
            gae_lambda=gae_lambda,
            ent_coef=ent_coef,
            use_tanh_act=use_tanh_act,
            vf_coef=vf_coef,
            max_grad_norm=max_grad_norm,
            use_sde=use_sde,
            sde_sample_freq=sde_sample_freq,
            tensorboard_log=tensorboard_log,
            policy_kwargs=policy_kwargs,
            verbose=verbose,
            device=device,
            eval_env=eval_env,
            seed=seed,
            _init_setup_model=False,
            supported_action_spaces=(
                spaces.Box,
                spaces.Discrete,
                spaces.MultiDiscrete,
                spaces.MultiBinary,
            ),
        )

        if self.env is not None:
            # check that `n_steps * n_envs > 1` to avoid NaN
            # when doing advantage normalization
            buffer_size = self.env.num_envs * self.n_steps
            assert buffer_size > 1, (
                f"`n_steps * n_envs` must be greater than 1. "
                f"Currently n_steps={self.n_steps} and "
                f" n_envs={self.env.num_envs}"
            )

            # check that the rollout buffer size is a multiple of
            # the mini-batch size
            untruncated_batches = buffer_size // batch_size
            if buffer_size % batch_size > 0:
                warnings.warn(
                    f"You have specified a mini-batch size of {batch_size},"
                    " but because the `RolloutBuffer` is of size"
                    f"`n_steps * n_envs = {buffer_size}`,"
                    f" after every {untruncated_batches} "
                    "untruncated mini-batches,"
                    " there will be a truncated mini-batch of size "
                    f"{buffer_size % batch_size}\n"
                    "We recommend using a `batch_size` that is a"
                    " multiple of `n_steps * n_envs`.\n"
                    f"Info: (n_steps={self.n_steps}"
                    f" and n_envs={self.env.num_envs})"
                )

        self.actor_drone_state_columns = [f"actor_{label}" for label in quad_state_columns]
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.clip_range = clip_range
        self.clip_range_vf = clip_range_vf
        self.target_kl = target_kl

        self.env_cfg = env_cfg
        self.counter = 0

        if _init_setup_model:
            self._setup_model()

    def _setup_model(self) -> None:
        super(PPO, self)._setup_model()

        # Initialize schedules for policy/value clipping
        self.clip_range = get_schedule_fn(self.clip_range)
        if self.clip_range_vf is not None:
            if isinstance(self.clip_range_vf, (float, int)):
                assert self.clip_range_vf > 0, (
                    "`clip_range_vf` must be positive, " "pass `None` to deactivate vf clipping"
                )

            self.clip_range_vf = get_schedule_fn(self.clip_range_vf)

    def train(self) -> None:
        """
        Update policy using the currently gathered rollout buffer.
        """
        self.policy.train()

        # update optimizer learning rate
        self._update_learning_rate(self.policy.optimizer)

        # compute current clip range based on the current progress
        clip_range = self.clip_range(self._current_progress_remaining)

        # optional: clip range for the value function
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)

        entropy_losses, all_kl_divs = [], []
        pg_losses, value_losses = [], []
        clip_fractions = []

        # train for n_epochs epochs
        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            # Do a complete pass on the rollout buffer
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    # Convert discrete action from float to long
                    actions = rollout_data.actions.long().flatten()

                # re-sample the noise matrix because the log_std has changed
                if self.use_sde:
                    self.policy.reset_noise(self.batch_size)

                # get the 1. estimated values 2. log likelihood of taking
                # the actions under the current policy 3. entropy of the action
                # distribution
                values, log_prob, entropy = self.policy.evaluate_actions(
                    rollout_data.observations, actions
                )
                values = values.flatten()

                # normalize advantage
                advantages = rollout_data.advantages
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                # ratio between old and new policy, should be one at
                # the first iteration
                ratio = torch.exp(log_prob - rollout_data.old_log_prob)

                # clipped surrogate loss
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * torch.clamp(ratio, 1 - clip_range, 1 + clip_range)
                policy_loss = -torch.min(policy_loss_1, policy_loss_2).mean()

                # logging
                pg_losses.append(policy_loss.item())
                clip_fraction = torch.mean((torch.abs(ratio - 1) > clip_range).float()).item()
                clip_fractions.append(clip_fraction)

                if self.clip_range_vf is None:
                    # no clipping
                    values_pred = values
                else:
                    # clip the different between old and new value
                    # NOTE: this depends on the reward scaling
                    values_pred = rollout_data.old_values + torch.clamp(
                        values - rollout_data.old_values, -clip_range_vf, clip_range_vf
                    )

                # value loss using the TD(gae_lambda) target
                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(value_loss.item())

                # entropy loss favor exploration
                if entropy is None:
                    # approximate entropy when no analytical form
                    entropy_loss = -torch.mean(-log_prob)
                else:
                    entropy_loss = -torch.mean(entropy)

                entropy_losses.append(entropy_loss.item())

                loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss

                # Optimization step
                self.policy.optimizer.zero_grad()
                loss.backward()
                # Clip grad norm
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()
                approx_kl_divs.append(
                    torch.mean(rollout_data.old_log_prob - log_prob).detach().cpu().numpy()
                )

            all_kl_divs.append(np.mean(approx_kl_divs))

            if self.target_kl is not None and np.mean(approx_kl_divs) > 1.5 * self.target_kl:
                print(
                    f"Early stopping at step {epoch} due to reaching max"
                    f"kl: {np.mean(approx_kl_divs):.2f}"
                )
                break

        self._n_updates += self.n_epochs
        explained_var = explained_variance(
            self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten()
        )

        self.counter += 1

        # logs
        self.logger.record("Train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("Train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("Train/value_loss", np.mean(value_losses))
        self.logger.record("Train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("Train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("Train/loss", loss.item())
        self.logger.record("Train/explained_variance", explained_var)
        if hasattr(self.policy, "log_std"):
            self.logger.record("Train/std", torch.exp(self.policy.log_std).mean().item())

        self.logger.record("Train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("Train/clip_range", clip_range)
        if self.clip_range_vf is not None:
            self.logger.record("Train/clip_range_vf", clip_range_vf)

        #  wandb_logs = self.logger.name_to_value
        #  wandb.log(wandb_logs)

    def eval(self, iteration) -> None:
        self.policy.eval()
        save_path = self.logger.get_dir() + "/Eval"
        os.makedirs(save_path, exist_ok=True)
        self.eval_env.load_rms(self.logger.get_dir() + "/RMS/iter_{0:05d}.npz".format(iteration))

        print("Evaluating the policy at iteration {0}".format(iteration))

        # use the original codes for the evaluation
        columns = []
        columns += (
            quad_state_columns
            + quad_cmd_columns
            + self.actor_drone_state_columns
            + [
                "env_id",
                "flightmode",
                "time",
            ]
            + self.eval_env.reward_names
            + [ "bbox_0", "bbox_1", "bbox_2", "bbox_3"]
        )
        traj_df = pd.DataFrame(columns=columns)
        max_ep_length = 2900

        obs = self.eval_env.reset(random_mode=False)
        crash = 0

        data_list = []
        obs_list = []

        for _ in range(max_ep_length):
            act, _ = self.policy.predict(obs, deterministic=True)
            act = np.array(act, dtype=np.float64)

            obs, rew, done, info = self.eval_env.step(act)
            obs_list.append(obs)
            detailed_rewards = self.eval_env.get_all_rewards()

            state = self.eval_env.get_quad_state()
            actor_state = self.eval_env.get_actor_state()
            action = self.eval_env.get_quad_act()

            flight_mode = np.zeros(shape=(self.eval_env.num_envs, 1))
            bbox = np.zeros(shape=(self.eval_env.num_envs, 4))
            for i in range(self.eval_env.num_envs):
                flight_mode[i] = info[i]["extra_info"]["flightmode"]
                bbox[i, 0] = info[i]["extra_info"]["bbox_0"]
                bbox[i, 1] = info[i]["extra_info"]["bbox_1"]
                bbox[i, 2] = info[i]["extra_info"]["bbox_2"]
                bbox[i, 3] = info[i]["extra_info"]["bbox_3"]

                if flight_mode[i] == 1:
                    crash += 1

                quat = state[i, 3:7]
                if np.linalg.norm(quat) < 1e-6:
                    quat = np.array([1.0, 0.0, 0.0, 0.0])

                acc = state[i, 13:16].reshape((3, 1))
                r_B = R.from_quat([-quat[1], -quat[2], -quat[3], quat[0]]).as_matrix()
                state[i, 28:31] = np.matmul(r_B, acc)[:, 0]

                actor_quat = actor_state[i, 3:7]
                if np.linalg.norm(actor_quat) < 1e-6:
                    actor_quat = np.array([1.0, 0.0, 0.0, 0.0])

                actor_acc = actor_state[i, 13:16].reshape((3, 1))
                actor_r_B = R.from_quat([-actor_quat[1], -actor_quat[2], -actor_quat[3], actor_quat[0]]).as_matrix()
                actor_state[i, 28:31] = np.matmul(actor_r_B, actor_acc)[:, 0]

            # stack all the data
            env_ids = np.arange(self.eval_env.num_envs)[:, None]
            data = np.hstack(
                (
                    state,
                    action,
                    actor_state,
                    env_ids,
                    done[:, None],
                    flight_mode,
                    detailed_rewards,
                    bbox,
                )
            ).squeeze()
            data_list.append(data)

        df = pd.DataFrame(data=data_list, columns=columns)
        csv_path = save_path + "/traj_{0:05d}.csv".format(iteration)
        df.to_csv(csv_path)

        df = pd.DataFrame(data=obs_list, columns=["obs_%2i" % i for i in range(obs_list[0].shape[0])])
        csv_path = save_path + "/obs_{0:05d}.csv".format(iteration)
        df.to_csv(csv_path)


        #  wandb.log({"Plots/figure_2d": wandb.Image(fig_dynamics_path),
        #  "Plots/combine": wandb.Image(fig_states_path),
        #  "Iteration": iteration})

    def learn(
        self,
        total_timesteps: int,
        callback: MaybeCallback = None,
        log_interval: tuple = (10, 100, 10),
        tb_log_name: str = "PPO",
        reset_num_timesteps: bool = True,
        env_cfg: str = None,
    ) -> OnPolicyAlgorithm:

        return super(PPO, self).learn(
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=log_interval,
            tb_log_name=tb_log_name,
            reset_num_timesteps=reset_num_timesteps,
            env_cfg=env_cfg,
        )
