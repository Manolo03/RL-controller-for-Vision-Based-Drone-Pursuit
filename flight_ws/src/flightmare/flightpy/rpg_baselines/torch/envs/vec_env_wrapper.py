import os
import pickle
import time
from typing import Any, List, Type

import gym
import matplotlib.pyplot as plt
import numpy as np
import torch
from gym import spaces
from numpy import inf
# from render_utils.habitat_utils import HabitatSimulator
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.common.vec_env.base_vec_env import VecEnv, VecEnvIndices


class FlightEnvVec(VecEnv):
    def __init__(self, impl, n_stack=1, n_skip=0):

        self.wrapper = impl

        self.n_stack = n_stack
        self.n_skip = n_skip
        self.skip_counter = 0

        self.act_dim = self.wrapper.getActDim()
        self.obs_dim_single = self.wrapper.getObsDim()
        self.obs_dim = self.wrapper.getObsDim() * self.n_stack
        self.rew_dim = self.wrapper.getRewDim()

        self._observation_space = spaces.Box(
            np.ones(self.obs_dim) * -np.Inf,
            np.ones(self.obs_dim) * np.Inf,
            dtype=np.float64,
        )
        self._action_space = spaces.Box(
            low=np.ones(self.act_dim) * -1.0,
            high=np.ones(self.act_dim) * 1.0,
            dtype=np.float64,
        )
        self._observation = np.zeros(
            [self.num_envs, self.obs_dim], dtype=np.float64)
        self._reward_components = np.zeros(
            [self.num_envs, self.rew_dim], dtype=np.float64
        )
        self._done = np.zeros(self.num_envs, dtype=bool)
        self._extra_info_names = self.wrapper.getExtraInfoNames()
        self.reward_names = self.wrapper.getRewardNames()
        self._extra_info = np.zeros(
            [self.num_envs, len(self._extra_info_names)], dtype=np.float64
        )

        self.rewards = [[] for _ in range(self.num_envs)]
        self.sum_reward_components = np.zeros(
            [self.num_envs, self.rew_dim - 1], dtype=np.float64
        )

        self._quadstate = np.zeros([self.num_envs, 45], dtype=np.float64)
        self._actorstate = np.zeros([self.num_envs, 45], dtype=np.float64)
        self._quadact = np.zeros([self.num_envs, 4], dtype=np.float64)
        self._flightmodes = np.zeros([self.num_envs, 1], dtype=np.float64)
        self._imu = np.zeros([self.num_envs, 6], dtype=np.float64)
        self.sim = None
        self.agents = None

        #  state normalization
        self.obs_rms = RunningMeanStd(shape=(self.num_envs, self.obs_dim))
        self.obs_rms_new = RunningMeanStd(shape=(self.num_envs, self.obs_dim))

        self.max_episode_steps = 1000

    def create_sim(self, sim_config, scene_config, track):
        """
        Create a simulator in habitat sim.

        Args:
            sim_config: simulator configuration
            scene_config: scene configuration
            track: track name
        """
        #  self.scene_dict = scene_config
        self.simulator = HabitatSimulator(
            scene_dict=scene_config,
            sim_config=sim_config,
            track=track)
        self.simulator.init_simulator_list()

    def seed(self, seed=0):
        self.wrapper.setSeed(seed)

    def update_rms(self):
        self.obs_rms = self.obs_rms_new

    def _stack_observations(self, next_observation):
        if self.skip_counter % (self.n_skip+1) == 0:
            self._observation = np.roll(
                self._observation, shift=-self.obs_dim_single, axis=1)
            self._observation[:, -self.obs_dim_single:] = next_observation
            self.skip_counter = 0

        # # testing if channel stacking learns for same img stacked 4 times, TODO remove later
        # for i in range(1, self.n_stack):
        #     self._observation[:, -self.obs_dim_single * i -
        #                       self.obs_dim_single: -self.obs_dim_single * i] = next_observation

        self.skip_counter +=1

    def step(self, action):
        """
        Step the simulator with the given action.

        Args:
            action (np.ndarray): action to be taken

        Returns:
            obs (np.ndarray): observation
            reward (np.ndarray): reward
            done (np.ndarray): done
            info (np.ndarray): info
        """
        if action.ndim <= 1:
            action = action.reshape((-1, self.act_dim))

        next_observation = np.zeros(
            [self.num_envs, self.obs_dim_single], dtype=float)

        self.wrapper.step(
            action,
            next_observation,
            self._reward_components,
            self._done,
            self._extra_info,
        )

        self._stack_observations(next_observation)

        # update the mean and variance of the Running Mean STD
        self.obs_rms_new.update(self._observation)  # TODO uncomment later
        obs = self.normalize_obs(self._observation)  # TODO uncomment later
        # obs = self._observation

        if len(self._extra_info_names) != 0:
            info = [{"extra_info":
                     {self._extra_info_names[j]: self._extra_info[i, j]
                      for j in range(0, len(self._extra_info_names))}}
                    for i in range(self.num_envs)]
        else:
            info = [{} for _ in range(self.num_envs)]

        for i in range(self.num_envs):
            self.rewards[i].append(self._reward_components[i, -1])
            for j in range(self.rew_dim - 1):
                self.sum_reward_components[i, j] += \
                    self._reward_components[i, j]

            if self._done[i]:
                eprew = sum(self.rewards[i])
                eplen = len(self.rewards[i])
                epinfo = {"r": eprew, "l": eplen}

                for j in range(self.rew_dim - 1):
                    epinfo[self.reward_names[j]] = \
                        self.sum_reward_components[i, j]
                    self.sum_reward_components[i, j] = 0.0

                info[i]["episode"] = epinfo
                self.rewards[i].clear()

        if self.num_envs == 1:
            obs = obs[0]
        return (
            obs,
            self._reward_components[:, -1].copy(),
            self._done.copy(),
            info.copy(),
        )

    def reset(self, random_mode=True, init_pos_offset=None):
        """
        Reset the simulator.

        Args:
            random_mode (bool): whether to reset in random mode
            init_pos_offset (np.ndarray): initial position offset
        """
        self._reward_components = np.zeros(
            [self.num_envs, self.rew_dim], dtype=np.float64
        )
        self.obs_dim = self.wrapper.getObsDim() * self.n_stack

        if init_pos_offset is None:
            init_pos_offset = np.zeros((self.num_envs, 3))
        else:
            init_pos_offset = np.asarray(init_pos_offset, dtype=np.float64)
            init_pos_offset = np.ascontiguousarray(init_pos_offset)

        if init_pos_offset is None:
            self.wrapper.setTestMode(random_mode)

        next_observation = np.zeros(
            [self.num_envs, self.obs_dim_single], dtype=float)
        self.wrapper.reset(next_observation)

        # initialize with same values when stacking observations
        for _ in range(self.n_stack):
            self._stack_observations(next_observation)

        # normalize the observation
        self.obs_rms_new.update(self._observation)  # TODO uncomment later
        obs = self.normalize_obs(self._observation)  # TODO uncomment later
        # obs = self._observation
        return obs

    def update_test_mode(self):
        self.wrapper.setTestMode()

    def set_quad_state(self, quad_state):
        self.wrapper.setQuadState(quad_state)

    def get_all_rewards(self):
        return self._reward_components.copy()

    def get_quad_imu(self, device, clean_imu=False):
        """
        Get the IMU data of the quadrotor.

        Args:
            device (torch.device): device to store the IMU data
            clean_imu (bool): whether to get the clean IMU data
        """
        if clean_imu:
            imu = self.get_quad_clean_imu()
        else:
            self.wrapper.getQuadIMU(self._imu)
            imu = self._imu.copy()
            imu[imu == inf] = 0
            imu[imu == -inf] = 0
        imu = torch.from_numpy(imu).to(device)

        return imu

    def get_quad_clean_imu(self):
        """
        Get the clean IMU data of the quadrotor.
        """
        self.wrapper.getQuadState(self._quadstate)
        state_w = np.array(self._quadstate[:, 10:13].copy(), dtype=np.float64)
        state_a = np.array(self._quadstate[:, 13:16].copy(), dtype=np.float64)
        imu_clean = np.concatenate((state_a, state_w), axis=1)
        return imu_clean

    def get_obs(self):
        next_observation = np.zeros(
            [self.num_envs, self.obs_dim_single], dtype=float)
        self.wrapper.getObs(next_observation)
        self._stack_observations(next_observation)
        return self.normalize_obs(self._observation)

    def normalize_hist_obs(self,
                           obs: np.ndarray,
                           obs_rms: RunningMeanStd) -> np.ndarray:
        """
        Helper to normalize observation.
        :param obs:
        :param obs_rms: associated statistics
        :return: normalized observation
        """
        return (obs - obs_rms.mean[:, self.wrapper.getObsDim():]) / np.sqrt(
            obs_rms.var[:, self.wrapper.getObsDim():] + 1e-8)

    def set_scene(self, scene):
        self.scene = scene

    def reset_and_update_info(self):
        return self.reset(), self._update_epi_info()

    def get_obs_norm(self):
        return self.obs_rms.mean, self.obs_rms.var

    def get_image(self, random=False, p=None):
        """
        Get images from the simulation environment.

        Args:
            random: whether to randomly select an environment
            p: probability distribution of selecting an environment
        """
        #  self.update_habitat_state()
        self.simulator.update_habitat_state(self.get_quad_state())
        #  num_envs_list = [self.scene_dict[scene]
        #  for scene in self.scene_dict.keys()]
        if p is None or not random:
            index = 0 if not random else \
                np.random.randint(self.simulator.get_num_envs())
        else:
            index = 0 if not random else \
                np.random.choice(np.arange(self.simulator.get_num_envs()), p=p)
        obs = self.simulator.render_image(
        )[index][0]['fisheye_sensor'][..., :3]
        return obs

    def get_all_images(self):
        """
        Get all images from the simulation environment.
        """
        self.simulator.update_habitat_state(self.get_quad_state())
        obs = self.simulator.render_image(
        )[:][0]['fisheye_sensor'][..., :3]
        return obs

    def get_embedding(self,
                      use_corner=False,
                      device=None,
                      vision_encoder=None,
                      transform=None,
                      noise=False,
                      blank_image=False,
                      inspect_img=False):
        """
        Get images embedding from the simulation environment.

        Args:
            vision_encoder: vision encoder model to output embedding.
            transform: torchvision transform to apply to the image.
            noise: whether to add noise to the image embedding.
            blank_image: whether to/ren only use imu data.
            inspect_img: whether to show the image in matplotlib.
        """
        if use_corner:
            return self.get_gate_corners_in_view(device, normalized=True)

        vision_encoder.eval()
        #  num_envs_list = [self.scene_dict[scene]
        #  for scene in self.scene_dict.keys()]
        if not blank_image:
            self.simulator.update_habitat_state(self.get_quad_state())
            obs_list = self.simulator.render_image()
            img = transform(obs_list)
        else:
            return torch.zeros((self.num_envs, 256), dtype=torch.float32)
        if inspect_img:
            time_string = time.strftime("%Y%m%d-%H%M%S")
            plt.imshow(img[40].permute(1, 2, 0).cpu().numpy())
            plt.savefig(f"/home/jixing/Desktop/test/img_{time_string}.png")

        # vision encoder forward passing
        with torch.no_grad():
            embedding = vision_encoder(img).detach()
            embedding /= torch.norm(embedding, dim=1, keepdim=True).float()
            if noise:
                embedding += torch.randn_like(embedding) * 0.005
                embedding /= torch.norm(embedding, dim=1, keepdim=True).float()
        return embedding

    def _normalize_obs(self,
                       obs: np.ndarray,
                       obs_rms: RunningMeanStd) -> np.ndarray:
        """
        Helper to normalize observation.
        :param obs:
        :param obs_rms: associated statistics
        :return: normalized observation
        """
        return (obs - obs_rms.mean) / np.sqrt(obs_rms.var + 1e-8)

    def _unnormalize_obs(self,
                         obs: np.ndarray,

                         obs_rms: RunningMeanStd) -> np.ndarray:
        """
        Helper to unnormalize observation.
        :param obs:
        :param obs_rms: associated statistics
        :return: unnormalized observation
        """
        return (obs * np.sqrt(obs_rms.var + 1e-8)) + obs_rms.mean

    def unnormalize_obs(self, obs):
        return self._unnormalize_obs(obs, self.obs_rms).astype(np.float64)

    def normalize_obs(self, obs: np.ndarray) -> np.ndarray:
        """
        Normalize observations using VecNormalize's observations statistics.
        Calling this method does not update statistics.
        """
        # Avoid modifying by reference the original object
        # obs_ = deepcopy(obs)
        obs_ = self._normalize_obs(obs, self.obs_rms).astype(np.float64)
        return obs_

    def get_quad_state(self):
        self.wrapper.getQuadState(self._quadstate)
        return self._quadstate.astype(np.float64)

    def get_actor_state(self):
        self.wrapper.getActorState(self._actorstate)
        return self._actorstate.astype(np.float64)

    def get_flight_modes(self):
        self.wrapper.getFlightmode(self._flightmodes)
        return self._flightmodes.copy()

    def get_quad_act(self):
        self.wrapper.getQuadAct(self._quadact)
        return self._quadact

    def get_gate_corners(self, n_gate):
        gatecorners = np.zeros([self.num_envs, 24 * n_gate], dtype=np.float64)
        self.wrapper.getGateCorners(gatecorners, n_gate)
        return gatecorners

    def get_gate_corners_in_view(self,
                                 device,
                                 sorted=True,
                                 normalized=True,
                                 img_height=720,
                                 img_width=1280,
                                 n_gate=7,
                                 n_keep_gates=3):
        """
        Get the corners of the gates in the image plane.

        Args:
            device: torch device
            normalized: whether to normalize the coordinates to [-1, 1]
            n_gate: number of gates
        """

        corners_in_view = np.zeros(
            [self.num_envs, n_gate * 8], dtype=np.float64)
        corners_visible = np.zeros(
            [self.num_envs, n_gate * 4], dtype=np.float64)
        self.wrapper.getGateCornersInView(corners_in_view, corners_visible)
        corners_in_view = corners_in_view.reshape(
            (self.num_envs, n_gate, 4, 2))

        if normalized:
            corners_in_view[:, :, :, 0] = 2 * \
                (corners_in_view[:, :, :, 0] - img_width / 2) / img_width
            corners_in_view[:, :, :, 1] = 2 * \
                (corners_in_view[:, :, :, 1] - img_height / 2) / img_height
            corners_in_view = np.maximum(np.minimum(corners_in_view, 1), -1)
        else:
            corners_in_view[:, :, :, 0] = np.clip(
                corners_in_view[:, :, :, 0], 0, img_width)
            corners_in_view[:, :, :, 1] = np.clip(
                corners_in_view[:, :, :, 1], 0, img_height)
            corners_in_view = np.array(corners_in_view).astype(int)

        if sorted:
            sorted_corners = np.zeros((self.num_envs, n_gate * 4, 2))
            for i in range(self.num_envs):
                corners = list(corners_in_view[i].reshape(-1, 2))
                corners.sort(key=lambda x: (x[0], x[1]), reverse=True)
                sorted_corners[i] = np.array(corners).reshape(-1, 2)
            corners_in_view = sorted_corners

        corners_in_view = corners_in_view[:, :n_keep_gates*4, :]

        if device is not None:
            corners_in_view = np.reshape(
                corners_in_view, (self.num_envs, n_keep_gates * 8))
            corners_in_view = torch.from_numpy(
                corners_in_view).float().to(device)

        return corners_in_view

    def get_extra_info(self):
        return self._extra_info

    def _update_epi_info(self):
        info = [{} for _ in range(self.num_envs)]
        for i in range(self.num_envs):
            eprew = sum(self.rewards[i])
            eplen = len(self.rewards[i])
            epinfo = {"r": eprew, "l": eplen}
            for j in range(self.rew_dim - 1):
                epinfo[self.reward_names[j]] = self.sum_reward_components[i, j]
                self.sum_reward_components[i, j] = 0.0
            info[i]["episode"] = epinfo
            self.rewards[i].clear()
        return info

    def close(self):
        self.wrapper.close()

    def curriculum_update(self):
        self.wrapper.curriculumUpdate()

    def env_method(
            self,
            method_name: str,
            *method_args,
            indices: VecEnvIndices = None,
            **method_kwargs
    ) -> List[Any]:
        """Call instance methods of vectorized environments."""
        target_envs = self._get_target_envs(indices)
        return [
            getattr(env_i, method_name)(*method_args, **method_kwargs)
            for env_i in target_envs
        ]

    def env_is_wrapped(
            self, wrapper_class: Type[gym.Wrapper],
            indices: VecEnvIndices = None
    ) -> List[bool]:
        """Check if worker environments are wrapped with a given wrapper"""
        target_envs = self._get_target_envs(indices)
        # Import here to avoid a circular import
        from stable_baselines3.common import env_util

        return [env_util.is_wrapped(env_i, wrapper_class)
                for env_i in target_envs]

    def _get_target_envs(self, indices: VecEnvIndices) -> List[gym.Env]:
        indices = self._get_indices(indices)
        return [self.envs[i] for i in indices]

    @property
    def num_envs(self):
        return self.wrapper.getNumOfEnvs()

    @property
    def observation_space(self):
        return self._observation_space

    @property
    def action_space(self):
        return self._action_space

    @property
    def extra_info_names(self):
        return self._extra_info_names

    def start_recording_video(self, file_name):
        raise RuntimeError("This method is not implemented")

    def stop_recording_video(self):
        raise RuntimeError("This method is not implemented")

    def curriculum_callback(self):
        self.wrapper.curriculumUpdate()

    def step_async(self):
        raise RuntimeError("This method is not implemented")

    def step_wait(self):
        raise RuntimeError("This method is not implemented")

    def get_attr(self, attr_name, indices=None):
        """
        Return attribute from vectorized environment.
        :param attr_name: (str) The name of the attribute whose value to return
        :param indices: (list,int) Indices of envs to get attribute from
        :return: (list) List of values of 'attr_name' in all environments
        """
        raise RuntimeError("This method is not implemented")

    def set_attr(self, attr_name, value, indices=None):
        """
        Set attribute inside vectorized environments.
        :param attr_name: (str) The name of attribute to assign new value
        :param value: (obj) Value to assign to `attr_name`
        :param indices: (list,int) Indices of envs to assign value
        :return: (NoneType)
        """
        raise RuntimeError("This method is not implemented")

    @staticmethod
    def load(load_path: str, venv: VecEnv) -> "VecNormalize":
        """
        Loads a saved VecNormalize object.

        :param load_path: the path to load from.
        :param venv: the VecEnv to wrap.
        :return:
        """
        with open(load_path, "rb") as file_handler:
            vec_normalize = pickle.load(file_handler)
        vec_normalize.set_venv(venv)
        return vec_normalize

    def save(self, save_path: str) -> None:
        """
        Save current VecNormalize object with
        all running statistics and settings (e.g. clip_obs)

        :param save_path: The path to save to
        """
        with open(save_path, "wb") as file_handler:
            pickle.dump(self, file_handler)

    def save_rms(self, save_dir, n_iter) -> None:
        if not os.path.exists(save_dir):
            os.mkdir(save_dir)
        data_path = save_dir + "/iter_{0:05d}".format(n_iter)
        np.savez(
            data_path,
            mean=np.asarray(self.obs_rms.mean),
            var=np.asarray(self.obs_rms.var),
        )

    def load_rms(self, data_dir) -> None:
        self.mean, self.var = None, None
        np_file = np.load(data_dir)
        self.mean = np_file["mean"]
        self.var = np_file["var"]
        self.obs_rms.mean = np.mean(self.mean, axis=0)
        self.obs_rms.var = np.mean(self.var, axis=0)
