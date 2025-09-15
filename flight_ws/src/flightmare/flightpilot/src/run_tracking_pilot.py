#!/usr/bin/env python3
import datetime
import os
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import rospy
import torch
from agiros_msgs.msg import Command, QuadState
from stable_baselines3.ppo.policies import MlpPolicy
from rpg_baselines.torch.policy.mlp_policy import RPGMlpPolicy

from ruamel.yaml import YAML
from stable_baselines3.common.utils import get_device
from std_msgs.msg import Bool, String
from detection_msgs.msg import BoundingBoxes, BoundingBox
from scipy.spatial.transform import Rotation as R

import matplotlib.pyplot as plt
import matplotlib.patches as patches

import time


class TrackingPilotMLP:
    PERSISTENT_OBS_DIM = 8
    # PERSISTENT_OBS_DIM = 7 # for state tracking task
    OBSERVATION_BUFFER_LENGTH = 2
    AVERAGING_ENABLED = True

    def __init__(self, policy, quad_config, env_config, camera_config, mean_obs, var_obs):
        self.policy = policy
        self.quad_config = quad_config
        self.env_config = env_config
        self.camera_config = camera_config
        self.mean_obs = mean_obs
        self.var_obs = var_obs

        self._init_var()
        self._init_quad()
        self._init_ros()

    def _init_var(self):
        self.device=torch.device("cpu")
        self.start_rl_policy = False

        self.cmd_id = 0

        self.observation_buffer = deque(maxlen=TrackingPilotMLP.OBSERVATION_BUFFER_LENGTH)
        for _ in range(TrackingPilotMLP.OBSERVATION_BUFFER_LENGTH):
            self.observation_buffer.append(np.zeros(TrackingPilotMLP.PERSISTENT_OBS_DIM))

        self.state_obs = np.zeros(
            15,
        )
        self.cmd = np.zeros(4)
        self.prev_cmd = np.zeros(4)
        self.bb_hist = np.zeros((8, 4))

        self.p_actor = np.zeros(3)  # x, y, z actor drone position
        self.cam_p = np.zeros(3)    # camera position in world
        self.R_CW = np.eye(3)   # world→camera rotation
        # r_BC is defined in degrees in the env_config (under rgb_camera)
        r_BC_deg = self.env_config["rgb_camera"].get("r_BC", [0.0, 90.0, 0.0])
        self.R_BC = self.eulerZYX_to_R(np.radians(r_BC_deg))  # body→camera

    def _init_quad(self):
        self.quad_mass = self.quad_config["mass"]
        omega_max = self.quad_config["omega_max"]
        thrust_max = self.quad_config["thrust_max"]

        print("---------------------------------------")
        print(f"Quadrotor configuration:")
        print("Mass: ", self.quad_mass)
        print("Omega max: ", omega_max)
        print("Thrust max: ", thrust_max)
        print("---------------------------------------")

        self.act_mean_ = np.array([(thrust_max * 4 / self.quad_mass) / 2, 0.0, 0.0, 0.0])
        self.act_std_ = np.array(
            [(thrust_max * 4 / self.quad_mass) / 2, omega_max[0], omega_max[1], omega_max[2]]
        )

    def _init_ros(self):
        # Agilib State Subscriber
        self.odm_sub_ = rospy.Subscriber(
            "agiros_pilot/state", QuadState, self.state_callback, queue_size=1
        )
        # Drone Detection Subscriber
        # self.det_sub_ = rospy.Subscriber(
        #     "/drone_detector/detections", BoundingBoxes, self.detection_callback, queue_size=1
        # )
        self.actor_state_sub_ = rospy.Subscriber(
            "/actor_7/agiros_pilot/state", QuadState, self.actor_callback_bbox, queue_size=1 # offboard instead of actor_7 with real drone
        )

        # Start Signal Subscriber
        self.start_sub_ = rospy.Subscriber("start_policy", Bool, self.start_callback, queue_size=1)

        # Command Publisher
        self.cmd_pub_ = rospy.Publisher(
            "agiros_pilot/feedthrough_command",
            Command,
            queue_size=1,
            tcp_nodelay=True,
        )

        # Plot trigger subscriber
        self.plot_sub_ = rospy.Subscriber(
            "plot_state", Bool, self.plot_callback, queue_size=1
        )

    def start_callback(self, start):
        self.start_rl_policy = start.data
        if self.start_rl_policy:
            print("Starting RL Policy")

    def state_callback(self, data):
        position = np.array([data.pose.position.x, data.pose.position.y, data.pose.position.z])
        attitude = np.array(
            [
                data.pose.orientation.x,
                data.pose.orientation.y,
                data.pose.orientation.z,
                data.pose.orientation.w,
            ]
        )
        velocity = np.array(
            [data.velocity.linear.x, data.velocity.linear.y, data.velocity.linear.z]
        )
        omega = np.array(
            [data.velocity.angular.x, data.velocity.angular.y, data.velocity.angular.z]
        )

        R_WB = R.from_quat(attitude).as_matrix()
        self.cam_p = position
        R_WC = R_WB @ self.R_BC     # body→world * body→camera
        self.R_CW = R_WC.T      # store world→camera

        rotation_matrix = R.from_quat(attitude).as_matrix().reshape((9,), order="F")[:6]
        self.state_obs = np.concatenate((position, rotation_matrix, velocity, omega))

    def actor_callback_bbox(self, data):
        # Actor (target drone) state
        actor_p = np.array([data.pose.position.x,
                            data.pose.position.y,
                            data.pose.position.z])
        actor_q = np.array([data.pose.orientation.x,
                            data.pose.orientation.y,
                            data.pose.orientation.z,
                            data.pose.orientation.w])
        actor_R = R.from_quat(actor_q).as_matrix()

        self.p_actor = actor_p

        # Compute actor bounding box in image
        xi, alpha, fx, fy, cx, cy = self.camera_config["cam0"]["intrinsics"]
        W, H = self.camera_config["cam0"]["resolution"]

        bbox = self.compute_actor_bbox(actor_p, actor_R,
                                       self.cam_p, self.R_CW,
                                       [xi, alpha, fx, fy, cx, cy], W, H)

        self.last_bbox = bbox

        bbox_norm = self.normalize_bbox(bbox, W, H)

        # Save as observation input (instead of raw actor pos)
        self.prev_cmd = self.cmd
        all_concat = np.vstack((np.concatenate([self.prev_cmd, bbox_norm]), *(o for o in reversed(self.observation_buffer))))
        average_obs = np.average(all_concat, axis=0)
        #breakpoint()
        obs_vec = np.concatenate([
            self.state_obs,
            self.prev_cmd,
            bbox_norm,   # <- instead of self.p_actor
            *(o for o in reversed(self.observation_buffer)),
            average_obs
        ])[np.newaxis, :]
        self.observation_buffer.append(np.concatenate([self.prev_cmd, bbox_norm]))

        # Normalize obs
        obs = (obs_vec - self.mean_obs) / np.sqrt(self.var_obs + 1e-8)

        with torch.no_grad():
            obs = torch.as_tensor(obs).to(self.device)
            action = self.policy.forward(obs)
            self.cmd = (action * self.act_std_ + self.act_mean_)[0, :]

        if self.start_rl_policy:
            cmd_msg = Command()
            cmd_msg.header.stamp = rospy.Time.now()
            cmd_msg.header.seq = self.cmd_id
            cmd_msg.is_single_rotor_thrust = False
            cmd_msg.collective_thrust = self.cmd[0]
            cmd_msg.bodyrates.x = self.cmd[1]
            cmd_msg.bodyrates.y = self.cmd[2]
            cmd_msg.bodyrates.z = self.cmd[3]
            self.cmd_pub_.publish(cmd_msg)
            self.cmd_id += 1

    def actor_callback(self, data):
        self.p_actor = np.array([
            data.pose.position.x,
            data.pose.position.y,
            data.pose.position.z
        ])
    # def detection_callback(self, msg):
    #     """
    #     Callback function for the detection subscriber. This function is called
    #     whenever a new detection is received. Upon each received detection a command is published.
    #     """

    #     if len(msg.bounding_boxes) == 0:
    #         bbox = BoundingBox()
    #         bbox.xmin = 0
    #         bbox.ymin = 0
    #         bbox.xmax = 0
    #         bbox.ymax = 0
    #     else:
    #         bbox = msg.bounding_boxes[0]

    #     bounding_box = np.array(
    #         [
    #             bbox.xmin / 1280,
    #             bbox.xmax / 1280,
    #             bbox.ymin / 720,
    #             bbox.ymax / 720,
    #         ]
    #     ) * 2 - 1
    #     bounding_box = np.array([
    #         bounding_box[0],
    #         bounding_box[2],
    #         bounding_box[1]-bounding_box[0],
    #         bounding_box[3]-bounding_box[2],
    #     ])

        self.prev_cmd = self.cmd
        # self.bb_hist[1:, :] = self.bb_hist[:-1, :]
        # self.bb_hist[0, :] = bounding_box

        #obs = np.concatenate([self.state_obs,self.prev_cmd])[np.newaxis, :]
        toSaveObs = (self.prev_cmd, self.p_actor)
        aveg_obs = np.average(np.vstack([*toSaveObs, *(o for o in reversed(self.observation_buffer))]), axis=1)

        obs = np.concatenate([self.state_obs, *toSaveObs, *(o for o in reversed(self.observation_buffer))])[np.newaxis, :]
        self.observation_buffer.append(np.concatenate([*toSaveObs]))

        #for detect task :
        #    obs = np.concatenate([self.state_obs, self.prev_cmd, self.bb_hist.flatten()])[np.newaxis, :]
        obs = (obs - self.mean_obs) / np.sqrt(self.var_obs + 1e-8)

        with torch.no_grad():
            obs = torch.as_tensor(obs).to(self.device)
            action = self.policy.forward(obs)
            self.cmd = (action * self.act_std_ + self.act_mean_)[0, :]

        # print(self.cmd)

        if self.start_rl_policy and obs is not None:
            # publish the command before running the policy
            cmd_msg = Command()
            cmd_msg.header.stamp = rospy.Time.now()
            cmd_msg.header.seq = self.cmd_id
            cmd_msg.is_single_rotor_thrust = False

            cmd_msg.collective_thrust = self.cmd[0]
            cmd_msg.bodyrates.x = self.cmd[1]
            cmd_msg.bodyrates.y = self.cmd[2]
            cmd_msg.bodyrates.z = self.cmd[3]
            self.cmd_pub_.publish(cmd_msg)
            self.cmd_id += 1

    def plot_callback(self, msg):
        if not msg.data:
            return  # Only plot on "True"

        # --- Grab current state ---
        cam_pos = self.cam_p
        look_dir = self.R_CW.T @ np.array([0,0,1])   # camera optical axis in world
        look_dir /= np.linalg.norm(look_dir)
        act_pos = self.p_actor

        # If bbox known
        if hasattr(self, "last_bbox") and self.last_bbox is not None:
            xmin, ymin, xmax, ymax = self.last_bbox
        else:
            xmin=ymin=xmax=ymax=0

        # --- Build FOV cone ---
        cone_length = 3.0
        cone_angle = np.radians(30)
        theta = np.linspace(0, 2*np.pi, 50)
        h = np.linspace(0, cone_length, 20)
        theta, h = np.meshgrid(theta, h)
        r = h * np.tan(cone_angle)
        x = r * np.cos(theta)
        y = r * np.sin(theta)
        z = h

        def look_at_rotation(forward, up_hint=np.array([0,0,1])):
            f = forward / np.linalg.norm(forward)
            u = up_hint / np.linalg.norm(up_hint)
            if abs(np.dot(f,u)) > 0.999:
                u = np.array([0,1,0])
            r = np.cross(u,f); r /= np.linalg.norm(r)
            u2 = np.cross(f,r)
            return np.column_stack((r,u2,f))

        R = look_at_rotation(look_dir)
        pts = np.vstack((x.ravel(), y.ravel(), z.ravel()))
        rotated = R @ pts
        x_rot = rotated[0].reshape(x.shape) + cam_pos[0]
        y_rot = rotated[1].reshape(y.shape) + cam_pos[1]
        z_rot = rotated[2].reshape(z.shape) + cam_pos[2]

        # --- Plot ---
        fig = plt.figure(figsize=(12,6))
        ax = fig.add_subplot(121, projection="3d")
        ax.scatter(*cam_pos, c="blue", s=80, label="Camera Drone")
        ax.scatter(*act_pos, c="red", s=80, label="Actor Drone")
        ax.quiver(*cam_pos, *look_dir, length=cone_length, color="blue")
        ax.plot_surface(x_rot, y_rot, z_rot, color="cyan", alpha=0.2)
        ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
        ax.set_box_aspect([1,1,1])
        ax.set_title("3D World View")
        ax.legend()

        ax2 = fig.add_subplot(122)
        IMG_W, IMG_H = self.camera_config["cam0"]["resolution"]
        ax2.set_xlim([0, IMG_W])
        ax2.set_ylim([0, IMG_H])
        rect = patches.Rectangle((xmin, ymin), xmax-xmin, ymax-ymin,
                                 linewidth=2, edgecolor="r", facecolor="none")
        ax2.add_patch(rect)
        ax2.set_title("Image Plane with Actor Bounding Box")
        ax2.set_xlabel("u [px]"); ax2.set_ylabel("v [px]")

        plt.tight_layout()
        plt.savefig(f"/home/ubuntu/workspace/flight_ws/plot/plot_{self.cmd_id:05d}.png")
        plt.close(fig)

    def save_data(
        self,
    ):
        if self._rollout_dir is not None:
            print("Saving rollout...")
            os.makedirs(self._rollout_dir, exist_ok=True)
            datestr = f"{datetime.datetime.now():%Y%m%d_%H%M%S}"
            self.df_test_traj.to_csv(self._rollout_dir + f"/{datestr}_test_traj.csv")
            with open(self._rollout_dir + f"/{datestr}_config.yaml", "w") as outfile:
                YAML().dump(self.env_config, outfile)

        print("Data saved")

    @staticmethod
    def eulerZYX_to_R(rpy):
        """Roll-Pitch-Yaw (ZYX order) → rotation matrix."""
        r, p, y = rpy
        cr, sr = np.cos(r), np.sin(r)
        cp, sp = np.cos(p), np.sin(p)
        cy, sy = np.cos(y), np.sin(y)

        R = np.array([
            [cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
            [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
            [-sp,   cp*sr,             cp*cr]
        ])
        return R

    def project_double_sphere(self, Pc, xi, alpha, fx, fy, cx, cy):
        """Project 3D point in camera frame Pc=(X,Y,Z) → pixel coords using DS model."""
        X, Y, Z = Pc
        if not np.isfinite(X) or not np.isfinite(Y) or not np.isfinite(Z):
            return None
        r2 = X*X + Y*Y
        d1 = np.sqrt(r2 + Z*Z)
        zxi = xi * d1 + Z
        d2 = np.sqrt(r2 + zxi*zxi)
        denom = alpha * d2 + (1.0 - alpha) * zxi
        if not np.isfinite(denom) or abs(denom) <= 1e-12:
            return None
        mx, my = X / denom, Y / denom
        u = fx * mx + cx
        v = fy * my + cy
        if not np.isfinite(u) or not np.isfinite(v):
            return None
        return np.array([u, v])

    def actor_cuboid_body(self):
        """Corners of the actor drone cuboid in body frame."""
        diag, h = 0.26, 0.08
        side = diag / np.sqrt(2.0)
        a, hz = 0.5 * side, 0.5 * h
        return np.array([
            [+a, +a, +hz], [+a, -a, +hz], [-a, -a, +hz], [-a, +a, +hz],
            [+a, +a, -hz], [+a, -a, -hz], [-a, -a, -hz], [-a, +a, -hz]
        ])

    def compute_actor_bbox(self, actor_p, actor_R, cam_p, R_CW, intrinsics, W, H):
        """
        Compute bounding box of actor drone.
        actor_p: (3,) actor position in world
        actor_R: (3,3) actor orientation (body→world)
        cam_p:   (3,) camera position in world
        R_CW:    (3,3) world→camera rotation
        intrinsics: [xi, alpha, fx, fy, cx, cy]
        W,H: image width,height
        Returns: (xmin,ymin,xmax,ymax) or None if invalid
        """
        xi, alpha, fx, fy, cx, cy = intrinsics
        corners_B = self.actor_cuboid_body()
        # Transform into world
        corners_W = (actor_R @ corners_B.T).T + actor_p
        # Transform into camera
        Pc = (R_CW @ (corners_W - cam_p).T).T

        xs, ys = [], []
        for p in Pc:
            uv = self.project_double_sphere(p, xi, alpha, fx, fy, cx, cy)
            if uv is None or p[2] <= 0:  # reject behind camera
                continue
            xs.append(uv[0]); ys.append(uv[1])
        if len(xs) == 0:
            return None
        xmin, xmax = np.clip([min(xs), max(xs)], 0, W-1)
        ymin, ymax = np.clip([min(ys), max(ys)], 0, H-1)
        if xmax <= xmin or ymax <= ymin:
            return None
        return np.array([xmin, ymin, xmax, ymax])

    def normalize_bbox(self, bbox, W, H):
        """Normalize bbox to [0,1], format [xmin,ymin,xmax,ymax]."""
        if bbox is None:
            return np.zeros(4)
        xmin,ymin,xmax,ymax = bbox
        return np.array([xmin/W, ymin/H, xmax/W, ymax/H])


def main():
    rospy.init_node("flightpilot", anonymous=True)
    torch.set_num_threads(1)

    iter_num = rospy.get_param("~iter_num")
    policy_dir = rospy.get_param("~policy_dir")
    camera_config = rospy.get_param("~camera_config")

    # check if the directory exists
    if not os.path.exists(policy_dir):
        raise FileNotFoundError("Policy directory %s does not exist" % policy_dir)

    if not os.path.exists(camera_config):
        raise FileNotFoundError("Camera config file %s does not exist" % camera_config)

    # set up directories
    quad_cfg_file = os.path.join(policy_dir, "quad_config.yaml")
    weight_file = os.path.join(policy_dir, "Policy/iter_{0:05d}.pth".format(iter_num))
    rms_file = os.path.join(policy_dir, "RMS/iter_{0:05d}.npz".format(iter_num))
    cfg_file = os.path.join(policy_dir, "config_tracking.yaml")

    tmp = np.load(rms_file)
    mean_obs = tmp["mean"]
    var_obs = tmp["var"]

    # environment configurations
    env_cfg = YAML().load(open(cfg_file, "r"))
    quad_cfg = YAML().load(open(quad_cfg_file, "r"))
    camera_cfg = YAML().load(open(camera_config, "r"))

    # --- with pytorch JIT compilation
    device = get_device("cpu")
    saved_variables = torch.load(weight_file, map_location=device)

    # create policy
    policy = RPGMlpPolicy(saved_variables["data"], device)
    policy.load_weights(saved_variables["state_dict"], strict=True)
    policy.to(device)
    policy.eval()

    # policy just in time compliation
    #  dummy_inputs = torch.rand(1, 51, device=device)
    #  policy = torch.jit.trace(policy, dummy_inputs)

    # rollout_dir
    rollout_dir = os.path.join(policy_dir, "rollout/")
    os.makedirs(rollout_dir, exist_ok=True)

    # create the tracking pilot
    pilot = TrackingPilotMLP(policy, quad_cfg, env_cfg, camera_cfg, mean_obs, var_obs)

    # -- ros spin
    rospy.spin()


if __name__ == "__main__":
    main()
