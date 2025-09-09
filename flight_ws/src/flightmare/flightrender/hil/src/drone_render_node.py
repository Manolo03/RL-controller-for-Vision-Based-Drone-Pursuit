#!/usr/bin/env python3

import cv2
import os
import time
import torch
from pathlib import Path

import numpy as np
import rospy
import quaternion
from cv_bridge import CvBridge
from ruamel.yaml import YAML

from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import Image, CompressedImage
from std_msgs.msg import Bool, Int16
from agiros_msgs.msg import QuadState

from render_utils.habitat_utils import HabitatSimulator
from render_utils.image_augmentation import ImageAugmentation
from flightrender.msg import DroneRenderRequest, DroneRenderImage

# Must be very late, otherwise it will cause error
import magnum


class DroneRenderNode:
    def __init__(self):
        # set up simulator
        self.set_up_sim()
        self.q_habitat_world = quaternion.quaternion(0.5**0.5, -(0.5**0.5), 0, 0)

        # cv bridge
        self.br = CvBridge()

        # set up publishers
        self.img_publisher = rospy.Publisher("/drone_render/image", DroneRenderImage, queue_size=1)

        # set up subscribers
        self.request_subscriber = rospy.Subscriber(
            "/drone_render/request", DroneRenderRequest, self.request_callback, queue_size=10
        )

        self.has_changed = False
        while not rospy.is_shutdown():
            if not self.has_changed:
                time.sleep(0.001)
                continue

            self.has_changed = False

            # Set camera drone pose
            camera_drone_pose_all = np.stack([self.camera_drone_pose] * len(self.sim.sim_list))
            self.sim.update_habitat_state(camera_drone_pose_all)

            # Set target drone pose
            target_drone_q = self.q_habitat_world * quaternion.quaternion(
                *(self.target_drone_pose[3:7] / np.linalg.norm(self.target_drone_pose[3:7]))
            )

            for obj in self.drone_objs:
                obj.rotation = magnum.Quaternion(
                    magnum.Vector3(target_drone_q.x, target_drone_q.y, target_drone_q.z),
                    target_drone_q.w,
                )
                obj.translation = magnum.Vector3(
                    self.target_drone_pose[0], self.target_drone_pose[2], -self.target_drone_pose[1]
                )

            img = self.sim.render_image(self.render_envs)
            img = [
                (
                    self.img_aug(img[i])
                    if self.render_envs[i] != self.environments["empty"]
                    else self.img_noaug(img[i])
                )
                for i in range(len(img))
            ]
            img = torch.concat(img, dim=0)
            img = img.permute(0, 2, 3, 1).cpu().numpy() * 255
            img = img.astype(np.uint8)

            # publish image
            render_msg = DroneRenderImage()
            render_msg.header.stamp = rospy.Time.now()
            render_msg.request = self.request

            images = []
            for i in range(len(self.render_envs)):
                img_msg = CompressedImage()
                img_msg.header.stamp = rospy.Time.now()
                img_msg.data = np.array(cv2.imencode('.jpg', img[i])[1]).tobytes()
                #  img_msg = self.br.cv2_to_compressed_imgmsg(img[i], "rgb8")
                images.append(img_msg)
            render_msg.images = images
            self.img_publisher.publish(render_msg)

    def set_up_sim(self):
        # custom scene for data collection
        flightmare_path = Path(os.environ["FLIGHTMARE_PATH"])
        flightrender_path = flightmare_path / "flightrender"
        render_config_path = flightrender_path / "configs/config_drone_images.yaml"
        render_config = YAML().load(open(render_config_path, "r"))

        # set up habitat simulator
        render_config["camera_config"]["real_motionblur"]["enable"] = False
        render_config["camera_config"]["rolling_shutter"]["enable"] = False
        self.sim = HabitatSimulator(render_config["scene"], render_config)
        self.environments = {e: i for i, e in enumerate(render_config["scene"])}
        self.sim.init_simulator_list(hide_gates=True)
        rigid_obj_manager_list = [s.get_rigid_object_manager() for s in self.sim.sim_list]
        obj_template_mgr_list = [s.get_object_template_manager() for s in self.sim.sim_list]

        # set up image augmentation
        img_aug_config_path = os.path.join(
            flightrender_path,
            "configs",
            "camera_config",
            render_config["camera_config"]["type"],
            render_config["augmentation_file"],
        )
        img_noaug_config_path = os.path.join(
            flightrender_path,
            "configs",
            "camera_config",
            render_config["camera_config"]["type"],
            "offboard_small_no_aug.yaml",
        )
        img_aug_usr_settings = {}
        img_aug_usr_settings["img_width"] = render_config["camera_config"]["width"]
        img_aug_usr_settings["img_height"] = render_config["camera_config"]["height"]
        img_aug_usr_settings["fast_motionblur"] = {"enable": False}
        img_aug_usr_settings["contrast"] = {"enable": False}
        self.img_aug = ImageAugmentation(img_aug_config_path, img_aug_usr_settings)
        self.img_noaug = ImageAugmentation(img_noaug_config_path, img_aug_usr_settings)

        drone_file = os.path.join(flightrender_path, "environments", "drones", "offboard_4S_vision")
        drone_template_ids = [o.load_configs(drone_file)[0] for o in obj_template_mgr_list]
        self.drone_objs = [
            o.add_object_by_template_id(t)
            for t, o in zip(drone_template_ids, rigid_obj_manager_list)
        ]

    def request_callback(self, msg):
        # keep rendering images with updated quad state
        camera_drone_pose = msg.camera_drone.pose
        camera_drone_pose = np.array(
            [
                camera_drone_pose.position.x,
                camera_drone_pose.position.y,
                camera_drone_pose.position.z,
                camera_drone_pose.orientation.w,
                camera_drone_pose.orientation.x,
                camera_drone_pose.orientation.y,
                camera_drone_pose.orientation.z,
            ]
        )

        target_drone_pose = msg.target_drone.pose
        target_drone_pose = np.array(
            [
                target_drone_pose.position.x,
                target_drone_pose.position.y,
                target_drone_pose.position.z,
                target_drone_pose.orientation.w,
                target_drone_pose.orientation.x,
                target_drone_pose.orientation.y,
                target_drone_pose.orientation.z,
            ]
        )

        self.has_changed = True
        self.camera_drone_pose = camera_drone_pose
        self.target_drone_pose = target_drone_pose

        # Identify which environments have been requested
        envs = msg.environments
        render_envs = []
        for env in envs:
            if env == DroneRenderRequest.ENV_EMPTY:
                render_envs.append(self.environments["empty"])
            elif env == DroneRenderRequest.ENV_ARENA:
                render_envs.append(self.environments["arena"])
            elif env == DroneRenderRequest.ENV_WINTI:
                render_envs.append(self.environments["winti"])
            else:
                rospy.logerr("Unknown environment requested")

        if len(render_envs) == 0:
            rospy.logerr("No environment requested")

        self.render_envs = render_envs
        self.request = msg
        self.has_changed = True


if __name__ == "__main__":
    rospy.init_node("drone_render_node", anonymous=False)
    image_subscriber = DroneRenderNode()
    rospy.spin()
