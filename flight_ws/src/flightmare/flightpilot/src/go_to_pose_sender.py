#!/usr/bin/env python3
import rospy
import math
from geometry_msgs.msg import PoseStamped
from tf.transformations import quaternion_from_euler


def send_waypoints(pub, quad_name, waypoints, yaw_deg=0.0, hold_time=3.0):
    """
    Pubblica sequenzialmente una lista di waypoint su /<quad_name>/agiros_pilot/go_to_pose.
    :param pub: Publisher ROS
    :param quad_name: nome del drone (namespace)
    :param waypoints: lista di tuple (x, y, z)
    :param yaw_deg: angolo di yaw in gradi (default 0 per tutti i waypoint)
    :param hold_time: tempo in secondi da aspettare tra un waypoint e l'altro
    """
    yaw_rad = math.radians(yaw_deg)
    q = quaternion_from_euler(0, 0, yaw_rad)

    for i, (x, y, z) in enumerate(waypoints):
        msg = PoseStamped()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = "world"
        msg.pose.position.x = x
        msg.pose.position.y = y
        msg.pose.position.z = z
        msg.pose.orientation.x = q[0]
        msg.pose.orientation.y = q[1]
        msg.pose.orientation.z = q[2]
        msg.pose.orientation.w = q[3]

        pub.publish(msg)
        rospy.loginfo(f"[{quad_name}] Waypoint {i+1}/{len(waypoints)} → "
                      f"x={x:.2f}, y={y:.2f}, z={z:.2f}, yaw={yaw_deg}°")

        rospy.sleep(hold_time)


def main():
    rospy.init_node("go_to_path")

    quad_name = rospy.get_param("~quad_name", "actor_7")
    yaw_deg = rospy.get_param("~yaw_deg", 0.0)

    # Lista di waypoint (puoi sostituire con la tua traiettoria)
    waypoints = [
        (0.0, 0.0, 1.0),
        (4.0, 0.0, 1.5),
        (2.0, 2.0, 1.5),
        (0.0, -1.0, 3.0),
        (0.0, 0.0, 1.0)   # ritorno
    ]

    pub = rospy.Publisher(f"/{quad_name}/agiros_pilot/go_to_pose",
                          PoseStamped, queue_size=1)

    rospy.sleep(1.0)  # tempo per connettere il publisher

    send_waypoints(pub, quad_name, waypoints, yaw_deg=yaw_deg, hold_time=3.0)


if __name__ == "__main__":
    main()
