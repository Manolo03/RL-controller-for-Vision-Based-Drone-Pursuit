#!/usr/bin/env python3
import rospy
import math
from geometry_msgs.msg import PoseStamped
from tf.transformations import quaternion_from_euler


# Example usage: roslaunch flightpilot go_to_pose.launch  x:=3.0 y:=2.0 z:=1.5 yaw_deg:=90
#AGGIUNGIAMO FUNZION RANDOM TRAJECTORY-> ACTOR DRON TOPIC 

def main():
    rospy.init_node("go_to_pose")

    quad_name = rospy.get_param("~quad_name", "actor_7")
    x = rospy.get_param("~x", 2.0)
    y = rospy.get_param("~y", 1.0)
    z = rospy.get_param("~z", 1.5)
    yaw_deg = rospy.get_param("~yaw_deg", 0.0)

    yaw_rad = math.radians(yaw_deg)
    q = quaternion_from_euler(0, 0, yaw_rad)

    pub = rospy.Publisher(f"/{quad_name}/agiros_pilot/go_to_pose", PoseStamped, queue_size=1)

    rospy.sleep(1.0)  # assicurati che il publisher sia connesso

    msg = PoseStamped()
    msg.header.frame_id = "world"
    msg.pose.position.x = x
    msg.pose.position.y = y
    msg.pose.position.z = z
    msg.pose.orientation.x = q[0]
    msg.pose.orientation.y = q[1]
    msg.pose.orientation.z = q[2]
    msg.pose.orientation.w = q[3]

    pub.publish(msg)
    rospy.loginfo(f"[{quad_name}] Sent go_to_pose to x={x}, y={y}, z={z}, yaw={yaw_deg}°")

if __name__ == "__main__":
    main()
