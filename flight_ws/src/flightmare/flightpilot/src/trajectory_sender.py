#!/usr/bin/env python3
import rospy
import math
from std_msgs.msg import Header
from geometry_msgs.msg import Quaternion, Point
from tf.transformations import quaternion_from_euler

from agiros_msgs.msg import Reference, Setpoint, QuadState, Command


def generate_figure8_reference(radius=2.0, z=1.5, num_points=100, dt=0.1):
    """
    Genera un Reference con una traiettoria a forma di 8.
    :param radius: raggio del percorso
    :param z: quota costante
    :param num_points: numero di punti
    :param dt: passo temporale (secondi tra un waypoint e l'altro)
    """
    ref = Reference()
    ref.header.stamp = rospy.Time.now()
    ref.header.frame_id = "world"

    for i in range(num_points):
        t = 2 * math.pi * i / num_points
        x = radius * math.sin(t)
        y = radius * math.sin(t) * math.cos(t)

        # Stato del drone in questo waypoint
        state = QuadState()
        state.header.stamp = rospy.Time.now()
        state.header.frame_id = "world"
        state.t = i * dt  # tempo relativo di arrivo a questo punto
        state.pose.position = Point(x, y, z)

        # Orientamento (yaw = 0)
        q = quaternion_from_euler(0, 0, 0)
        state.pose.orientation = Quaternion(*q)

        # Setpoint
        sp = Setpoint()
        sp.state = state
        sp.command = Command()  # lasciato vuoto

        ref.points.append(sp)

    return ref


def main():
    rospy.init_node("trajectory_sender")

    quad_name = rospy.get_param("~quad_name", "actor_7")
    topic = f"/{quad_name}/agiros_pilot/trajectory"

    pub = rospy.Publisher(topic, Reference, queue_size=1, latch=True)
    rospy.sleep(1.0)

    # 100 punti, 0.1s ciascuno = 10 secondi di traiettoria
    ref_msg = generate_figure8_reference(radius=2.0, z=1.5, num_points=100, dt=0.1)
    pub.publish(ref_msg)

    rospy.loginfo(f"[{quad_name}] Traiettoria a 8 pubblicata ({len(ref_msg.points)} punti) su {topic}")
    rospy.spin()


if __name__ == "__main__":
    main()
