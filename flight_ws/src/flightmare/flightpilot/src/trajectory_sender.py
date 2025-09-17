#!/usr/bin/env python3
import rospy
import math
import random
from std_msgs.msg import Header
from geometry_msgs.msg import Quaternion, Point
from tf.transformations import quaternion_from_euler

from agiros_msgs.msg import Reference, Setpoint, QuadState, Command

# Usage: roslaunch flightpilot trajectory.launch traj_type:=[lissajous | random | figure8]


def make_reference(points, dt=0.1):
    """Create a Reference message from a list of (x,y,z) points."""
    ref = Reference()
    ref.header.stamp = rospy.Time.now()
    ref.header.frame_id = "world"

    for i, (x, y, z) in enumerate(points):
        state = QuadState()
        state.header.stamp = rospy.Time.now()
        state.header.frame_id = "world"
        state.t = i * dt
        state.pose.position = Point(x, y, z)

        q = quaternion_from_euler(0, 0, 0)
        state.pose.orientation = Quaternion(*q)

        sp = Setpoint()
        sp.state = state
        sp.command = Command()
        ref.points.append(sp)

    return ref


def generate_figure8_reference(radius=2.0, z=1.5, num_points=100, dt=0.1):
    points = []
    for i in range(num_points):
        t = 2 * math.pi * i / num_points
        x = radius * math.sin(t)
        y = radius * math.sin(t) * math.cos(t)
        points.append((x, y, z))
    return make_reference(points, dt)


def generate_lissajous_reference(A=5.0, B=3.0, C=2.0,
                                 a=3, b=2, c=1,
                                 delta=math.pi/2,
                                 num_points=400, dt=0.1):
    """
    Generate a 3D Lissajous trajectory:
    x = A * sin(a*t + delta)
    y = B * sin(b*t)
    z = C * sin(c*t) + offset
    """
    points = []
    for i in range(num_points):
        t = 2 * math.pi * i / num_points
        x = A * math.sin(a * t + delta)
        y = B * math.sin(b * t)
        z = 2.0 + C * math.sin(c * t) 
        points.append((x, y, z))
    return make_reference(points, dt)


def generate_random_linear_reference(xmin=-5.0, ymin=-5.0, zmin=0.5,
                                     xmax=15.0, ymax=5.0, zmax=4.0,
                                     num_waypoints=8, density=10, dt=0.1):
    """
    Genera waypoint casuali e li interpola con segmenti retti.
    Il numero di punti per segmento è proporzionale alla lunghezza del segmento.
    
    :param num_waypoints: numero di waypoint random da generare
    :param density: numero di punti per metro (densità di campionamento)
    :param dt: passo temporale tra punti
    """
    # waypoint casuali
    waypoints = [(random.uniform(xmin, xmax),
                  random.uniform(ymin, ymax),
                  random.uniform(zmin, zmax))
                 for _ in range(num_waypoints)]

    points = []
    for i in range(len(waypoints) - 1):
        x0, y0, z0 = waypoints[i]
        x1, y1, z1 = waypoints[i + 1]

        # lunghezza del segmento
        dist = math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2 + (z1 - z0) ** 2)

        # punti proporzionali alla distanza (minimo 2 per evitare salti)
        points_per_segment = max(2, int(dist * density))

        for j in range(points_per_segment):
            alpha = j / float(points_per_segment)
            x = (1 - alpha) * x0 + alpha * x1
            y = (1 - alpha) * y0 + alpha * y1
            z = (1 - alpha) * z0 + alpha * z1
            points.append((x, y, z))

    return make_reference(points, dt)




def main():
    rospy.init_node("trajectory_sender")

    quad_name = rospy.get_param("~quad_name", "actor_7")
    traj_type = rospy.get_param("~traj_type", "random")  # lissajous, random, figure8
    topic = f"/{quad_name}/agiros_pilot/trajectory"

    pub = rospy.Publisher(topic, Reference, queue_size=1, latch=True)
    rospy.sleep(1.0)

    if traj_type == "figure8":
        ref_msg = generate_figure8_reference()
    elif traj_type == "random":
        ref_msg = generate_random_linear_reference()
    else:
        ref_msg = generate_lissajous_reference()

    pub.publish(ref_msg)
    rospy.loginfo(f"[{quad_name}] Trajectory {traj_type} published ({len(ref_msg.points)} points) on {topic}")
    rospy.spin()


if __name__ == "__main__":
    main()
