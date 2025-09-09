# Message definition to request an image to be rendered
Header header
string  request_id

# Specify the environments
uint8[] environments

# Position of both drones
geometry_msgs/PoseStamped camera_drone
geometry_msgs/PoseStamped target_drone

# Constants
uint8 ENV_EMPTY = 0
uint8 ENV_ARENA = 1
uint8 ENV_WINTI = 2
