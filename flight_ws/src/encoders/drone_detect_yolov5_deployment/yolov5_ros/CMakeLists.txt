cmake_minimum_required(VERSION 3.0.2)
project(yolov5_ros)


find_package(catkin REQUIRED COMPONENTS
  roscpp
  rospy
  std_msgs
  message_generation
  detection_msgs
  catkin_simple REQUIRED
)

catkin_python_setup()
catkin_simple()

###########
## Build ##
###########

include_directories(${catkin_INCLUDE_DIRS})

#
cs_install()
cs_export()



