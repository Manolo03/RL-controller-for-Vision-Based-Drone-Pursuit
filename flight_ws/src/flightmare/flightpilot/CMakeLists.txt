cmake_minimum_required(VERSION 3.0)
project(flightpilot)

## Dipendenze runtime/compile (per i tuoi nodi Python)
find_package(catkin REQUIRED COMPONENTS
  rospy
  std_msgs
  geometry_msgs
  tf
)

## catkin_simple
find_package(catkin_simple REQUIRED)
catkin_python_setup()
catkin_simple()

include_directories(${catkin_INCLUDE_DIRS})

## Installa i nodi Python (aggiungi qui eventuali altri script)
catkin_install_python(PROGRAMS
  src/run_tracking_pilot.py
  src/actor_random_trajectory.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

## catkin_simple helpers
cs_install()
cs_export()