#!/bin/bash

# Remove the base flight_ws/ available in the home directory and symlink to the one in the workspace
echo "Symlinking flight_ws/"
cd /home/ubuntu
rm -rf flight_ws
ln -s /home/ubuntu/workspace/flight_ws /home/ubuntu/flight_ws
rm -rf catkin_ws
ln -s /home/ubuntu/workspace/catkin_ws /home/ubuntu/catkin_ws
