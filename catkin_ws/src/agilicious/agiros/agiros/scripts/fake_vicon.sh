#!/bin/env bash

rostopic pub /mocap/$1/pose geometry_msgs/PoseStamped "header: 
  seq: 0
  stamp: now
  frame_id: ''
pose:
  position:
    x: 1.0
    y: 2.0
    z: 1.0
  orientation:
    x: 0.0
    y: 0.0
    z: 0.0
    w: 1.0" -r 400 -s

