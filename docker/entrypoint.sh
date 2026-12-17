#!/bin/bash
# Source ROS Melodic and the catkin workspace, then run the given command.
source /opt/ros/melodic/setup.bash
source /catkin_ws/devel/setup.bash
exec "$@"
