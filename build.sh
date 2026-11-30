#!/usr/bin/env bash
# Build the Launch_Pad ROS 2 package.
set -euo pipefail
CODE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIM_ROOT="${SIM_ROOT:-$HOME/Gitclone/Vision_robomini/robomini_sim}"
export PATH=/usr/bin:/bin:/usr/local/bin:$PATH
set +u
source /opt/ros/jazzy/setup.bash
source "$SIM_ROOT/ros2_ws/install/setup.bash"
set -u
cd "$CODE_ROOT/ros2_ws"
exec colcon build --symlink-install "$@"
