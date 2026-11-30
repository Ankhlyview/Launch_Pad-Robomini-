#!/usr/bin/env bash
# Run the Launch_Pad node against an already running robomini_sim.
#   ./run.sh                  # least squares
#   ./run.sh mode:=1          # EKF (set big/small first)
#   ./run.sh side:=red
#   ./run.sh fire:=false
set -euo pipefail
CODE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIM_ROOT="${SIM_ROOT:-$HOME/Gitclone/Vision_robomini/robomini_sim}"
export PATH=/usr/bin:/bin:/usr/local/bin:$PATH
set +u
source /opt/ros/jazzy/setup.bash
source "$SIM_ROOT/ros2_ws/install/setup.bash"
source "$CODE_ROOT/ros2_ws/install/setup.bash"
set -u
exec ros2 launch robomini_vision aim.launch.py "$@"
