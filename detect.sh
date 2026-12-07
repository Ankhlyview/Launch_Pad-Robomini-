#!/usr/bin/env bash
# Standalone rune detector.
#
#   ./detect.sh                                  # ROS camera topic
#   ./detect.sh input_mode:=file image_path:=/path/to/image.png
#   ./detect.sh input_mode:=file image_path:=/path/to/images
#   ./detect.sh show_window:=false save_dir:=/tmp/rune_out
set -euo pipefail

CODE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIM_ROOT="${SIM_ROOT:-$HOME/Gitclone/Vision_robomini/robomini_sim}"
export PATH=/usr/bin:/bin:/usr/local/bin:$PATH

set +u
source /opt/ros/jazzy/setup.bash
if [ -f "$SIM_ROOT/ros2_ws/install/setup.bash" ]; then
  source "$SIM_ROOT/ros2_ws/install/setup.bash"
fi
source "$CODE_ROOT/ros2_ws/install/setup.bash"
set -u

exec ros2 launch rune_detector detector.launch.py "$@"
