#!/bin/bash
# Browser demo recorder (run together with teleop_record.sh). Extra args go to demo_recorder.py, e.g.
#   ./demo_recorder.sh --task peg_insert --target 40
#   ./demo_recorder.sh --session session_20261211_150000     # continue an existing session
WS="$(cd "$(dirname "$0")/.." && pwd)"
source /opt/ros/humble/setup.bash
source "$HOME/handcontrol-venv/bin/activate"
source "$WS/ros_build/install/setup.bash"
exec python "$WS/scripts/demo_recorder.py" "$@"
