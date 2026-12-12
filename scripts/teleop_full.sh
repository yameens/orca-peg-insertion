#!/bin/bash
# Full teleop: Rokoko glove -> left ORCA hand, SpaceMouse -> xArm7 (cartesian velocity, max 80 mm/s, 20 deg/s).
# The arm does NOT home on start (xarm_home_on_start:=false): it enters velocity mode at its current pose.
# Puck centered = arm stopped. Keep the E-stop in reach. Ctrl+C stops everything.
#
#   ./teleop_full.sh            arm + hand motors
#   ./teleop_full.sh nohand     arm only (hand retargeting runs, hand motors off)
set -e
HW=true; [ "${1:-}" = "nohand" ] && HW=false
WS="$(cd "$(dirname "$0")/.." && pwd)"
source /opt/ros/humble/setup.bash
source "$HOME/handcontrol-venv/bin/activate"
source "$WS/ros_build/install/setup.bash"
exec ros2 launch hands hand_retargeting_system.launch.py \
  hand_type:=orca hand_side:=left retargeter:=legacy \
  hand_correction:=true correction_ckpt:="$HOME/Handcontrol/rokoko_correction/checkpoints/best.pt" \
  model_path:="$WS/config/orca_left_teleop" \
  port:=14043 \
  arm:=xarm arm_control:=spacemouse xarm_ip:=192.168.1.235 xarm_home_on_start:=false \
  hardware_mode:=$HW
