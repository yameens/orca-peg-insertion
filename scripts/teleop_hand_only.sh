#!/bin/bash
# Hand-only Rokoko teleop of the left ORCA hand. The xArm is NOT launched (arm_control:=none).
#
#   ./teleop_hand_only.sh dry     retargeting only, motors OFF (hardware_mode:=false), check RViz/topics
#   ./teleop_hand_only.sh live    ORCA motors ON, fingers follow the glove
#
# Prereqs: Rokoko Studio streaming actor "Sam" (no character attached), Custom JSON v3, uncompressed,
# to this PC port 14043; this PC on ARMLab-5G. ROS packages are built into ../ros_build (not into
# ~/Handcontrol). Hand config = ../config/orca_left_teleop (copy of orcahand_v2_left with by-id ports).
set -e
MODE=${1:-dry}
case "$MODE" in
  dry)  HW=false ;;
  live) HW=true ;;
  *) echo "usage: $0 dry|live"; exit 1 ;;
esac
WS="$(cd "$(dirname "$0")/.." && pwd)"
source /opt/ros/humble/setup.bash
source "$HOME/handcontrol-venv/bin/activate"
source "$WS/ros_build/install/setup.bash"

exec ros2 launch hands hand_retargeting_system.launch.py \
  hand_type:=orca hand_side:=left retargeter:=legacy \
  hand_correction:=true correction_ckpt:="$HOME/Handcontrol/rokoko_correction/checkpoints/best.pt" \
  model_path:="$WS/config/orca_left_teleop" \
  port:=14043 \
  arm_control:=none xarm_home_on_start:=false \
  hardware_mode:=$HW
