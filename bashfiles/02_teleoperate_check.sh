#!/usr/bin/env bash
# 02_teleoperate_check.sh
# Calibrates (if needed) and verifies teleoperation + both cameras before recording any data.
#
# BEWARE:
# - USB port names (/dev/ttyACM1, /dev/ttyACM0, etc.) are NOT guaranteed to stay the same
#   across reboots or reconnects. If you get a "device not found" or "permission denied" error,
#   run `ls /dev/tty*` first to confirm the current port before assuming your cable is broken.
# - On Linux, your user needs to be in the `dialout` group to access serial ports without sudo:
#     sudo usermod -aG dialout $USER   (then log out and back in)
# - Camera indices (index_or_path: 3 / 1 here) are also not guaranteed stable across reboots,
#   especially if you plug/unplug other USB devices. Run `v4l2-ctl --list-devices` (Linux) to confirm.
# - Always use the SAME --robot.id and --teleop.id across teleoperation, recording, and evaluation —
#   calibration files are stored per-ID, and mismatched IDs will silently trigger recalibration
#   or use the wrong calibration.

set -euo pipefail

ROBOT_PORT="${ROBOT_PORT:-/dev/ttyACM1}"
LEADER_PORT="${LEADER_PORT:-/dev/ttyACM0}"
ROBOT_ID="${ROBOT_ID:-my_follower_arm_11}"
LEADER_ID="${LEADER_ID:-my_leader_arm}"

echo "== Basic teleoperation (no cameras) =="
lerobot-teleoperate \
    --robot.type=so101_follower \
    --robot.port="${ROBOT_PORT}" \
    --robot.id="${ROBOT_ID}" \
    --teleop.type=so101_leader \
    --teleop.port="${LEADER_PORT}" \
    --teleop.id="${LEADER_ID}"

echo ""
echo "If that worked, press Enter to test teleoperation WITH both cameras streaming."
read -r

echo "== Teleoperation with env + wrist cameras =="
lerobot-teleoperate \
    --robot.type=so101_follower \
    --robot.port="${ROBOT_PORT}" \
    --robot.id="${ROBOT_ID}" \
    --robot.cameras="{ env: {type: opencv, index_or_path: 3, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}}" \
    --teleop.type=so101_leader \
    --teleop.port="${LEADER_PORT}" \
    --teleop.id="${LEADER_ID}" \
    --display_data=true

echo ""
echo "Confirm in the display window: is the object clearly visible from BOTH cameras"
echo "at every grid position you plan to record? If not, fix lighting/camera angle now —"
echo "it is much cheaper to fix this than to re-record 48 episodes later."
