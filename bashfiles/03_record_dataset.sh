#!/usr/bin/env bash
# 03_record_dataset.sh
# Records one 16-episode batch (left / mid / right) of the 48-episode dataset.
# Run this THREE times, once per batch, changing BATCH_NAME and physically moving
# the object to the correct set of grid columns each time.
#
# Usage:
#   BATCH_NAME=record_left  ./03_record_dataset.sh
#   BATCH_NAME=record_mid   ./03_record_dataset.sh
#   BATCH_NAME=record_right ./03_record_dataset.sh
#
# BEWARE:
# - You must be logged in to the Hugging Face CLI first (hf auth login), or --dataset.push_to_hub
#   will fail at the very end of recording, after you've already spent time collecting data.
#   Test the login BEFORE your first real recording session, not during it.
# - Keyboard controls (Right Arrow = next episode, Left Arrow = re-record, Esc = stop+upload)
#   require the $DISPLAY environment variable to be set on Linux — if arrow keys do nothing
#   during recording, this is almost always why.
# - CRITICAL BUG TO AVOID: if you later try to train on multiple recorded datasets by passing
#   --dataset.repo_id more than once, only the LAST one silently gets used — LeRobot does not
#   error out, it just quietly ignores the others. Always merge datasets first (see
#   04_merge_datasets.sh) rather than passing multiple --dataset.repo_id flags to lerobot-train.
# - Keep lighting, camera position, and box position IDENTICAL across all three batches —
#   this project's entire premise depends on only the object's grid position changing.

set -euo pipefail

BATCH_NAME="${BATCH_NAME:?Set BATCH_NAME to record_left, record_mid, or record_right}"
ROBOT_PORT="${ROBOT_PORT:-/dev/ttyACM1}"
LEADER_PORT="${LEADER_PORT:-/dev/ttyACM0}"
ROBOT_ID="${ROBOT_ID:-my_follower_arm_11}"
LEADER_ID="${LEADER_ID:-my_leader_arm}"
NUM_EPISODES="${NUM_EPISODES:-16}"

HF_USER=$(NO_COLOR=1 hf auth whoami | awk -F': *' 'NR==1 {print $2}')
echo "Recording as Hugging Face user: ${HF_USER}"

lerobot-record \
    --robot.type=so101_follower \
    --robot.port="${ROBOT_PORT}" \
    --robot.id="${ROBOT_ID}" \
    --robot.cameras="{ env: {type: opencv, index_or_path: 3, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}}" \
    --teleop.type=so101_leader \
    --teleop.port="${LEADER_PORT}" \
    --teleop.id="${LEADER_ID}" \
    --display_data=true \
    --dataset.repo_id="${HF_USER}/so_arm101_${BATCH_NAME}" \
    --dataset.num_episodes="${NUM_EPISODES}" \
    --dataset.single_task="Pick up the cube and place it in the target box" \
    --dataset.streaming_encoding=true \
    --dataset.encoder_threads=2

echo "Done recording ${BATCH_NAME}. Dataset repo: ${HF_USER}/so_arm101_${BATCH_NAME}"
