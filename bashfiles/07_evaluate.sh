#!/usr/bin/env bash
# 07_evaluate.sh
# Runs a trained policy checkpoint on the real robot and records the evaluation episodes.
#
# Usage:
#   POLICY_PATH=<hf_user>/act_so_arm101_policy EVAL_NAME=act_exact_same ./07_evaluate.sh
#
# Success criterion used in this project: the arm reaches the object's destination in at
# least 1 out of 3 attempts (1/3 = success) at a given grid position. Repeat 3 trials per
# position, for each of the 24 grid positions, for each policy checkpoint you're comparing.
#
# BEWARE:
# - --dataset.repo_id below is prefixed with "eval_" by convention, so it's obvious later
#   which recordings are demonstrations vs. evaluation runs — don't skip this, it's easy to
#   mix up which dataset is which after a few weeks.
# - This records video by default — make sure you have disk space; 24 positions x 3 trials
#   x 2 policies adds up quickly at 640x480/30fps.
# - This measures reach/localization success only, NOT grasp success. If you also want a
#   grasp-success number (recommended — see the guide's Section 8.5), define that criterion
#   explicitly and track it separately; lerobot-record does not compute it for you.

set -euo pipefail

POLICY_PATH="${POLICY_PATH:?Set POLICY_PATH to e.g. <hf_user>/act_so_arm101_policy}"
EVAL_NAME="${EVAL_NAME:?Set EVAL_NAME to a short label, e.g. act_exact_same}"
ROBOT_PORT="${ROBOT_PORT:-/dev/ttyACM1}"
ROBOT_ID="${ROBOT_ID:-my_follower_arm_11}"

HF_USER=$(NO_COLOR=1 hf auth whoami | awk -F': *' 'NR==1 {print $2}')

lerobot-record \
  --robot.type=so101_follower \
  --robot.port="${ROBOT_PORT}" \
  --robot.id="${ROBOT_ID}" \
  --robot.cameras="{ env: {type: opencv, index_or_path: 3, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}}" \
  --display_data=false \
  --dataset.repo_id="${HF_USER}/eval_${EVAL_NAME}" \
  --dataset.single_task="Pick up the cube and place it in the target box" \
  --dataset.streaming_encoding=true \
  --dataset.encoder_threads=2 \
  --policy.path="${POLICY_PATH}"

echo "Evaluation recording saved to: ${HF_USER}/eval_${EVAL_NAME}"
echo "Log the outcome (success/fail per trial) manually — this is not computed automatically."
