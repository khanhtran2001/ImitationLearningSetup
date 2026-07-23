#!/usr/bin/env bash
# 05_train_act.sh
# Trains the ACT policy on the merged 48-episode dataset.
# In this project: 100,000 steps, batch size 8, ~1.3 hours on an RTX 6000 Blackwell.
#
# BEWARE:
# - This project found that MORE training steps did NOT mean better generalization —
#   the 100k checkpoint performed worse than 30k/50k on unseen grid positions (overfitting).
#   Do not just train to the max and take the final checkpoint — evaluate multiple
#   checkpoints (see the --save_freq note below) and compare them (see 07_evaluate.sh).
# - Training will silently use whatever GPU `--policy.device=cuda` finds first. On a
#   multi-GPU machine, set CUDA_VISIBLE_DEVICES=<id> before running this script if you
#   need a specific one.
# - If you see an out-of-memory error, lower --batch_size before changing anything else.

set -euo pipefail

HF_USER=$(NO_COLOR=1 hf auth whoami | awk -F': *' 'NR==1 {print $2}')

lerobot-train \
  --dataset.repo_id="${HF_USER}/so_arm101_pickplace_48ep" \
  --policy.type=act \
  --output_dir=outputs/train/act_so_arm101 \
  --job_name=act_so_arm101 \
  --policy.device=cuda \
  --wandb.enable=true \
  --steps=100000 \
  --save_freq=10000 \
  --batch_size=8 \
  --policy.repo_id="${HF_USER}/act_so_arm101_policy"

echo "Checkpoints saved under outputs/train/act_so_arm101/checkpoints/"
echo "Recommended: evaluate the 30k, 50k, and 100k checkpoints separately (see 07_evaluate.sh)"
echo "rather than only the final one."
