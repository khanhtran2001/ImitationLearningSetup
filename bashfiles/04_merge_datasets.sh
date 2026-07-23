#!/usr/bin/env bash
# 04_merge_datasets.sh
# Merges the three 16-episode recording batches into one 48-episode dataset.
#
# BEWARE:
# - The correct tool for this is `lerobot-edit-dataset --operation.type merge`, NOT passing
#   multiple --dataset.repo_id flags to lerobot-train (that silently uses only the last one —
#   see the warning in 03_record_dataset.sh).
# - --operation.repo_ids expects a Python-list-looking string, quotes included exactly as below.
# - The --repo_id flag here is the *destination* (merged) dataset name, not a source.

set -euo pipefail

HF_USER=$(NO_COLOR=1 hf auth whoami | awk -F': *' 'NR==1 {print $2}')

lerobot-edit-dataset \
  --repo_id "${HF_USER}/so_arm101_pickplace_48ep" \
  --operation.type merge \
  --operation.repo_ids "['${HF_USER}/so_arm101_record_left', '${HF_USER}/so_arm101_record_mid', '${HF_USER}/so_arm101_record_right']"

echo "Merged dataset available at: ${HF_USER}/so_arm101_pickplace_48ep"
echo "Sanity-check it with the visualizer: https://huggingface.co/spaces/lerobot/visualize_dataset"
