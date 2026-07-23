#!/usr/bin/env bash
# 06_train_smolvla.sh
# Fine-tunes SmolVLA (from the lerobot/smolvla_base checkpoint) on the same 48-episode dataset.
# In this project: 50,000 steps (~1 hour), batch size 8, AdamW LR 1e-4, 1k-step warmup + cosine decay.
#
# BEWARE:
# - SmolVLA is a much larger model than ACT — expect noticeably higher GPU memory use.
#   If you hit an out-of-memory error, lower --batch_size before anything else.
# - --policy.pretrained_path pulls the base checkpoint from the Hugging Face Hub the first time
#   you run this — make sure `hf auth login` has been run and you have network access, or this
#   step will fail partway through with a confusing download error rather than an auth error.
# - Unlike ACT, SmolVLA's language instruction (--dataset.single_task text) is actually used by
#   the model, not just stored as metadata. Keep the wording IDENTICAL between the dataset
#   recording step and evaluation, or you are technically testing generalization to a new
#   instruction as well as a new position.

set -euo pipefail

HF_USER=$(NO_COLOR=1 hf auth whoami | awk -F': *' 'NR==1 {print $2}')

lerobot-train \
  --dataset.repo_id="${HF_USER}/so_arm101_pickplace_48ep" \
  --policy.type=smolvla \
  --policy.pretrained_path=lerobot/smolvla_base \
  --output_dir=outputs/train/smolvla_so_arm101 \
  --job_name=smolvla_so_arm101 \
  --policy.device=cuda \
  --wandb.enable=true \
  --steps=50000 \
  --batch_size=8 \
  --optimizer.lr=1e-4 \
  --policy.repo_id="${HF_USER}/smolvla_so_arm101_policy"

echo "Checkpoint saved under outputs/train/smolvla_so_arm101/checkpoints/"
