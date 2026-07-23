# Scripts — SO-ARM101 Imitation Learning Pipeline

Run in this order:

1. `01_install.sh` — one-time environment setup
2. `02_teleoperate_check.sh` — calibrate and verify robot + cameras before recording
3. `03_record_dataset.sh` — run 3 times (`BATCH_NAME=record_left|record_mid|record_right`) to collect 48 episodes
4. `04_merge_datasets.sh` — merge the 3 batches into one dataset
5. `05_train_act.sh` — train ACT
6. `06_train_smolvla.sh` — train SmolVLA
7. `07_evaluate.sh` — run evaluation trials for a given checkpoint (run once per policy per grid-position condition)

## Shared environment variables

Most scripts accept overrides via environment variables instead of hardcoded edits, e.g.:

```bash
ROBOT_PORT=/dev/ttyACM2 LEADER_PORT=/dev/ttyACM0 ./02_teleoperate_check.sh
```

| Variable | Default | Meaning |
|---|---|---|
| `ROBOT_PORT` | `/dev/ttyACM1` | Follower arm serial port |
| `LEADER_PORT` | `/dev/ttyACM0` | Leader arm serial port |
| `ROBOT_ID` | `my_follower_arm_11` | Calibration ID for the follower arm |
| `LEADER_ID` | `my_leader_arm` | Calibration ID for the leader arm |
| `NUM_EPISODES` | `16` | Episodes per recording batch |
| `BATCH_NAME` | *(required)* | `record_left` / `record_mid` / `record_right` |
| `POLICY_PATH` | *(required)* | HF repo id of the trained policy to evaluate |
| `EVAL_NAME` | *(required)* | Short label for the evaluation run, e.g. `act_exact_same` |

## Before you run anything

- `hf auth login --token ${HUGGINGFACE_TOKEN} --add-to-git-credential` — needed for recording (push_to_hub) and for pulling the SmolVLA base checkpoint.
- `wandb login` — optional, needed only if `--wandb.enable=true`.
- Confirm your current serial ports and camera indices — they are **not guaranteed stable** across reboots. See the comments inside `02_teleoperate_check.sh`.
- Make all scripts executable once: `chmod +x *.sh`
