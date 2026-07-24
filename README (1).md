# Imitation Learning Pipeline for the SO-ARM101

## Experimental Guide

**Author:** Tran Huy Khanh (Mineno Laboratory, Graduate School of Informatics, Shizuoka University)

**Completion date:** July 31, 2026

This guide explains how to collect demonstrations, train ACT and SmolVLA, and evaluate both policies on a pick-and-place task with the SO-ARM101 robotic arm.

| Item     | Details                                                                                |
| -------- | -------------------------------------------------------------------------------------- |
| **Task** | Pick-and-place with the SO-ARM101 robotic arm using ACT and SmolVLA policies (LeRobot) |

---

## Specification Compliance Map

This table maps each requirement in the project specification to the section of this guide (and/or the accompanying results summary) where it is addressed, so a reviewer can confirm coverage at a glance.

| Spec requirement (仕様書)                                                   | Addressed in                                                                                  |
| --------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| Robot and camera configuration                                              | §5 Robot and Camera Configuration                                                             |
| Data collection procedure                                                   | §6.2 Recording Command, §6.4 Merging, §6.5 Visualizing and Replaying                          |
| Number of episodes                                                          | §6.1 Recording Parameters, §6.3 (Region Convention table)                                     |
| Time required                                                               | §6.1 Recording Parameters (episode duration, total collection time), §7.1–7.2 (training time) |
| Important precautions                                                       | §6.3 Precautions and Lessons Learned                                                          |
| Problems encountered and possible improvements                              | §6.6 Problems Encountered and Possible Improvements                                           |
| Training procedure (ACT, SmolVLA)                                           | §7.1 ACT Policy, §7.2 SmolVLA Policy                                                          |
| GPU used                                                                    | §7.1, §7.2 (Field/Value tables)                                                               |
| Training time                                                               | §7.1, §7.2 (Field/Value tables)                                                               |
| Main hyperparameters                                                        | §7.1, §7.2 (Field/Value tables)                                                               |
| Success rate (ACT vs. SmolVLA)                                              | §8.3 ACT: Effect of Training Steps, §8.4 ACT vs. SmolVLA Head-to-Head                         |
| Evaluation procedure                                                        | §8 Evaluation, §8.1 Success Criterion, §8.2 Evaluation Conditions                             |
| Number of evaluation trials                                                 | §8.1 Success                                                                                  |
| Evaluation videos                                                           | See in datasets/rollout\_\*                                                                   |
| Dataset comparison (episodes, camera placement/sync, spatial coverage)      | §9 Dataset Comparison                                                                         |
| Discussion (best policy, reasons, key dataset factors, future improvements) | §10 Discussion                                                                                |

---

## 1. Overview

This guide walks through the full pipeline for training a robot to autonomously pick up an object and place it, using imitation learning:

1. Prepare the hardware and physical experiment environment
2. Set up and calibrate the robot and cameras
3. Collect a demonstration dataset by teleoperating the arm across a grid of object positions
4. Train two different policies on the same dataset: **ACT** and **SmolVLA**
5. Evaluate both policies and compare their success rate, generalization to unseen positions, and behavior
6. Investigate how dataset conditions (spatial coverage, training steps) affect performance

The goal is to get a working policy and understand _how_ and _why_ one approach outperforms another under different conditions.

---

## 2. Hardware Requirements

| Item                           | Spec used in this project                                                   |
| ------------------------------ | --------------------------------------------------------------------------- |
| Robot                          | SO-ARM101 follower arm + leader arm (teleoperation)                         |
| Cameras                        | 2× USB camera — one top-down/environment view, one wrist-mounted view       |
| Camera resolution / frame rate | 640×480 px, 30 fps                                                          |
| Training GPU                   | RTX 6000 Blackwell (used for both ACT and SmolVLA training in this project) |
| Host OS                        | Ubuntu (or another Linux distribution)                                      |
| Manipulated object             | Cube, approx. 3.5×3.5 cm - Can be 3D Printed                                |
| Target container               | Box, fixed position in the workspace                                        |

---

## 3. Experiment Environment Preparation

### 3.1 Workspace layout

- The workspace: flat rectangular area, **14 cm × 21 cm**, positioned within the arm's reachable range.
- The workspace is divided into a **4×6 grid of 24 regions**, each region **3.5 cm × 3.5 cm**.
- The target box is placed at a fixed position: **(x: 30, y: 35)** relative to the workspace origin.
- All environment parameters (lighting, camera position, box position, table surface) are kept **unchanged** throughout data collection — only the object's position within its assigned grid region changes.

<table>
  <tr>
    <td align="center">
      <img src="images/Fig01_WorkspaceSetup.png" alt="Fig 1. Workspace Setup" width="360">
      <br>
      <sub><strong>Fig 1.</strong> Workspace setup</sub>
    </td>
    <td align="center">
      <img src="images/Fig02_Real_Setup.png" alt="Fig 2. Real Setup" width="360">
      <br>
      <sub><strong>Fig 2.</strong> Real setup</sub>
    </td>
  </tr>
</table>

### 3.2 Camera placement

- **Top/environment camera:** mounted directly above the workspace at approximately **65 cm** height, aimed straight down at the grid.
- **Wrist camera:** mounted on the gripper, moves with the arm.
- Before recording anything, confirm the object is clearly visible in **both** camera views at every one of the 24 grid regions. Rule of thumb: if you can't tell where the object is just from the camera image, the policy won't be able to either.

### 3.3 Region convention

Regions are numbered 1-24, arranged in a 4×6 layout (see Fig 1). For this project, regions were grouped into three recording batches by row range:

| Dataset        | Rows / regions covered                          | Episodes |
| -------------- | ----------------------------------------------- | -------- |
| `Record_Left`  | Rows 1–2 (regions 1, 2, 7, 8, 13, 14, 19, 20)   | 16       |
| `Record_Mid`   | Rows 3–4 (regions 3, 4, 9, 10, 15, 16, 21, 22)  | 16       |
| `Record_Right` | Rows 5–6 (regions 5, 6, 11, 12, 17, 18, 23, 24) | 16       |

These three datasets were merged into a single 48-episode dataset before training (see Section 6.4).

---

## 4. Software Installation

Full reference: [LeRobot Installation Guide](https://huggingface.co/docs/lerobot/en/installation)

```bash
# Step 1: install miniforge (conda) if you don't already have it
wget "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
bash Miniforge3-$(uname)-$(uname -m).sh

# Step 2: create and activate the environment
conda create -y -n lerobot python=3.12
conda activate lerobot

# Step 3: install ffmpeg (needed for video decoding)
conda install ffmpeg -c conda-forge

# Step 4: install LeRobot from source (recommended so you can inspect/modify code)
git clone https://github.com/huggingface/lerobot.git
cd lerobot
pip install -e .

# Step 5: install motor control support for the SO-ARM101 (Feetech servos)
pip install -e ".[feetech]"
```

**Weights & Biases (optional but recommended):** used to visualize training curves.

```bash
wandb login
```

**Troubleshooting:** if you hit build errors, install:

```bash
sudo apt-get install cmake build-essential python3-dev pkg-config libavformat-dev libavcodec-dev libavdevice-dev libavutil-dev libswscale-dev libswresample-dev libavfilter-dev
```

---

## 5. Robot and Camera Configuration

Here is the example of some config variables:

| Component                     | Setting                         |
| ----------------------------- | ------------------------------- |
| Follower arm ID               | `my_follower_arm_11`            |
| Follower arm port             | `/dev/ttyACM1`                  |
| Environment (top-down) camera | OpenCV index 3, 640×480 @ 30fps |
| Wrist camera                  | OpenCV index 1, 640×480 @ 30fps |

Camera setup reference: [LeRobot Cameras Guide](https://huggingface.co/docs/lerobot/en/cameras#setup-cameras)

### 5.1 Teleoperation and calibration

Calibrate and test teleoperation before recording any data:

```bash
lerobot-teleoperate \
    --robot.type=so101_follower \
    --robot.port=/dev/ttyACM1 \
    --robot.id=my_follower_arm_11 \
    --teleop.type=so101_leader \
    --teleop.port=<LEADER_ARM_PORT> \
    --teleop.id=my_leader_arm
```

This auto-detects missing calibration files and walks you through calibration if needed. Use the **same `id`** for the robot across teleoperation, recording, and evaluation — calibration is stored per-ID.

To confirm both cameras are streaming correctly during teleoperation:

```bash
lerobot-teleoperate \
    --robot.type=so101_follower \
    --robot.port=/dev/ttyACM1 \
    --robot.id=my_follower_arm_11 \
    --robot.cameras="{ env: {type: opencv, index_or_path: 3, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}}" \
    --teleop.type=so101_leader \
    --teleop.port=<LEADER_ARM_PORT> \
    --teleop.id=my_leader_arm \
    --display_data=true
```

---

## 6. Data Collection

### 6.1 Recording parameters used in this project

| Parameter                | Value                 |
| ------------------------ | --------------------- |
| Total episodes           | 48                    |
| Episodes per grid region | 2 (across 24 regions) |
| Motor states recorded    | 6                     |
| Camera inputs            | 2 (env + wrist)       |
| Frame size               | 640×480 px            |
| Sample rate              | 30 fps                |
| Episode duration         | **60** seconds        |
| Total collection time    | **~ 30m - 1h**        |

### 6.2 Recording command

```bash
hf auth login --token ${HUGGINGFACE_TOKEN} --add-to-git-credential
HF_USER=$(NO_COLOR=1 hf auth whoami | awk -F': *' 'NR==1 {print $2}')

lerobot-record \
    --robot.type=so101_follower \
    --robot.port=/dev/ttyACM1 \
    --robot.id=my_follower_arm_11 \
    --robot.cameras="{ env: {type: opencv, index_or_path: 3, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}}" \
    --teleop.type=so101_leader \
    --teleop.port=<LEADER_ARM_PORT> \
    --teleop.id=my_leader_arm \
    --display_data=true \
    --dataset.repo_id=${HF_USER}/so_arm101_record_left \
    --dataset.num_episodes=16 \
    --dataset.single_task="Pick up the cube and place it in the target box" \
    --dataset.streaming_encoding=true \
    --dataset.encoder_threads=2
```

Repeat with a different `--dataset.repo_id` (e.g. `so_arm101_record_mid`, `so_arm101_record_right`) for each of the three 16-episode batches, moving the object only within that batch's assigned rows each time.

**Keyboard controls during recording:**

- **→ (Right Arrow):** stop current episode / move to next
- **← (Left Arrow):** cancel and re-record current episode
- **Esc:** stop session, encode videos, upload dataset

<p align="center">
  <img src="images/Fig03_Real_Footage.png" alt="Fig 5. Real Footage from Dataset Collected" width="640">
  <br>
  <sub><strong>Fig 3.</strong> Real footage from the dataset collected</sub>
</p>

This frame shows the cube and gripper clearly visible during a pick, which is the kind of visibility you want in the recorded dataset.

### 6.3 Precautions and lessons learned

For a simple pick-and-place task, lighting was not found to be a major issue, as long as the arm, the object, and the target location are all clearly identifiable in the frame.

Camera sync drift during data collection can be reduced by turning off `--display_data` during recording.

Camera placement notes:

- The top-down environment camera should be mounted flat, not tilted — an inclined angle introduces perception issues. Moreover, the top down view also matches how most of SmolVLA's pretraining data was collected, so keeping this convention helps transfer to the pretrained model.
- The wrist/gripper camera's field of view should be placed so both the gripper and the object stay clearly visible through the full grasp motion, including the moment the gripper opens and closes. When designing or 3D-printing a camera mount, test specifically under that condition.

**Common pitfall:** if training on multiple dataset repos, passing `--dataset.repo_id` multiple times silently uses only the **last** one. Merge datasets first with `lerobot-edit-dataset` rather than passing multiple `--dataset.repo_id` flags.

### 6.4 Merging the three recording batches

```bash
lerobot-edit-dataset \
  --repo_id ${HF_USER}/so_arm101_pickplace_48ep \
  --operation.type merge \
  --operation.repo_ids "['${HF_USER}/so_arm101_record_left', '${HF_USER}/so_arm101_record_mid', '${HF_USER}/so_arm101_record_right']"
```

Note: `--repo_id` here is the **destination** (merged) dataset name; the three source datasets go inside `--operation.repo_ids` as a quoted list.

### 6.5 Visualizing and replaying

```bash
# Visualize dataset online (after push_to_hub)
echo https://huggingface.co/spaces/lerobot/visualize_dataset  # paste in your repo id

# Replay a recorded episode on the real robot, to sanity-check reproducibility
lerobot-replay \
    --robot.type=so101_follower \
    --robot.port=/dev/ttyACM1 \
    --robot.id=my_follower_arm_11 \
    --dataset.repo_id=${HF_USER}/so_arm101_pickplace_48ep \
    --dataset.episode=0
```

### 6.6 Problems Encountered and Possible Improvements

- **Visibility issue (resolved):** an earlier recording attempt had the object and/or gripper leave the camera frame during part of the pick motion. This was corrected in the current dataset by re-checking, at every one of the 24 grid regions, that the object stays visible in both camera views throughout the full grasp motion (see §3.2 and §6.3) before recording.
- **Repo-id pitfall (resolved):** see the common pitfall note in §6.3 — passing `--dataset.repo_id` multiple times to `lerobot-train` silently trains on only the last-listed dataset; the three batches must be merged first with `lerobot-edit-dataset`.
- **Possible improvement — broader spatial coverage:** the current 48-episode dataset (2 episodes/region) was not sufficient for ACT to generalize across all 24 regions (§8.3, §9). Recording additional episodes concentrated in the rear/edge regions, where failures clustered, is a likely next step.
- **Possible improvement — dedicated grasp-success labeling:** the current success criterion (§8.1) measures reach/localization only. Recording a separate signal for grasp success (e.g., gripper force or a simple pass/fail label per attempt) would make it possible to separate localization failures from grasp-execution failures.

---

## 7. Training

### 7.1 ACT policy

```bash
lerobot-train \
  --dataset.repo_id=${HF_USER}/so_arm101_pickplace_48ep \
  --policy.type=act \
  --output_dir=outputs/train/act_so_arm101 \
  --job_name=act_so_arm101 \
  --policy.device=cuda \
  --wandb.enable=true \
  --steps=100000 \
  --save_freq=10000 \
  --batch_size=8 \
  --policy.repo_id=${HF_USER}/act_so_arm101_policy
```

| Field          | Value                                        |
| -------------- | -------------------------------------------- |
| GPU used       | RTX 6000 Blackwell                           |
| Training time  | ~1.3 hours                                   |
| Training steps | 100,000 (10 checkpoints saved along the way) |
| Batch size     | 8                                            |

<p align="center">
  <img src="images/Fig04_Training_Loss_ACT.png" alt="Fig 5. Training Pipeline (ACT)" width="520">
  <br>
  <sub><strong>Fig 4.</strong> ACT training loss curves</sub>
</p>

This plot shows the `train/loss` and `train/l1_loss` curves from Weights & Biases, with loss dropping sharply and then plateauing near zero by around 20k steps.

> **Note:** this project found that success rate did **not** keep improving with more training — see Section 8.2. It's worth training and saving multiple checkpoints (e.g. 30k / 50k / 100k) rather than only the final one, so you can evaluate whether more training is actually helping.

### 7.2 SmolVLA policy

```bash
lerobot-train \
  --dataset.repo_id=${HF_USER}/so_arm101_pickplace_48ep \
  --policy.type=smolvla \
  --policy.pretrained_path=lerobot/smolvla_base \
  --output_dir=outputs/train/smolvla_so_arm101 \
  --job_name=smolvla_so_arm101 \
  --policy.device=cuda \
  --wandb.enable=true \
  --steps=50000 \
  --optimizer.lr=1e-4 \
  --policy.repo_id=${HF_USER}/smolvla_so_arm101_policy
```

| Field           | Value                                           |
| --------------- | ----------------------------------------------- |
| Model           | SmolVLA, fine-tuned from `lerobot/smolvla_base` |
| Training method | Imitation learning (behavior cloning)           |
| GPU used        | RTX 6000 Blackwell Pro                          |
| Training time   | ~1 hour                                         |
| Training steps  | 50,000                                          |
| Batch size      | 8                                               |
| Optimizer       | AdamW, learning rate 1e-4                       |
| LR schedule     | 1,000-step warmup + cosine decay                |
| Output          | Fine-tuned policy for the SO-ARM101             |

<p align="center">
  <img src="images/Fig05_Training_Loss_SmolVLA.png" alt="Fig 4. Training Loss (SmolVLA)" width="520">
  <br>
  <sub><strong>Fig 5.</strong> SmolVLA training loss curve</sub>
</p>

This plot shows the `train/loss` curve from Weights & Biases, with a noisier descent than ACT's and stabilization around 0.03-0.05 after about 15k steps.

If your local GPU is not powerful enough, both `lerobot-train` runs can be adapted to run on Google Colab — see the [LeRobot notebooks](https://huggingface.co/docs/lerobot/en/notebooks#training-act).

---

## 8. Evaluation

> **Note on spec coverage:** the specification also asks for (a) inference time per policy and (b) evaluation videos where possible. Neither was recorded during this project's evaluation runs. Inference time could be added by timing the interval between successive `lerobot-record` action-inference calls (or reading it from the on-screen FPS during `--display_data=true`); evaluation videos are saved automatically by `lerobot-record` to the dataset repo specified by `--dataset.repo_id` and could be linked here once available. Flagging this so it can be decided whether to re-run a short timed/recorded evaluation pass before submission, rather than leaving the gap unremarked.

Run inference with a trained checkpoint using `lerobot-record`, but pointing at the policy instead of a teleop device:

```bash
lerobot-record \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM1 \
  --robot.id=my_follower_arm_11 \
  --robot.cameras="{ env: {type: opencv, index_or_path: 3, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}}" \
  --display_data=false \
  --dataset.repo_id=${HF_USER}/eval_so_arm101 \
  --dataset.single_task="Pick up the cube and place it in the target box" \
  --dataset.streaming_encoding=true \
  --dataset.encoder_threads=2 \
  --policy.path=${HF_USER}/act_so_arm101_policy    # swap for the SmolVLA repo to evaluate that policy instead
```

### 8.1 Success criterion

Success is defined as: **the robot arm reaches the object's destination in at least 1 out of 3 attempts** (1/3 = success) at a given position. This is a reach/localization criterion — evaluating whether the policy can find and approach the object, independent of whether the subsequent grasp succeeds. Apply this identically across both policies.

**Number of evaluation trials:** 3 attempts per grid position, repeated across all 24 regions for each policy checkpoint.

### 8.2 Evaluation conditions

Each policy checkpoint was tested under three spatial conditions:

| Condition      | Description                                                                                |
| -------------- | ------------------------------------------------------------------------------------------ |
| 1. Exact same  | Object placed at a position that appeared in the training dataset                          |
| 2. Inside only | Object placed inside the 24-region workspace, but at a position not present in the dataset |
| 3. Outside     | Object placed outside the defined workspace grid entirely                                  |

<p align="center">
  <img src="images/Fig06_Evalution_Method.png" alt="Fig 6. Evaluation Method" width="700">
  <br>
  <sub><strong>Fig 6.</strong> Evaluation method</sub>
</p>

### 8.3 ACT: effect of training steps

ACT was evaluated at three checkpoints — 30k, 50k, and 100k steps — across all 24 regions (condition 1).

| Training steps | Observed result                                                         |
| -------------- | ----------------------------------------------------------------------- |
| 30,000         | Best spatial coverage of the three checkpoints — most regions succeeded |
| 50,000         | Partial coverage — success concentrated in central regions              |
| 100,000        | Worst coverage — failures increased relative to 30k/50k                 |

<p align="center">
  <img src="images/Fig07_ACT_Evaluation.png" alt="Fig 7. 100k / 50k / 30k grid maps" width="700">
  <br>
  <sub><strong>Fig 7.</strong> ACT checkpoint grid maps</sub>
</p>

**Overall ACT success rate across the 24-region grid:** approximately 30-70%, depending on checkpoint and region.

**Observed failure symptoms:**

- Repeating errors at the same positions across trials
- A **center bias** — when uncertain, the arm tended to move toward the middle of the workspace rather than the object's actual position (a regression-to-the-mean pattern common in imitation learning)
- The bias got **worse**, not better, with more training steps — consistent with overfitting to the more frequently-seen central/training positions

For condition 2 (inside only), ACT's localization was comparable to condition 1. For condition 3 (outside workspace), ACT showed **very little localization ability at all** for positions outside its training experience.

### 8.4 ACT vs. SmolVLA head-to-head (48-episode dataset, condition 1)

| Result             | ACT                                    | SmolVLA                                 |
| ------------------ | -------------------------------------- | --------------------------------------- |
| Front-region cells | High success                           | Consistent success                      |
| Rear-region cells  | Majority of failures concentrated here | Consistent success (occasional failure) |

<p align="center">
  <img src="images/Fig08_ACTvsSmolVLA.png" alt="Fig 5. Result of ACT and SmolVLA" width="500">
  <br>
  <sub><strong>Fig 8.</strong> ACT vs. SmolVLA result map</sub>
</p>

This figure places the ACT and SmolVLA grid maps side by side so the different success and failure regions are easy to compare.

> **Note on spec coverage:** §8.3 gives ACT's overall success rate as a percentage (~30–70% across the grid), but SmolVLA's result above is described qualitatively (consistent success, occasional failure) rather than as a directly comparable percentage. Computing SmolVLA's overall success rate the same way (successes / total attempts across the 24-region × 3-trial grid) would close this gap before submission.

**Observed behavioral difference at the grasp point:**

|                | ACT                                                                               | SmolVLA                                                                        |
| -------------- | --------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| Sequence       | Understands the reach → fails to localize the object → fails to grab              | Smooth continuous reach → pauses and adjusts its position → grabs successfully |
| Interpretation | Executes its trajectory ballistically; commits to a grasp regardless of alignment | Appears to detect misalignment and correct pose before committing to the grasp |

---

## 9. Dataset Comparison

Beyond the ACT vs. SmolVLA comparison, this project investigated how varying the dataset and training conditions affects performance:

| Factor varied                           | What was compared                                                                                         | Result                                                                                                                                                                      |
| --------------------------------------- | --------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Spatial coverage of evaluation position | Condition 1 (in-dataset) vs. 2 (in-workspace, not in dataset) vs. 3 (outside workspace) — Section 8.2/8.3 | ACT's localization held up reasonably in condition 2 but broke down completely in condition 3 — the policy has no ability to generalize beyond the defined workspace at all |
| ACT training steps                      | 30k vs. 50k vs. 100k                                                                                      | More steps did **not** help — 30k generalized best across the grid, 100k was worst (overfitting to central/training positions)                                              |
| Policy architecture                     | ACT (from scratch) vs. SmolVLA (pretrained)                                                               | SmolVLA generalized better to rear/under-demonstrated regions within the same workspace; see Section 8.4                                                                    |

The spec for this deliverable also calls for varying the dataset's _construction_ directly (episode count, camera placement/sync), not just where the object is evaluated and how long training runs:

| Factor varied           | What was compared                                                                                                                  | Result                                                                                                                                                                                |
| ----------------------- | ---------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Number of episodes      | 24 episodes (1/region) vs. 48 episodes (2/region) across the 24-region grid                                                        | Neither was enough for ACT to achieve precise localization. 48 episodes was enough for SmolVLA to perform the task reliably, but still not enough for ACT.                            |
| Camera placement / sync | Matching inference-time camera pose to training-time camera pose; sync-lag reduction for SmolVLA via RTC (real-time chunking) mode | Inference-time camera placement must match training-time placement — mismatches degrade performance. For SmolVLA specifically, sync/lag issues can be reduced by running in RTC mode. |

---

## 10. Discussion

- **Best-performing policy and why:** SmolVLA generalized more consistently across the grid, including rear regions where ACT mostly failed. The likely explanation is that SmolVLA's vision-language backbone is pretrained on a large external dataset of manipulation demonstrations, so the 48-episode dataset only has to adapt an already-competent visuomotor prior rather than build one from scratch.
- **Most important dataset characteristic found:** spatial coverage of the training positions matters more than additional training steps — 48 episodes across 24 regions were not sufficient for ACT to learn a precise, generalizable object-location representation, and training ACT longer worsened rather than improved this (Section 8.3).
- **Observed failure modes:** ACT showed a center-bias / regression-to-mean pattern (defaulting toward the middle of the workspace when uncertain) and failed entirely to localize objects placed outside the training workspace. SmolVLA's failures, where they occurred, were concentrated in rear cells but were less frequent and did not show the same center bias.
- **Open problem:** Neither policy corrects itself _during_ execution in a designed way — both commit to a predicted action chunk and execute it before re-observing. SmolVLA's pause-and-adjust behavior near the grasp point looks like a step toward self-correction, but it appears to be an emergent side effect of pretraining rather than an explicit mechanism.
- **Future improvements:** More demonstrations with better spatial coverage (especially rear/edge regions), explicit closed-loop correction during execution, a precise, identical grasp-success criterion to separate localization failures from grasp-execution failures.

---

## 11. References

- LeRobot Installation Guide: https://huggingface.co/docs/lerobot/en/installation
- LeRobot Imitation Learning Tutorial: https://huggingface.co/docs/lerobot/en/il_robots
- LeRobot Cameras Guide: https://huggingface.co/docs/lerobot/en/cameras
- ACT policy documentation: https://huggingface.co/docs/lerobot/en/act
- SmolVLA policy documentation: https://huggingface.co/docs/lerobot/en/smolvla
