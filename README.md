# Imitation Learning Pipeline for the SO-ARM101

## Experimental Guide

This guide explains how to collect demonstrations, train ACT and SmolVLA, and evaluate both policies on a pick-and-place task with the SO-ARM101 robotic arm.

| Item     | Details                                                                                |
| -------- | -------------------------------------------------------------------------------------- |
| **Lab**  | Mineno Laboratory, Graduate School of Informatics, Shizuoka University                 |
| **Task** | Pick-and-place with the SO-ARM101 robotic arm using ACT and SmolVLA policies (LeRobot) |

---

## 1. Overview

This guide walks through the full pipeline for training a robot to autonomously pick up an object and place it, using imitation learning:

1. Prepare the hardware and physical experiment environment
2. Set up and calibrate the robot and cameras
3. Collect a demonstration dataset by teleoperating the arm across a grid of object positions
4. Train two different policies on the same dataset: **ACT** and **SmolVLA**
5. Evaluate both policies and compare their success rate, generalization to unseen positions, and behavior
6. Investigate how dataset conditions (spatial coverage, training steps) affect performance

The goal is not just to get a working policy, but to understand _why_ one approach outperforms another under different conditions.

<!-- ### 1.1 Key terms

| Term          | Meaning                                                                                                                                                                 |
| ------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Episode       | One complete recorded demonstration: object placed at a position, arm teleoperated through the full pick-and-place, recording stopped                                   |
| Policy        | The trained model that decides what action the arm should take next, based on the current camera images                                                                 |
| Checkpoint    | A saved snapshot of a policy's weights at a particular point in training (e.g. "the 50k-step checkpoint")                                                               |
| Action chunk  | A short sequence of future actions predicted at once and executed before the policy looks again, rather than one action per timestep                                    |
| Teleoperation | Manually controlling the follower arm in real time using a leader arm, to record demonstrations                                                                         |
| Inference     | Running a trained policy to produce actions, as opposed to training it                                                                                                  |
| ACT           | Action Chunking Transformer — a policy trained entirely from the demonstrations you collect, with no external pretraining                                               |
| SmolVLA       | A Vision-Language-Action policy that starts from a checkpoint pretrained on a large external collection of manipulation demonstrations, then fine-tuned on your dataset |

--- -->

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

This section covers physical setup — do this **before** installing any software, since camera placement and workspace geometry are what actually define your dataset.

### 3.1 Workspace layout

- The workspace is a flat rectangular area, **14 cm × 21 cm**, positioned within the arm's reachable range.
- The workspace is divided into a **4×6 grid of 24 regions**, each region **3.5 cm × 3.5 cm**.
- The target box is placed at a fixed position: **(x: 30, y: 35)** relative to the workspace origin.
- All environment parameters (lighting, camera position, box position, table surface) are kept **unchanged** throughout data collection — only the object's position within its assigned grid region changes.

**[PICTURE NEEDED — "Fig 1. Workspace Setup" from your progress report]:** the top-down grid diagram showing the 14×21 cm rectangle divided into 24 numbered cells (1-24, arranged 4 rows × 6 columns). Insert that figure here.

**[PICTURE NEEDED — "Fig 2/3. Real Setup" from your progress report]:** the photos showing the physical measurement process — ruler/measuring stick used to mark grid boundaries on the table, and the camera mounting height being measured (~65 cm above the workspace). Insert those photos here so a new student can replicate the physical layout, not just the numbers.

### 3.2 Camera placement

- **Top/environment camera:** mounted directly above the workspace at approximately **65 cm** height, aimed straight down at the grid.
- **Wrist camera:** mounted on the gripper, moves with the arm.
- Before recording anything, confirm the object is clearly visible in **both** camera views at every one of the 24 grid regions. Rule of thumb: if you personally can't tell where the object is just from the camera image, the policy won't be able to either.

### 3.3 Region convention

Regions are numbered 1-24, arranged in a 4×6 layout (see Fig 1). For this project, regions were grouped into three recording batches by column range:

| Dataset        | Columns covered                                  | Episodes |
| -------------- | ------------------------------------------------ | -------- |
| `Record_Left`  | **[TODO: confirm which columns/region numbers]** | 16       |
| `Record_Mid`   | **[TODO: confirm which columns/region numbers]** | 16       |
| `Record_Right` | **[TODO: confirm which columns/region numbers]** | 16       |

These three datasets were merged into a single 48-episode dataset before training (see Section 6.4).

> **⚠️ Required before publishing — front/rear region definition:**
> Sections 8.3-8.4 repeatedly refer to "front" and "rear" grid regions, since that's where ACT's failures concentrated. This must be defined unambiguously here, e.g.: _"Rows 1-2 (regions 1-12) = front, closer to the arm base; rows 3-4 (regions 13-24) = rear, farther from the base."_ **[TODO: confirm the actual row-to-distance mapping against your physical setup and replace this placeholder — a reader who wasn't in the room cannot infer this from a numbered grid alone.]**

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

**[TODO: confirm these match your current physical setup before publishing]**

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
| Episode duration         | **[TODO]** seconds    |
| Total collection time    | **[TODO]**            |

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

Repeat with a different `--dataset.repo_id` (e.g. `so_arm101_record_mid`, `so_arm101_record_right`) for each of the three 16-episode batches, moving the object only within that batch's assigned columns each time.

**Keyboard controls during recording:**

- **→ (Right Arrow):** stop current episode / move to next
- **← (Left Arrow):** cancel and re-record current episode
- **Esc:** stop session, encode videos, upload dataset

**[PICTURE NEEDED — "Fig 5. Real Footage from Dataset Collected"]:** the top-down and wrist camera stills showing the cube and gripper clearly visible during a pick — insert here to show what a good frame looks like.

### 6.3 Precautions and lessons learned

- **[TODO: note any lighting/reflection issues, object slipping, camera sync drift, etc. you personally encountered]**
- **Improvement noted in this project:** ensure the object and gripper are clearly visible throughout the pick-and-update process — an earlier recording attempt had visibility issues that were corrected in the current dataset.
- **Common pitfall:** if training on multiple dataset repos, passing `--dataset.repo_id` multiple times silently uses only the **last** one. Merge datasets first with `lerobot-edit-dataset` rather than passing multiple `--dataset.repo_id` flags.

### 6.4 Merging the three recording batches

```bash
lerobot-edit-dataset \
  --repo_id ${HF_USER}/so_arm101_pickplace_48ep \
  --operation.type merge \
  --operation.repo_ids "['${HF_USER}/so_arm101_record_left', '${HF_USER}/so_arm101_record_mid', '${HF_USER}/so_arm101_record_right']"
```

Note: `--repo_id` here is the **destination** (merged) dataset name; the three source datasets go inside `--operation.repo_ids` as a quoted list.

**[PICTURE NEEDED — "Fig 3. Dataset Collected"]:** the LeRobot dataset visualizer screenshot showing both camera feeds, the language instruction ("Pick object and place it in box"), and the joint-position/action plots. Useful for confirming the merged dataset looks correct before training.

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

| Field                 | Value                                                                                                                      |
| --------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| GPU used              | RTX 6000 Blackwell                                                                                                         |
| Training time         | ~1.3 hours                                                                                                                 |
| Training steps        | 100,000 (10 checkpoints saved along the way)                                                                               |
| Batch size            | 8                                                                                                                          |
| Other hyperparameters | **[TODO: fill in learning rate / schedule from `train_config.json` if you want full parity with the SmolVLA table below]** |

**[PICTURE NEEDED — "Fig 5. Training Pipeline" (ACT)]:** the `train/loss` and `train/l1_loss` curves from Weights & Biases, showing loss dropping sharply then plateauing near-zero by ~20k steps.

> **Note on training steps:** this project found that success rate did **not** keep improving with more training — see Section 8.2. It's worth training and saving multiple checkpoints (e.g. 30k / 50k / 100k) rather than only the final one, so you can evaluate whether more training is actually helping.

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

| Field           | Value                                                 |
| --------------- | ----------------------------------------------------- |
| Model           | SmolVLA, fine-tuned from `lerobot/smolvla_base`       |
| Training method | Imitation learning (behavior cloning)                 |
| GPU used        | **[TODO: confirm — same RTX 6000 Blackwell as ACT?]** |
| Training time   | ~1 hour                                               |
| Training steps  | 50,000                                                |
| Batch size      | 8                                                     |
| Optimizer       | AdamW, learning rate 1e-4                             |
| LR schedule     | 1,000-step warmup + cosine decay                      |
| Output          | Fine-tuned policy for the SO-ARM101                   |

**[PICTURE NEEDED — "Fig 4. Training Loss" (SmolVLA)]:** the `train/loss` curve from Weights & Biases, showing a noisier descent than ACT's, stabilizing around 0.03-0.05 after ~15k steps.

If your local GPU is not powerful enough, both `lerobot-train` runs can be adapted to run on Google Colab — see the [LeRobot notebooks](https://huggingface.co/docs/lerobot/en/notebooks#training-act).

---

## 8. Evaluation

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

**[PICTURE NEEDED — "Fig 6. Evaluation Method"]:** the three small grid diagrams showing a blue square (condition 1, inside a grid cell), a green square (condition 2, inside the big grid), and a red square (condition 3, outside the big grid).

### 8.3 ACT: effect of training steps

ACT was evaluated at three checkpoints — 30k, 50k, and 100k steps — across all 24 regions (condition 1).

| Training steps | Observed result                                                         |
| -------------- | ----------------------------------------------------------------------- |
| 30,000         | Best spatial coverage of the three checkpoints — most regions succeeded |
| 50,000         | Partial coverage — success concentrated in central regions              |
| 100,000        | Worst coverage — failures increased relative to 30k/50k                 |

**[PICTURE NEEDED — "Fig 7. 100k / 50k / 30k" grid maps]:** the three 4×6 grids color-coded green (success) / red (failed) for each checkpoint — insert side by side to show the degradation pattern.

**Overall ACT success rate across the 24-region grid:** approximately 30-70%, depending on checkpoint and region.

**Observed failure symptoms:**

- Repeating errors at the same positions across trials
- A **center bias** — when uncertain, the arm tended to move toward the middle of the workspace rather than the object's actual position (a regression-to-the-mean pattern common in imitation learning)
- The bias got **worse**, not better, with more training steps — consistent with overfitting to the more frequently-seen central/training positions

**[PICTURE NEEDED — "Fig 8/9/10. Exact Same evaluation, Inside-only evaluation, Outside evaluation"]:** the top-down + wrist camera stills from each of the three conditions, showing the localization (or lack of it) at each checkpoint.

For condition 2 (inside only), ACT's localization was comparable to condition 1. For condition 3 (outside workspace), ACT showed **no localization ability at all** for positions outside its training experience.

### 8.4 ACT vs. SmolVLA head-to-head (48-episode dataset, condition 1)

| Result             | ACT                                    | SmolVLA                                 |
| ------------------ | -------------------------------------- | --------------------------------------- |
| Front-region cells | High success                           | Consistent success                      |
| Rear-region cells  | Majority of failures concentrated here | Consistent success (occasional failure) |

**[PICTURE NEEDED — "Fig 5. Result of ACT and SmolVLA"]:** the two 4×6 grid maps (green/red) side by side, ACT vs SmolVLA, showing where each succeeded/failed.

**Observed behavioral difference at the grasp point:**

|                | ACT                                                                               | SmolVLA                                                                        |
| -------------- | --------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| Sequence       | Understands the reach → fails to localize the object → fails to grab              | Smooth continuous reach → pauses and adjusts its position → grabs successfully |
| Interpretation | Executes its trajectory ballistically; commits to a grasp regardless of alignment | Appears to detect misalignment and correct pose before committing to the grasp |

**[PICTURE NEEDED — "Fig 6/7. ACT vs SmolVLA Evaluation in Rear Square"]:** the paired top-down + wrist camera stills for a rear-region trial, one per policy, showing the different behavior at the moment of grasp.

### 8.5 What still needs to be filled in

| Metric                              | ACT        | SmolVLA    |
| ----------------------------------- | ---------- | ---------- |
| Inference time per action chunk     | **[TODO]** | **[TODO]** |
| Grasp success rate (not just reach) | **[TODO]** | **[TODO]** |

**Evaluation videos:** camera stills from evaluation runs were already captured for both policies (see Figs 6-10 referenced above). **[TODO: confirm whether full video recordings — not just stills — exist for these runs, and link/attach them here; if only stills were saved, note that as a limitation and record full video for any future evaluation runs.]**

---

## 9. Dataset Comparison

Beyond the ACT vs. SmolVLA comparison, this project investigated how varying the dataset and training conditions affects performance:

| Factor varied                           | What was compared                                                                                         | Result                                                                                                                                                                      |
| --------------------------------------- | --------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Spatial coverage of evaluation position | Condition 1 (in-dataset) vs. 2 (in-workspace, not in dataset) vs. 3 (outside workspace) — Section 8.2/8.3 | ACT's localization held up reasonably in condition 2 but broke down completely in condition 3 — the policy has no ability to generalize beyond the defined workspace at all |
| ACT training steps                      | 30k vs. 50k vs. 100k                                                                                      | More steps did **not** help — 30k generalized best across the grid, 100k was worst (overfitting to central/training positions)                                              |
| Policy architecture                     | ACT (from scratch) vs. SmolVLA (pretrained)                                                               | SmolVLA generalized better to rear/under-demonstrated regions within the same workspace; see Section 8.4                                                                    |

**Note on scope:** the above tests vary _where_ the object is evaluated (spatial coverage) and _how long_ a policy is trained, holding the dataset itself fixed at 48 episodes. The spec also calls for varying the dataset's construction directly — these were not yet run in this project:

| Factor to vary         | What to compare                                                                                    |
| ---------------------- | -------------------------------------------------------------------------------------------------- |
| Number of episodes     | e.g. train on a subset (24 vs. 48 episodes) — does performance degrade gracefully or drop sharply? |
| Camera placement       | shift or add a camera angle — does spatial generalization change?                                  |
| Camera synchronization | deliberately desynchronize frame timing — does this destabilize either policy?                     |

**[TODO: fill in if/when you run the episode-count, camera-placement, or camera-sync ablations]**

---

## 10. Discussion

- **Best-performing policy and why:** SmolVLA generalized more consistently across the grid, including rear regions where ACT mostly failed. The likely explanation is that SmolVLA's vision-language backbone is pretrained on a large external dataset of manipulation demonstrations, so the 48-episode dataset only has to adapt an already-competent visuomotor prior rather than build one from scratch. See Section 8.4 for the observed behavioral difference (ACT commits to a grasp ballistically; SmolVLA pauses and corrects its pose before grasping).
- **Most important dataset characteristic found:** spatial coverage of the training positions matters more than additional training steps — 48 episodes across 24 regions were not sufficient for ACT to learn a precise, generalizable object-location representation, and training ACT longer worsened rather than improved this (Section 8.3).
- **Observed failure modes:** ACT showed a center-bias / regression-to-mean pattern (defaulting toward the middle of the workspace when uncertain) and failed entirely to localize objects placed outside the training workspace. SmolVLA's failures, where they occurred, were concentrated in rear cells but were less frequent and did not show the same center bias.
- **Open problem:** Neither policy corrects itself _during_ execution in a designed way — both commit to a predicted action chunk and execute it before re-observing. SmolVLA's pause-and-adjust behavior near the grasp point looks like a step toward self-correction, but it appears to be an emergent side effect of pretraining rather than an explicit mechanism. Future work: can this kind of correction (detecting misalignment and adjusting before committing) be built as an explicit mechanism available even to smaller, from-scratch policies like ACT, without requiring more data or large-scale pretraining?
- **Future improvements:** more demonstrations with better spatial coverage (especially rear/edge regions), explicit closed-loop correction during execution, and a precise, identical grasp-success criterion (in addition to the reach-only criterion used in Section 8.1) to separate localization failures from grasp-execution failures.

---

## 11. References

- LeRobot Installation Guide: https://huggingface.co/docs/lerobot/en/installation
- LeRobot Imitation Learning Tutorial: https://huggingface.co/docs/lerobot/en/il_robots
- LeRobot Cameras Guide: https://huggingface.co/docs/lerobot/en/cameras
- ACT policy documentation: https://huggingface.co/docs/lerobot/en/act
- SmolVLA policy documentation: https://huggingface.co/docs/lerobot/en/smolvla
