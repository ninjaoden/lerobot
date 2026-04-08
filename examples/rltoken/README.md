# RL Token (RLT) Example for SmolVLA in LeRobot

This directory contains the example workflow to adapt the Physical Intelligence RL Token (RLT) method to SmolVLA inside LeRobot.

The implementation was ported from the `RL-Token-SmolVLA` repository and integrated into [`src/lerobot/policies/smolvla_rlt/`](../../src/lerobot/policies/smolvla_rlt).

## Current Status

- Stage 1 (`train_rlt_stage1.py`) has been run locally on an nmini-trained SmolVLA checkpoint.
- The local nmini workflow in this branch uses:
  - dataset repo: `user/nmini_pick`
  - local dataset snapshot: `~/.cache/huggingface/hub/datasets--user--nmini_pick/snapshots/0d2d6e3385ff03aa41a642700a1ccbc01b173024`
  - SmolVLA checkpoint: `checkpoints/smolvla_pick_place/`
  - Stage-1 checkpoint: `checkpoints/rlt_stage1/best_checkpoint.pt`
- In the local workspace used to prepare this README, the following paths were used:
  - `checkpoints/smolvla_pick_place/`
  - `checkpoints/rlt_stage1/best_checkpoint.pt`
- This only confirms that the Stage-1 script executes end to end. It does not yet validate that the learned `z_rl` representation or downstream RL behavior matches the paper.
- Stage 2 and deployment now accept `nmini_follower` and `nmini_leader`, but they are still example code paths and have not been hardware-validated end to end for `nmini` in this branch.

## Directory Layout

```text
examples/rltoken/
├── README.md
├── scripts/
│   ├── train_rlt_stage1.py
│   ├── train_rlt_stage2.py
│   └── run_rlt_inference.py
└── tests/
    └── test_smolvla_rlt.py
```

The policy implementation itself lives in:

- [`src/lerobot/policies/smolvla_rlt/configuration_smolvla_rlt.py`](../../src/lerobot/policies/smolvla_rlt/configuration_smolvla_rlt.py)
- [`src/lerobot/policies/smolvla_rlt/modeling_smolvla_rlt.py`](../../src/lerobot/policies/smolvla_rlt/modeling_smolvla_rlt.py)
- [`src/lerobot/policies/smolvla_rlt/processor_smolvla_rlt.py`](../../src/lerobot/policies/smolvla_rlt/processor_smolvla_rlt.py)

## Relation to the RL Token Paper

This branch preserves several core ideas from the paper:

- A frozen VLA backbone provides embeddings and reference action chunks.
- A learned 256-dimensional RL token `z_rl` is extracted from VLA embeddings.
- Stage 1 reconstructs the original VLA embeddings from `z_rl`.
- The RL actor is conditioned on `(z_rl, proprio, reference action chunk)`.
- Reference-action dropout is implemented (`ref_dropout=0.5` by default).
- The RL chunk length is set to `C=10`, shorter than SmolVLA's `H=50`.

However, this branch is not a paper-identical reproduction. Important differences are:

1. The base VLA is SmolVLA.
2. The robot/action setup is adapted to a single-arm LeRobot setting. The paper uses 14-dimensional bimanual actions at 50 Hz, while this branch defaults to 7-dimensional SO-101-style actions.
3. Stage 1 in the example workflow trains only the RL-token encoder/decoder on top of a frozen SmolVLA checkpoint. The paper also allows optional joint VLA fine-tuning during this stage.
4. The Stage-1 example keeps language tokens in the input pipeline, whereas the paper drops language embeddings during RL-token training for fixed-instruction tasks.
5. `examples/rltoken/scripts/train_rlt_stage2.py` is still an approximation of the paper rather than a faithful implementation of Algorithm 1:
   - it uses a simpler `reward + gamma * target_q` target instead of the paper's chunk-level `C`-step return,
   - it updates the actor from `action_mean` rather than sampled Gaussian actions,
   - it does not implement the paper's full critical-phase handoff workflow, asynchronous learner/rollout split, or final handoff predictor.
6. `examples/rltoken/scripts/run_rlt_inference.py` is a scaffold with placeholder robot-observation integration, not a validated deployment script.

One subtle point is that the reusable policy code in [`src/lerobot/policies/smolvla_rlt/modeling_smolvla_rlt.py`](../../src/lerobot/policies/smolvla_rlt/modeling_smolvla_rlt.py) is closer to the paper than the current Stage-2 example script: it already uses sampled actor actions and a chunk-discounted target in its helper losses. The example script has not yet been fully aligned to that policy code.

## Prerequisites

From the repository root:

```bash
pip install -e ".[smolvla,test]"
```

You will also need:

- a pretrained SmolVLA checkpoint,
- access to the demonstration dataset on Hugging Face,
- a working video backend for `LeRobotDataset` (`pyav` worked in the local `nmini` Stage-1 run).

## 0. Record the nmini Dataset

The local `user/nmini_pick` dataset used in this branch was recorded with:

```bash
lerobot-record \
  --robot.type=nmini_follower \
  --robot.port=/dev/ttyACM0 \
  --robot.id=nmini \
  --teleop.type=nmini_leader \
  --teleop.port=/dev/ttyACM1 \
  --teleop.id=nmini_leader \
  --robot.cameras="{
    front: {type: opencv, index_or_path: /dev/video4, width: 640, height: 480, fps: 30},
    wrist: {type: opencv, index_or_path: /dev/video7, width: 640, height: 480, fps: 30}
  }" \
  --display_data=true \
  --dataset.repo_id=user/nmini_pick \
  --dataset.single_task="Pick up the black masking tape and put it on the blue surface." \
  --dataset.episode_time_s=15 \
  --dataset.reset_time_s=20 \
  --dataset.num_episodes=50
```

Notes:

- The dataset metadata reports `robot_type: nmini_follower`, `fps: 30`, cameras `front` and `wrist`, and 7-dimensional state/action features.
- The `ttyACM*` assignments can change across reboots or re-plugs. Prefer stable `/dev/serial/by-id/...` paths when available.

## 1. Train or Prepare the Base SmolVLA Checkpoint

The local Stage-1 run used a SmolVLA checkpoint trained on `user/nmini_pick`.

Example base-policy training command:

```bash
lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=user/nmini_pick \
  --policy.repo_id=user/smolvla_nmini_pick \
  --batch_size=64 \
  --steps=200000 \
  --output_dir=checkpoints/smolvla_nmini_pick \
  --rename_map='{"observation.images.front": "observation.images.camera1","observation.images.wrist": "observation.images.camera2"}'
```

In the local workspace used for the confirmed Stage-1 run, a copied checkpoint was stored at `checkpoints/smolvla_pick_place/`, so the Stage-1 example below uses that path directly. If you keep the original training output directory name, pass that directory to `--smolvla_path` instead.

The SmolVLA checkpoint used here expects `observation.images.camera1`, `camera2`, and `camera3`, so the rename map above is required for `front` and `wrist`. At runtime, the policy preprocessor performs the same `front -> camera1` and `wrist -> camera2` rename automatically.

## 2. Stage 1: Train the RL Token Encoder/Decoder

The following smoke command has already been executed successfully in this branch on the `nmini` dataset:

```bash
python -u examples/rltoken/scripts/train_rlt_stage1.py \
  --smolvla_path checkpoints/smolvla_pick_place \
  --dataset_repo_id user/nmini_pick \
  --dataset_root /home/user/.cache/huggingface/hub/datasets--user--nmini_pick/snapshots/0d2d6e3385ff03aa41a642700a1ccbc01b173024 \
  --steps 1 \
  --batch_size 16 \
  --lr 1e-4 \
  --device cuda \
  --video_backend pyav \
  --num_workers 0 \
  --save_every 500 \
  --log_every 50 \
  --drop_language
```

Notes:

- The script loads the pretrained SmolVLA policy and freezes all of its parameters.
- It calls `extract_embeddings()` on SmolVLA to obtain the VLM prefix embeddings and expert suffix embeddings used by RLT.
- It automatically pads missing cameras with empty inputs if the dataset exposes fewer image streams than the SmolVLA checkpoint expects.
- Checkpoints are written to `checkpoints/rlt_stage1/`, including `best_checkpoint.pt`.
- In this branch, `--num_workers 0` is the configuration that was explicitly confirmed to run.

## 3. Stage 2: Online RL with Human Intervention

The Stage-2 script now accepts `nmini_follower` and `nmini_leader` directly. A concrete nmini command based on the local dataset and checkpoint layout is:

```bash
python examples/rltoken/scripts/train_rlt_stage2.py \
  --smolvla_path checkpoints/smolvla_pick_place \
  --rlt_checkpoint checkpoints/rlt_stage1/best_checkpoint.pt \
  --dataset_repo_id user/nmini_pick \
  --dataset_root /home/user/.cache/huggingface/hub/datasets--user--nmini_pick/snapshots/0d2d6e3385ff03aa41a642700a1ccbc01b173024 \
  --task "Pick up the black masking tape and put it on the blue surface." \
  --robot_type nmini_follower \
  --teleop_type nmini_leader \
  --follower_port /dev/ttyACM0 \
  --leader_port /dev/ttyACM1 \
  --robot_cameras '{"front":{"type":"opencv","index_or_path":"/dev/video4","width":640,"height":480,"fps":30},"wrist":{"type":"opencv","index_or_path":"/dev/video7","width":640,"height":480,"fps":30}}' \
  --fps 30 \
  --max_episodes 200 \
  --device cuda \
  --output_dir checkpoints/rlt_stage2_nmini
```

For an initial smoke run, reduce the rollout size first:

```bash
python examples/rltoken/scripts/train_rlt_stage2.py \
  --smolvla_path checkpoints/smolvla_pick_place \
  --rlt_checkpoint checkpoints/rlt_stage1/best_checkpoint.pt \
  --dataset_repo_id user/nmini_pick \
  --dataset_root /home/user/.cache/huggingface/hub/datasets--user--nmini_pick/snapshots/0d2d6e3385ff03aa41a642700a1ccbc01b173024 \
  --task "Pick up the black masking tape and put it on the blue surface." \
  --robot_type nmini_follower \
  --teleop_type nmini_leader \
  --follower_port /dev/ttyACM0 \
  --leader_port /dev/ttyACM1 \
  --robot_cameras '{"front":{"type":"opencv","index_or_path":"/dev/video4","width":640,"height":480,"fps":30},"wrist":{"type":"opencv","index_or_path":"/dev/video7","width":640,"height":480,"fps":30}}' \
  --fps 30 \
  --max_episodes 1 \
  --steps_per_episode 1 \
  --warmup_episodes 0 \
  --save_every 1 \
  --device cuda \
  --output_dir checkpoints/rlt_stage2_nmini_smoke
```

Important notes:

- `--robot_cameras` must be strict JSON. Unlike `lerobot-record`, unquoted keys and values will fail here because the script parses the argument with `json.loads()`.
- The camera keys in `--robot_cameras` should be `front` and `wrist`, not `camera1` and `camera2`. The policy preprocessor handles the rename to SmolVLA feature names.
- If your USB serial assignments move after reboot or re-plug, replace `/dev/ttyACM0` and `/dev/ttyACM1` with the current device nodes or, ideally, stable `/dev/serial/by-id/...` paths.
- Stage-2 episode rewards are entered interactively at the terminal as `y`, `n`, or `q` after each episode.
- The script has not been verified end to end on real `nmini` hardware in this branch.
- As described above, the current example script is not yet fully aligned with the paper's Stage-2 algorithm.

One practical note: the Stage-1 and Stage-2 checkpoints in this example workflow are local files created by these scripts. On PyTorch 2.6+, the helper code now falls back to `weights_only=False` when safe loading rejects serialized LeRobot enums in those trusted local checkpoints.

## 4. Inference / Deployment

`examples/rltoken/scripts/run_rlt_inference.py` follows the same dataset, robot, and camera assumptions as Stage 2. A matching nmini invocation is:

```bash
python examples/rltoken/scripts/run_rlt_inference.py \
  --smolvla_path checkpoints/smolvla_pick_place \
  --rlt_checkpoint checkpoints/rlt_stage1/best_checkpoint.pt \
  --actor_checkpoint checkpoints/rlt_stage2_nmini/final_checkpoint.pt \
  --dataset_repo_id user/nmini_pick \
  --dataset_root /home/user/.cache/huggingface/hub/datasets--user--nmini_pick/snapshots/0d2d6e3385ff03aa41a642700a1ccbc01b173024 \
  --task "Pick up the black masking tape and put it on the blue surface." \
  --robot_type nmini_follower \
  --robot_port /dev/ttyACM0 \
  --robot_cameras '{"front":{"type":"opencv","index_or_path":"/dev/video4","width":640,"height":480,"fps":30},"wrist":{"type":"opencv","index_or_path":"/dev/video7","width":640,"height":480,"fps":30}}' \
  --fps 30 \
  --device cuda
```

The intended control flow is:

1. load frozen SmolVLA,
2. load the Stage-1 RL-token encoder,
3. load the Stage-2 actor,
4. compute VLA reference actions plus `z_rl`,
5. refine the reference chunk with the actor,
6. send the refined action to the robot.

As with Stage 2, this script still depends on real hardware validation and should be treated as a bring-up scaffold rather than a fully verified deployment path.

## What to Verify Before Claiming Paper Fidelity

Before describing this branch as a faithful RLT reproduction, verify or implement the following:

1. Align the Stage-2 example script with the chunk-level target and sampled Gaussian actor used by the paper.
2. Decide whether Stage 1 should continue to use language tokens, or explicitly drop language embeddings for fixed-instruction tasks.
3. Decide whether to add the paper's optional joint VLA fine-tuning term during Stage 1.
4. Implement the paper's critical-phase handoff logic and, if needed, the final handoff predictor for autonomous switching.
5. Confirm replay semantics for human intervention transitions, especially how reference actions are replaced or reused.

## References

- RL Token paper: <https://pi.website/research/rlt>
- Original porting reference: `RL-Token-SmolVLA/README.md`
- SmolVLA policy code in this repo: [`src/lerobot/policies/smolvla/`](../../src/lerobot/policies/smolvla)
