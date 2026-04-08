#!/usr/bin/env python3
"""Run a trained RLT actor on a real robot."""

from __future__ import annotations

import argparse
import logging
import signal
import time
from pathlib import Path
import torch

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.smolvla_rlt.modeling_smolvla_rlt import SmolVLARLTPolicy

from runtime_utils import (
    build_policy_batch,
    build_robot,
    compute_reference_actions_and_rlt_state,
    configure_empty_cameras_for_dataset,
    get_joint_names,
    load_dataset_metadata,
    load_policy_preprocessor,
    load_trusted_torch_checkpoint,
    make_rlt_config_from_stage1_checkpoint,
    parse_cameras_json,
    tensor_to_robot_action,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SHUTDOWN = False


def signal_handler(sig, frame):
    del sig, frame
    global SHUTDOWN
    logger.info("Shutdown signal received.")
    SHUTDOWN = True


signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)


def parse_args():
    parser = argparse.ArgumentParser(description="Run RLT inference on a real robot")
    parser.add_argument("--smolvla_path", type=str, required=True)
    parser.add_argument("--rlt_checkpoint", type=str, required=True,
                        help="Stage 1 encoder checkpoint")
    parser.add_argument("--actor_checkpoint", type=str, required=True,
                        help="Stage 2 actor checkpoint")
    parser.add_argument("--dataset_repo_id", type=str, required=True,
                        help="Dataset repo id used for preprocessing")
    parser.add_argument("--dataset_root", type=str, default=None,
                        help="Optional local LeRobot dataset root")
    parser.add_argument("--task", type=str, default="pick up the block")
    parser.add_argument("--duration", type=float, default=60.0,
                        help="Maximum duration in seconds")
    parser.add_argument("--robot_port", type=str, required=True)
    parser.add_argument("--robot_type", type=str, default=None,
                        choices=["nmini_follower", "so101_follower"],
                        help="Robot type; defaults to dataset robot_type")
    parser.add_argument("--robot_cameras", type=str, required=True,
                        help="JSON object mapping camera names to LeRobot camera configs")
    parser.add_argument("--fps", type=float, default=None,
                        help="Control frequency; defaults to dataset fps")
    parser.add_argument("--base_policy_chunks_before_rl", type=int, default=0,
                        help="Run frozen SmolVLA before handing off to the actor")
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


@torch.no_grad()
def build_context(
    observation: dict[str, object],
    *,
    dataset_features: dict[str, dict[str, object]],
    preprocessor,
    smolvla_policy: SmolVLAPolicy,
    rlt_policy: SmolVLARLTPolicy,
    rlt_config,
    task: str,
    robot_type: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch = build_policy_batch(
        observation=observation,
        dataset_features=dataset_features,
        device=device,
        preprocessor=preprocessor,
        task=task,
        robot_type=robot_type,
    )
    return compute_reference_actions_and_rlt_state(
        batch=batch,
        smolvla_policy=smolvla_policy,
        encoder=rlt_policy.rlt_encoder,
        rlt_config=rlt_config,
    )


def main():
    global SHUTDOWN
    args = parse_args()
    device = torch.device(args.device)

    dataset_meta = load_dataset_metadata(args.dataset_repo_id, args.dataset_root)
    robot_type = args.robot_type or dataset_meta.robot_type
    if robot_type is None:
        raise ValueError("robot_type is missing from both the dataset metadata and CLI args.")
    control_fps = args.fps or dataset_meta.fps
    target_dt = 1.0 / control_fps

    logger.info("Loading SmolVLA from %s...", args.smolvla_path)
    smolvla_policy = SmolVLAPolicy.from_pretrained(pretrained_name_or_path=args.smolvla_path)
    smolvla_policy.to(device)
    smolvla_policy.eval()
    for param in smolvla_policy.parameters():
        param.requires_grad = False

    missing_camera_count = configure_empty_cameras_for_dataset(smolvla_policy, dataset_meta.features)
    if missing_camera_count > 0:
        logger.info(
            "Padding %s missing camera streams to match SmolVLA input expectations.",
            missing_camera_count,
        )

    preprocessor = load_policy_preprocessor(args.smolvla_path, args.device)

    stage1_ckpt = load_trusted_torch_checkpoint(args.rlt_checkpoint, map_location=device)
    rlt_config = make_rlt_config_from_stage1_checkpoint(
        stage1_ckpt,
        smolvla_policy,
        mode="inference",
        smolvla_pretrained_path=args.smolvla_path,
    )
    rlt_policy = SmolVLARLTPolicy(rlt_config).to(device)
    rlt_policy.rlt_encoder.load_state_dict(stage1_ckpt["encoder_state_dict"])
    rlt_policy.rlt_encoder.eval()
    for param in rlt_policy.rlt_encoder.parameters():
        param.requires_grad = False

    actor_ckpt = load_trusted_torch_checkpoint(args.actor_checkpoint, map_location=device)
    rlt_policy.actor.load_state_dict(actor_ckpt["actor_state_dict"])
    rlt_policy.actor.eval()

    cameras = parse_cameras_json(args.robot_cameras)
    robot = build_robot(robot_type, args.robot_port, cameras)
    robot.connect()
    logger.info("Robot connected.")

    action_joint_names = get_joint_names(robot)[: rlt_config.action_dim]
    start_time = time.perf_counter()
    chunk_idx = 0

    try:
        while not SHUTDOWN:
            loop_elapsed = time.perf_counter() - start_time
            if loop_elapsed >= args.duration:
                logger.info("Duration limit reached.")
                break

            observation = robot.get_observation()
            ref_actions_sub, z_rl, state_rl = build_context(
                observation,
                dataset_features=dataset_meta.features,
                preprocessor=preprocessor,
                smolvla_policy=smolvla_policy,
                rlt_policy=rlt_policy,
                rlt_config=rlt_config,
                task=args.task,
                robot_type=robot_type,
                device=device,
            )

            if chunk_idx < args.base_policy_chunks_before_rl:
                action_chunk = ref_actions_sub
                action_source = "VLA"
            else:
                action_chunk, _ = rlt_policy.actor(z_rl, state_rl, ref_actions_sub)
                action_source = "ACTOR"

            for step_idx in range(action_chunk.shape[1]):
                if SHUTDOWN:
                    break
                if time.perf_counter() - start_time >= args.duration:
                    SHUTDOWN = True
                    break

                step_start = time.perf_counter()
                action = action_chunk[0, step_idx]
                robot.send_action(tensor_to_robot_action(action, action_joint_names))

                sleep_time = max(0.0, target_dt - (time.perf_counter() - step_start))
                if sleep_time > 0:
                    time.sleep(sleep_time)

            chunk_idx += 1
            if chunk_idx % 5 == 0:
                logger.info("Chunk %s | Source: %s | Elapsed: %.1fs", chunk_idx, action_source, loop_elapsed)
    finally:
        try:
            robot.disconnect()
        except Exception:
            pass

    total_time = time.perf_counter() - start_time
    logger.info("Inference complete. Ran for %.1fs (%s chunks).", total_time, chunk_idx)


if __name__ == "__main__":
    main()
