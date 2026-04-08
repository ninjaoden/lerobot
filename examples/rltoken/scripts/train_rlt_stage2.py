#!/usr/bin/env python3
"""Stage 2: Online RL Token training with chunked replay semantics."""

from __future__ import annotations

import argparse
import json
import logging
import random
import signal
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.smolvla_rlt.modeling_smolvla_rlt import SmolVLARLTPolicy

from runtime_utils import (
    action_dict_to_tensor,
    build_policy_batch,
    build_robot,
    build_teleoperator,
    compute_reference_actions_and_rlt_state,
    configure_empty_cameras_for_dataset,
    get_joint_names,
    infer_default_teleop_type,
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
    logger.info("Shutdown signal received. Finishing the current chunk.")
    SHUTDOWN = True


signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)


@dataclass
class Transition:
    z_rl: np.ndarray
    state: np.ndarray
    actions: np.ndarray
    ref_actions: np.ndarray
    reward: float
    next_z_rl: np.ndarray
    next_state: np.ndarray
    next_ref_actions: np.ndarray
    done: float
    is_intervention: bool = False


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def add(self, transition: Transition) -> None:
        self.buffer.append(transition)

    def sample(self, batch_size: int) -> dict[str, torch.Tensor]:
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        return {
            "z_rl": torch.tensor(np.stack([t.z_rl for t in batch]), dtype=torch.float32),
            "state": torch.tensor(np.stack([t.state for t in batch]), dtype=torch.float32),
            "actions": torch.tensor(np.stack([t.actions for t in batch]), dtype=torch.float32),
            "ref_actions": torch.tensor(np.stack([t.ref_actions for t in batch]), dtype=torch.float32),
            "rewards": torch.tensor([[t.reward] for t in batch], dtype=torch.float32),
            "next_z_rl": torch.tensor(np.stack([t.next_z_rl for t in batch]), dtype=torch.float32),
            "next_state": torch.tensor(np.stack([t.next_state for t in batch]), dtype=torch.float32),
            "next_ref_actions": torch.tensor(
                np.stack([t.next_ref_actions for t in batch]), dtype=torch.float32
            ),
            "dones": torch.tensor([[t.done] for t in batch], dtype=torch.float32),
            "is_intervention": torch.tensor(
                [[float(t.is_intervention)] for t in batch], dtype=torch.float32
            ),
        }

    @property
    def intervention_count(self) -> int:
        return sum(1 for t in self.buffer if t.is_intervention)

    def __len__(self) -> int:
        return len(self.buffer)


class InterventionDetector:
    """Detect sustained motion on the leader arm."""

    def __init__(
        self,
        monitored_keys: list[str],
        threshold_degrees: float = 3.0,
        confirmation_frames: int = 2,
        release_frames: int = 5,
    ):
        self.monitored_keys = monitored_keys
        self.threshold = threshold_degrees
        self.confirmation_frames = confirmation_frames
        self.release_frames = release_frames
        self._prev_positions: dict[str, float] | None = None
        self._active_count = 0
        self._inactive_count = 0
        self._is_intervening = False

    def update(self, leader_positions: dict[str, float]) -> bool:
        if self._prev_positions is None:
            self._prev_positions = dict(leader_positions)
            return False

        motion_detected = False
        for key in self.monitored_keys:
            if key in leader_positions and key in self._prev_positions:
                delta = abs(leader_positions[key] - self._prev_positions[key])
                if delta > self.threshold:
                    motion_detected = True
                    break

        self._prev_positions = dict(leader_positions)

        if motion_detected:
            self._active_count += 1
            self._inactive_count = 0
            if self._active_count >= self.confirmation_frames:
                if not self._is_intervening:
                    logger.info("  >> Intervention detected")
                self._is_intervening = True
        else:
            self._inactive_count += 1
            self._active_count = 0
            if self._inactive_count >= self.release_frames:
                if self._is_intervening:
                    logger.info("  >> Intervention released")
                self._is_intervening = False

        return self._is_intervening

    def reset(self) -> None:
        self._prev_positions = None
        self._active_count = 0
        self._inactive_count = 0
        self._is_intervening = False


def get_human_reward(had_intervention: bool) -> tuple[float, bool]:
    if had_intervention:
        logger.info("  Episode had human intervention. Requesting explicit success/fail label.")

    while True:
        response = input("\n>>> Episode result [y=success / n=failure / q=quit]: ").strip().lower()
        if response in {"y", "yes", "1"}:
            return 1.0, True
        if response in {"n", "no", "0"}:
            return 0.0, True
        if response in {"q", "quit"}:
            return 0.0, False
        print("  Please enter 'y', 'n', or 'q'.")


def parse_args():
    parser = argparse.ArgumentParser(description="RLT Stage 2: chunked online RL with intervention")
    parser.add_argument("--smolvla_path", type=str, required=True,
                        help="Path to pretrained SmolVLA checkpoint")
    parser.add_argument("--rlt_checkpoint", type=str, required=True,
                        help="Path to Stage 1 encoder checkpoint")
    parser.add_argument("--dataset_repo_id", type=str, required=True,
                        help="Dataset repo id used for SmolVLA / RLT preprocessing")
    parser.add_argument("--dataset_root", type=str, default=None,
                        help="Optional local LeRobot dataset root")
    parser.add_argument("--task", type=str, default="pick up the block",
                        help="Task description for the VLA")
    parser.add_argument("--follower_port", type=str, required=True,
                        help="Follower robot serial port")
    parser.add_argument("--leader_port", type=str, required=True,
                        help="Leader teleoperator serial port")
    parser.add_argument("--robot_type", type=str, default=None,
                        choices=["nmini_follower", "so101_follower"],
                        help="Robot type; defaults to the dataset robot_type")
    parser.add_argument("--teleop_type", type=str, default=None,
                        choices=["nmini_leader", "so101_leader"],
                        help="Teleoperator type; defaults from robot_type")
    parser.add_argument("--robot_cameras", type=str, required=True,
                        help="JSON object mapping camera names to LeRobot camera configs")
    parser.add_argument("--fps", type=float, default=None,
                        help="Control frequency; defaults to dataset fps")
    parser.add_argument("--max_episodes", type=int, default=200)
    parser.add_argument("--steps_per_episode", type=int, default=50,
                        help="Maximum number of action chunks per episode")
    parser.add_argument("--base_policy_chunks_before_rl", type=int, default=0,
                        help="Run frozen SmolVLA for this many chunks before handing off to RLT")
    parser.add_argument("--warmup_episodes", type=int, default=5,
                        help="Episodes of VLA-only rollout before actor updates begin")
    parser.add_argument("--output_dir", type=str, default="checkpoints/rlt_stage2")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--actor_lr", type=float, default=3e-4)
    parser.add_argument("--critic_lr", type=float, default=3e-4)
    parser.add_argument("--utd_ratio", type=int, default=5)
    parser.add_argument("--critic_per_actor", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--bc_weight", type=float, default=0.1)
    parser.add_argument("--target_tau", type=float, default=0.005)
    parser.add_argument("--buffer_capacity", type=int, default=100_000)
    parser.add_argument("--save_every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--intervention_threshold", type=float, default=3.0)
    parser.add_argument("--intervention_confirmation_frames", type=int, default=2)
    parser.add_argument("--intervention_release_frames", type=int, default=5)
    return parser.parse_args()


@torch.no_grad()
def get_policy_context(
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


def execute_action_chunk(
    *,
    follower,
    leader,
    action_chunk: torch.Tensor,
    action_joint_names: list[str],
    intervention_detector: InterventionDetector,
    target_dt: float,
) -> tuple[torch.Tensor, bool, int, bool]:
    executed_steps: list[torch.Tensor] = []
    had_intervention = False
    intervention_steps = 0

    for step_idx in range(action_chunk.shape[1]):
        if SHUTDOWN:
            return torch.empty(0), had_intervention, intervention_steps, False

        loop_start = time.perf_counter()
        leader_action = leader.get_action()
        is_intervening = intervention_detector.update(leader_action)

        if is_intervening:
            executed_step = action_dict_to_tensor(
                leader_action,
                action_joint_names,
                device=action_chunk.device,
            )[: action_chunk.shape[-1]]
            had_intervention = True
            intervention_steps += 1
        else:
            executed_step = action_chunk[0, step_idx]

        follower.send_action(tensor_to_robot_action(executed_step, action_joint_names))
        executed_steps.append(executed_step.detach().clone())

        sleep_time = max(0.0, target_dt - (time.perf_counter() - loop_start))
        if sleep_time > 0:
            time.sleep(sleep_time)

    return torch.stack(executed_steps, dim=0).unsqueeze(0), had_intervention, intervention_steps, True


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    dataset_meta = load_dataset_metadata(args.dataset_repo_id, args.dataset_root)
    robot_type = args.robot_type or dataset_meta.robot_type
    if robot_type is None:
        raise ValueError("robot_type is missing from both the dataset metadata and CLI args.")
    teleop_type = args.teleop_type or infer_default_teleop_type(robot_type)
    control_fps = args.fps or dataset_meta.fps
    target_dt = 1.0 / control_fps

    logger.info("Device: %s", device)
    logger.info("Dataset: %s (root=%s)", args.dataset_repo_id, args.dataset_root or dataset_meta.root)
    logger.info("Robot type: %s | Teleop type: %s | FPS: %.1f", robot_type, teleop_type, control_fps)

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

    logger.info("Loading Stage 1 checkpoint from %s...", args.rlt_checkpoint)
    stage1_ckpt = load_trusted_torch_checkpoint(args.rlt_checkpoint, map_location=device)
    rlt_config = make_rlt_config_from_stage1_checkpoint(
        stage1_ckpt,
        smolvla_policy,
        mode="online_rl",
        discount=args.discount,
        bc_weight=args.bc_weight,
        target_tau=args.target_tau,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        rl_batch_size=args.batch_size,
        utd_ratio=args.utd_ratio,
        critic_per_actor=args.critic_per_actor,
        replay_buffer_capacity=args.buffer_capacity,
        smolvla_pretrained_path=args.smolvla_path,
    )
    rlt_policy = SmolVLARLTPolicy(rlt_config).to(device)
    rlt_policy.rlt_encoder.load_state_dict(stage1_ckpt["encoder_state_dict"])
    rlt_policy.rlt_encoder.eval()
    for param in rlt_policy.rlt_encoder.parameters():
        param.requires_grad = False

    actor_optimizer = torch.optim.Adam(rlt_policy.actor.parameters(), lr=args.actor_lr)
    critic_optimizer = torch.optim.Adam(rlt_policy.critic.parameters(), lr=args.critic_lr)

    buffer = ReplayBuffer(args.buffer_capacity)

    cameras = parse_cameras_json(args.robot_cameras)
    follower = build_robot(robot_type, args.follower_port, cameras)
    leader = build_teleoperator(teleop_type, args.leader_port)

    logger.info("Connecting to robot and teleoperator...")
    follower.connect()
    leader.connect()
    logger.info("Hardware connected.")

    action_joint_names = get_joint_names(follower)[: rlt_config.action_dim]
    monitored_keys = [
        f"{joint}.pos"
        for joint in action_joint_names
        if "gripper" not in joint and "finger" not in joint
    ]
    intervention_detector = InterventionDetector(
        monitored_keys=monitored_keys,
        threshold_degrees=args.intervention_threshold,
        confirmation_frames=args.intervention_confirmation_frames,
        release_frames=args.intervention_release_frames,
    )

    episode_rewards: list[float] = []
    episode_interventions: list[int] = []
    total_updates = 0

    logger.info("Starting online RL for %s episodes.", args.max_episodes)
    logger.info("Warmup episodes: %s | Base-policy chunks before RL: %s",
                args.warmup_episodes, args.base_policy_chunks_before_rl)

    try:
        for episode in range(1, args.max_episodes + 1):
            if SHUTDOWN:
                break

            logger.info("\n%s", "=" * 64)
            logger.info("Episode %s/%s", episode, args.max_episodes)
            logger.info("%s", "=" * 64)

            intervention_detector.reset()
            episode_transitions: list[Transition] = []
            episode_had_intervention = False
            intervention_steps = 0

            for chunk_idx in range(args.steps_per_episode):
                if SHUTDOWN:
                    break

                observation = follower.get_observation()
                ref_actions_sub, z_rl, state_rl = get_policy_context(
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

                after_handoff = chunk_idx >= args.base_policy_chunks_before_rl
                collect_transition = after_handoff

                if not after_handoff:
                    planned_chunk = ref_actions_sub
                    action_source = "VLA-BASE"
                elif episode <= args.warmup_episodes:
                    planned_chunk = ref_actions_sub
                    action_source = "VLA-WARMUP"
                else:
                    planned_chunk, _, _ = rlt_policy.actor.sample(z_rl, state_rl, ref_actions_sub)
                    action_source = "ACTOR"

                executed_chunk, chunk_had_intervention, chunk_intervention_steps, completed_chunk = (
                    execute_action_chunk(
                        follower=follower,
                        leader=leader,
                        action_chunk=planned_chunk,
                        action_joint_names=action_joint_names,
                        intervention_detector=intervention_detector,
                        target_dt=target_dt,
                    )
                )

                episode_had_intervention = episode_had_intervention or chunk_had_intervention
                intervention_steps += chunk_intervention_steps

                if not completed_chunk:
                    logger.info("Chunk interrupted before completion. Ending episode early.")
                    break

                next_observation = follower.get_observation()
                next_ref_actions, next_z_rl, next_state_rl = get_policy_context(
                    next_observation,
                    dataset_features=dataset_meta.features,
                    preprocessor=preprocessor,
                    smolvla_policy=smolvla_policy,
                    rlt_policy=rlt_policy,
                    rlt_config=rlt_config,
                    task=args.task,
                    robot_type=robot_type,
                    device=device,
                )

                if collect_transition:
                    stored_ref_actions = executed_chunk if chunk_had_intervention else ref_actions_sub
                    episode_transitions.append(
                        Transition(
                            z_rl=z_rl.squeeze(0).detach().cpu().numpy(),
                            state=state_rl.squeeze(0).detach().cpu().numpy(),
                            actions=executed_chunk.squeeze(0).detach().cpu().numpy(),
                            ref_actions=stored_ref_actions.squeeze(0).detach().cpu().numpy(),
                            reward=0.0,
                            next_z_rl=next_z_rl.squeeze(0).detach().cpu().numpy(),
                            next_state=next_state_rl.squeeze(0).detach().cpu().numpy(),
                            next_ref_actions=next_ref_actions.squeeze(0).detach().cpu().numpy(),
                            done=0.0,
                            is_intervention=chunk_had_intervention,
                        )
                    )

                if chunk_idx % 5 == 0:
                    logger.info(
                        "  Chunk %s/%s | Source: %s | Collected: %s | Interventions so far: %s",
                        chunk_idx + 1,
                        args.steps_per_episode,
                        action_source,
                        len(episode_transitions),
                        intervention_steps,
                    )

            reward, should_continue = get_human_reward(episode_had_intervention)

            for idx, transition in enumerate(episode_transitions):
                is_terminal = idx == len(episode_transitions) - 1
                transition.done = 1.0 if is_terminal else 0.0
                transition.reward = reward if is_terminal else 0.0
                buffer.add(transition)

            episode_rewards.append(reward)
            episode_interventions.append(intervention_steps)

            if episode > args.warmup_episodes and len(buffer) >= args.batch_size:
                n_updates = args.utd_ratio * max(1, len(episode_transitions))
                logger.info("  Running %s RL updates...", n_updates)
                last_critic_result = None
                last_actor_result = None

                for update_idx in range(n_updates):
                    batch = {key: value.to(device) for key, value in buffer.sample(args.batch_size).items()}

                    critic_result = rlt_policy.forward_critic_loss(
                        z_rl=batch["z_rl"],
                        state=batch["state"],
                        actions=batch["actions"],
                        rewards=batch["rewards"],
                        next_z_rl=batch["next_z_rl"],
                        next_state=batch["next_state"],
                        next_ref_actions=batch["next_ref_actions"],
                        dones=batch["dones"],
                    )
                    critic_optimizer.zero_grad()
                    critic_result["critic_loss"].backward()
                    torch.nn.utils.clip_grad_norm_(rlt_policy.critic.parameters(), rlt_config.clip_grad_norm)
                    critic_optimizer.step()
                    last_critic_result = critic_result

                    if update_idx % args.critic_per_actor == 0:
                        actor_result = rlt_policy.forward_actor_loss(
                            z_rl=batch["z_rl"],
                            state=batch["state"],
                            ref_actions=batch["ref_actions"],
                            bc_target=batch["ref_actions"],
                        )
                        actor_optimizer.zero_grad()
                        actor_result["actor_loss"].backward()
                        torch.nn.utils.clip_grad_norm_(rlt_policy.actor.parameters(), rlt_config.clip_grad_norm)
                        actor_optimizer.step()
                        last_actor_result = actor_result

                    rlt_policy.update_target_critic()
                    total_updates += 1

                if last_critic_result is not None:
                    logger.info(
                        "  Updates complete | Critic: %.4f | Q1: %.4f | Actor: %s",
                        last_critic_result["critic_loss"].item(),
                        last_critic_result["q1_mean"].item(),
                        "n/a" if last_actor_result is None else f"{last_actor_result['actor_loss'].item():.4f}",
                    )

            recent_rewards = episode_rewards[-20:]
            success_rate = sum(recent_rewards) / len(recent_rewards)
            recent_interventions = episode_interventions[-20:]
            avg_interventions = sum(recent_interventions) / len(recent_interventions)
            logger.info(
                "  Episode %s | Reward: %.1f | Interventions: %s | Success (last 20): %.0f%% | "
                "Avg interventions (last 20): %.1f | Buffer: %s (%s human) | Updates: %s",
                episode,
                reward,
                intervention_steps,
                success_rate * 100.0,
                avg_interventions,
                len(buffer),
                buffer.intervention_count,
                total_updates,
            )

            if episode % args.save_every == 0:
                checkpoint = {
                    "episode": episode,
                    "actor_state_dict": rlt_policy.actor.state_dict(),
                    "critic_state_dict": rlt_policy.critic.state_dict(),
                    "critic_target_state_dict": rlt_policy.critic_target.state_dict(),
                    "actor_optimizer": actor_optimizer.state_dict(),
                    "critic_optimizer": critic_optimizer.state_dict(),
                    "config": asdict(rlt_config),
                    "episode_rewards": episode_rewards,
                    "episode_interventions": episode_interventions,
                    "total_updates": total_updates,
                }
                checkpoint_path = output_dir / f"checkpoint_ep{episode}.pt"
                torch.save(checkpoint, checkpoint_path)
                logger.info("  Saved checkpoint: %s", checkpoint_path)

            if not should_continue:
                logger.info("User requested quit.")
                break
    finally:
        logger.info("\nDisconnecting hardware...")
        try:
            follower.disconnect()
        except Exception:
            pass
        try:
            leader.disconnect()
        except Exception:
            pass

    final_checkpoint = {
        "actor_state_dict": rlt_policy.actor.state_dict(),
        "critic_state_dict": rlt_policy.critic.state_dict(),
        "critic_target_state_dict": rlt_policy.critic_target.state_dict(),
        "config": asdict(rlt_config),
        "episode_rewards": episode_rewards,
        "episode_interventions": episode_interventions,
        "total_updates": total_updates,
    }
    torch.save(final_checkpoint, output_dir / "final_checkpoint.pt")

    with open(output_dir / "training_log.json", "w") as f:
        json.dump(
            {
                "episode_rewards": episode_rewards,
                "episode_interventions": episode_interventions,
                "total_updates": total_updates,
            },
            f,
            indent=2,
        )

    logger.info("\nTraining complete.")
    logger.info("  Episodes: %s", len(episode_rewards))
    logger.info("  Total updates: %s", total_updates)
    logger.info("  Total intervention steps: %s", sum(episode_interventions))
    logger.info("  Checkpoints: %s", output_dir)


if __name__ == "__main__":
    main()
