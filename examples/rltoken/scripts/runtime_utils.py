#!/usr/bin/env python3
"""Shared runtime helpers for RLT example scripts."""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Any

import torch

from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.datasets.utils import build_dataset_frame
from lerobot.policies.smolvla.modeling_smolvla import pad_vector
from lerobot.policies.smolvla_rlt.configuration_smolvla_rlt import SmolVLARLTConfig
from lerobot.processor import AddBatchDimensionProcessorStep, PolicyProcessorPipeline
from lerobot.policies.utils import prepare_observation_for_inference
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE, OBS_STR

logger = logging.getLogger(__name__)


def parse_cameras_json(cameras_json: str) -> dict[str, Any]:
    """Parse a JSON camera config dict into LeRobot camera configs."""
    raw_configs = json.loads(cameras_json)
    configs: dict[str, Any] = {}
    for name, raw in raw_configs.items():
        camera_type = raw.get("type", "opencv")
        if camera_type == "opencv":
            configs[name] = OpenCVCameraConfig(
                index_or_path=raw["index_or_path"],
                fps=raw["fps"],
                width=raw["width"],
                height=raw["height"],
            )
        elif camera_type == "intelrealsense":
            configs[name] = RealSenseCameraConfig(
                serial_number_or_name=raw["serial_number_or_name"],
                fps=raw["fps"],
                width=raw["width"],
                height=raw["height"],
            )
        else:
            raise ValueError(f"Unsupported camera type '{camera_type}'.")
    return configs


def infer_default_teleop_type(robot_type: str) -> str:
    if robot_type == "nmini_follower":
        return "nmini_leader"
    if robot_type == "so101_follower":
        return "so101_leader"
    raise ValueError(f"Unsupported robot_type '{robot_type}'.")


def build_robot(robot_type: str, robot_port: str, cameras: dict[str, Any]):
    if robot_type == "nmini_follower":
        from lerobot.robots.nmini_follower import NMiniFollower, NMiniFollowerConfig

        return NMiniFollower(NMiniFollowerConfig(port=robot_port, cameras=cameras))
    if robot_type == "so101_follower":
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        return SO101Follower(SO101FollowerConfig(port=robot_port, cameras=cameras))
    raise ValueError(f"Unsupported robot_type '{robot_type}'.")


def build_teleoperator(teleop_type: str, teleop_port: str):
    if teleop_type == "nmini_leader":
        from lerobot.teleoperators.nmini_leader import NMiniLeader, NMiniLeaderConfig

        return NMiniLeader(NMiniLeaderConfig(port=teleop_port))
    if teleop_type == "so101_leader":
        from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

        return SO101Leader(SO101LeaderConfig(port=teleop_port))
    raise ValueError(f"Unsupported teleop_type '{teleop_type}'.")


def load_dataset_metadata(dataset_repo_id: str, dataset_root: str | None = None) -> LeRobotDatasetMetadata:
    return LeRobotDatasetMetadata(dataset_repo_id, root=dataset_root)


def load_policy_preprocessor(smolvla_path: str, device: str) -> PolicyProcessorPipeline[dict[str, Any], dict[str, Any]]:
    from lerobot.policies.smolvla import processor_smolvla as _processor_smolvla  # noqa: F401

    preprocessor = PolicyProcessorPipeline.from_pretrained(
        smolvla_path,
        config_filename="policy_preprocessor.json",
        overrides={"device_processor": {"device": device}},
    )
    preprocessor.steps = [
        step for step in preprocessor.steps if not isinstance(step, AddBatchDimensionProcessorStep)
    ]
    return preprocessor


def load_trusted_torch_checkpoint(
    checkpoint_path: str | Path,
    *,
    map_location: torch.device | str,
) -> dict[str, Any]:
    """Load a local checkpoint, falling back when PyTorch safe unpickling rejects repo enums.

    The RLT example checkpoints are produced locally by these scripts and may embed
    LeRobot enum values in their serialized config payload. PyTorch 2.6+ rejects
    those globals with ``weights_only=True`` unless they are explicitly allowlisted.
    """

    try:
        return torch.load(checkpoint_path, map_location=map_location, weights_only=True)
    except pickle.UnpicklingError as exc:
        logger.warning(
            "Safe checkpoint load failed for %s; retrying with weights_only=False because this is a trusted local file. Error: %s",
            checkpoint_path,
            exc,
        )
        return torch.load(checkpoint_path, map_location=map_location, weights_only=False)  # nosec B614


def configure_empty_cameras_for_dataset(smolvla_policy, dataset_features: dict[str, dict[str, Any]]) -> int:
    available_camera_count = sum(1 for ft in dataset_features.values() if ft["dtype"] in {"image", "video"})
    expected_camera_count = len(smolvla_policy.config.image_features)
    missing_camera_count = max(0, expected_camera_count - available_camera_count)
    smolvla_policy.config.empty_cameras = max(smolvla_policy.config.empty_cameras, missing_camera_count)
    return missing_camera_count


def build_policy_batch(
    observation: dict[str, Any],
    dataset_features: dict[str, dict[str, Any]],
    device: torch.device,
    preprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    task: str,
    robot_type: str,
) -> dict[str, torch.Tensor]:
    observation_frame = build_dataset_frame(dataset_features, observation, prefix=OBS_STR)
    observation_frame = prepare_observation_for_inference(
        observation_frame,
        device=device,
        task=task,
        robot_type=robot_type,
    )
    return preprocessor(observation_frame)


def make_rlt_config_from_stage1_checkpoint(
    stage1_ckpt: dict[str, Any],
    smolvla_policy,
    mode: str,
    **overrides,
) -> SmolVLARLTConfig:
    config_kwargs = dict(stage1_ckpt.get("config", {}))
    config_kwargs.update(
        {
            "mode": mode,
            "chunk_size": smolvla_policy.config.chunk_size,
            "vlm_hidden_dim": smolvla_policy.model.vlm_with_expert.config.text_config.hidden_size,
            "expert_hidden_dim": smolvla_policy.model.vlm_with_expert.expert_hidden_size,
            "input_features": smolvla_policy.config.input_features,
            "output_features": smolvla_policy.config.output_features,
        }
    )

    if smolvla_policy.config.action_feature is not None:
        config_kwargs["action_dim"] = smolvla_policy.config.action_feature.shape[0]
    if smolvla_policy.config.robot_state_feature is not None:
        config_kwargs["state_dim"] = smolvla_policy.config.robot_state_feature.shape[0]

    config_kwargs.update(overrides)
    return SmolVLARLTConfig(**config_kwargs)


@torch.no_grad()
def compute_reference_actions_and_rlt_state(
    batch: dict[str, torch.Tensor],
    smolvla_policy,
    encoder,
    rlt_config: SmolVLARLTConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    images, img_masks = smolvla_policy.prepare_images(batch)
    state_padded = smolvla_policy.prepare_state(batch)
    lang_tokens = batch[OBS_LANGUAGE_TOKENS]
    lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]

    ref_actions_full = smolvla_policy.model.sample_actions(
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state_padded,
    )
    ref_actions_full = ref_actions_full[:, :, : rlt_config.action_dim]
    ref_actions_sub = ref_actions_full[:, :: rlt_config.action_stride, :][:, : rlt_config.n_action_steps_rl, :]

    dummy_actions = pad_vector(ref_actions_full, rlt_config.max_action_dim)
    vlm_emb, expert_emb = smolvla_policy.model.extract_embeddings(
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state_padded,
        dummy_actions,
    )
    z_rl = encoder(vlm_emb.float(), expert_emb.float())

    state_raw = batch[OBS_STATE][:, -1, :] if batch[OBS_STATE].ndim > 2 else batch[OBS_STATE]
    state_rl = state_raw[:, : rlt_config.state_dim].float()
    return ref_actions_sub.float(), z_rl.float(), state_rl


def get_joint_names(robot) -> list[str]:
    return [key.removesuffix(".pos") for key in robot.action_features]


def action_dict_to_tensor(
    action_dict: dict[str, float],
    joint_names: list[str],
    device: torch.device | None = None,
) -> torch.Tensor:
    values = [float(action_dict[f"{joint}.pos"]) for joint in joint_names]
    return torch.tensor(values, dtype=torch.float32, device=device)


def tensor_to_robot_action(action_tensor: torch.Tensor, joint_names: list[str]) -> dict[str, float]:
    action_values = action_tensor.detach().cpu().tolist()
    return {f"{joint}.pos": float(value) for joint, value in zip(joint_names, action_values, strict=True)}
