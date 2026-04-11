#!/usr/bin/env python3
"""Stage 1: Offline RLT Encoder-Decoder Training.

Trains the RLT encoder and decoder on demonstration data to learn a compact
z_rl representation from frozen SmolVLA embeddings.

Usage:
    python scripts/train_rlt_stage1.py \
        --smolvla_path lerobot/smolvla_base \
        --dataset_repo_id <USER>/svla_so101_pick_place \
        --output_dir checkpoints/rlt_stage1 \
        --steps 5000 \
        --batch_size 16 \
        --device cuda

Hardware: Single GPU (RunPod H100 or M4 Pro MPS)
"""

import argparse
import json
import logging
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from runtime_utils import (
    configure_empty_cameras_for_dataset,
    load_policy_preprocessor,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="RLT Stage 1: Encoder-Decoder Training")
    parser.add_argument("--smolvla_path", type=str, required=True,
                        help="Path to pretrained SmolVLA checkpoint")
    parser.add_argument("--dataset_repo_id", type=str, required=True,
                        help="HuggingFace dataset repo ID for demo data")
    parser.add_argument("--dataset_root", type=str, default=None,
                        help="Optional local LeRobot dataset root")
    parser.add_argument("--output_dir", type=str, default="checkpoints/rlt_stage1")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup_steps", type=int, default=200)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--video_backend", type=str, default="auto",
                        choices=["auto", "torchcodec", "pyav", "video_reader"],
                        help="Video decoder backend for LeRobotDataset")
    parser.add_argument("--num_workers", type=int, default=0,
                        help="DataLoader workers. Use 0 for pyav stability.")
    parser.add_argument("--save_every", type=int, default=500)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--drop_language", action="store_true",
                        help="Zero the language attention mask during Stage 1 to match the paper's fixed-instruction setup")
    parser.add_argument("--wandb_enable", action="store_true",
                        help="Log Stage 1 training metrics to Weights & Biases")
    parser.add_argument("--wandb_project", type=str, default="rltoken",
                        help="Weights & Biases project name")
    parser.add_argument("--wandb_entity", type=str, default=None,
                        help="Optional Weights & Biases entity/team")
    parser.add_argument("--wandb_run_name", type=str, default=None,
                        help="Optional Weights & Biases run name")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    wandb_run = None
    logger.info("Stage1 starting")
    logger.info(f"Device: {device}")

    # ── Load frozen SmolVLA ─────────────────────────────────────────────
    logger.info(f"Loading SmolVLA from {args.smolvla_path}...")
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    smolvla_policy = SmolVLAPolicy.from_pretrained(pretrained_name_or_path=args.smolvla_path)
    smolvla_policy.to(device)
    smolvla_policy.eval()
    for p in smolvla_policy.parameters():
        p.requires_grad = False
    vla_model = smolvla_policy.model
    logger.info("SmolVLA loaded and frozen.")

    preprocessor = load_policy_preprocessor(args.smolvla_path, args.device)
    logger.info("Loaded SmolVLA preprocessor for rename/tokenize/normalize steps.")

    # ── Create RLT encoder + decoder ────────────────────────────────────
    from lerobot.policies.smolvla_rlt.configuration_smolvla_rlt import SmolVLARLTConfig
    from lerobot.policies.smolvla_rlt.modeling_smolvla_rlt import RLTokenDecoder, RLTokenEncoder

    robot_state_feature = smolvla_policy.config.robot_state_feature
    action_feature = smolvla_policy.config.action_feature
    rlt_config = SmolVLARLTConfig(
        mode="rlt_training",
        chunk_size=smolvla_policy.config.chunk_size,
        vlm_hidden_dim=vla_model.vlm_with_expert.config.text_config.hidden_size,
        expert_hidden_dim=vla_model.vlm_with_expert.expert_hidden_size,
        rlt_lr=args.lr,
        rlt_warmup_steps=args.warmup_steps,
        rlt_total_steps=args.steps,
        action_dim=action_feature.shape[0] if action_feature is not None else SmolVLARLTConfig.action_dim,
        state_dim=robot_state_feature.shape[0] if robot_state_feature is not None else SmolVLARLTConfig.state_dim,
    )
    encoder = RLTokenEncoder(rlt_config).to(device)
    decoder = RLTokenDecoder(rlt_config).to(device)

    # Count parameters
    enc_params = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    dec_params = sum(p.numel() for p in decoder.parameters() if p.requires_grad)
    logger.info(f"RLT Encoder: {enc_params:,} params, Decoder: {dec_params:,} params")

    # ── Optimizer + scheduler ───────────────────────────────────────────
    params = list(encoder.parameters()) + list(decoder.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-5)

    def lr_schedule(step):
        if step < args.warmup_steps:
            return step / args.warmup_steps
        progress = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
        return 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159)).item())

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_schedule)

    # ── Load dataset ────────────────────────────────────────────────────
    logger.info(f"Loading dataset {args.dataset_repo_id}...")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    video_backend = None if args.video_backend == "auto" else args.video_backend
    if video_backend is not None:
        logger.info(f"Using explicit video backend: {video_backend}")
    dataset = LeRobotDataset(args.dataset_repo_id, root=args.dataset_root, video_backend=video_backend)
    action_delta_timestamps = [i / dataset.fps for i in range(smolvla_policy.config.chunk_size)]
    dataset = LeRobotDataset(
        args.dataset_repo_id,
        root=args.dataset_root,
        video_backend=video_backend,
        delta_timestamps={"action": action_delta_timestamps},
    )
    logger.info(
        "Configured action delta_timestamps for %s-step chunks at %s FPS.",
        smolvla_policy.config.chunk_size,
        dataset.fps,
    )
    missing_camera_count = configure_empty_cameras_for_dataset(smolvla_policy, dataset.meta.features)
    if missing_camera_count > 0:
        logger.info(
            "Dataset provides %s camera streams but SmolVLA expects %s. Padding %s missing cameras with empty inputs.",
            len(dataset.meta.camera_keys),
            len(smolvla_policy.config.image_features),
            missing_camera_count,
        )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
        persistent_workers=args.num_workers > 0,
    )
    data_iter = iter(dataloader)
    logger.info(f"Dataset loaded: {len(dataset)} samples")

    if args.wandb_enable:
        import wandb

        wandb_run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_run_name,
            config=vars(args),
        )
        logger.info(
            "W&B enabled%s",
            "" if wandb_run is None else f" | Run: {wandb_run.name} | URL: {wandb_run.get_url()}",
        )

    # ── Training loop ───────────────────────────────────────────────────
    logger.info(f"Starting training for {args.steps} steps...")
    loss_history = []
    best_loss = float("inf")
    start_time = time.time()

    encoder.train()
    decoder.train()

    total_time = None
    try:
        for step in range(1, args.steps + 1):
            # Get batch (cycle through dataset)
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                batch = next(data_iter)

            batch = preprocessor(batch)

            # Prepare inputs for SmolVLA
            images, img_masks = smolvla_policy.prepare_images(batch)
            state = smolvla_policy.prepare_state(batch)
            actions = smolvla_policy.prepare_action(batch)

            from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
            lang_tokens = batch[OBS_LANGUAGE_TOKENS]
            lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]
            if args.drop_language:
                lang_tokens = torch.zeros_like(lang_tokens)
                lang_masks = torch.zeros_like(lang_masks)

            # Extract embeddings from frozen VLA
            with torch.no_grad():
                vlm_emb, expert_emb = vla_model.extract_embeddings(
                    images, img_masks, lang_tokens, lang_masks, state, actions,
                )
                vlm_emb = vlm_emb.float()
                expert_emb = expert_emb.float()

            # RLT forward: encode → z_rl → decode → reconstruction loss
            z_rl = encoder(vlm_emb, expert_emb)
            vlm_recon, expert_recon = decoder(z_rl, vlm_emb, expert_emb)

            vlm_loss = F.mse_loss(vlm_recon, vlm_emb)
            expert_loss = F.mse_loss(expert_recon, expert_emb)
            loss = vlm_loss + expert_loss

            # Backward + step
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, rlt_config.clip_grad_norm)
            optimizer.step()
            scheduler.step()

            loss_val = loss.item()
            vlm_loss_val = vlm_loss.item()
            expert_loss_val = expert_loss.item()
            lr = scheduler.get_last_lr()[0]
            loss_history.append(loss_val)

            if wandb_run is not None:
                wandb_run.log(
                    {
                        "train/loss": loss_val,
                        "train/vlm_loss": vlm_loss_val,
                        "train/expert_loss": expert_loss_val,
                        "train/lr": lr,
                    },
                    step=step,
                )

            # Logging
            if step % args.log_every == 0 or step == args.steps:
                elapsed = time.time() - start_time
                it_per_sec = step / elapsed
                logger.info(
                    f"Step {step}/{args.steps} | Loss: {loss_val:.4f} "
                    f"(VLM: {vlm_loss_val:.4f}, Expert: {expert_loss_val:.4f}) | "
                    f"LR: {lr:.2e} | {it_per_sec:.1f} it/s"
                )

            # Save checkpoint
            if step % args.save_every == 0 or step == args.steps:
                ckpt = {
                    "step": step,
                    "encoder_state_dict": encoder.state_dict(),
                    "decoder_state_dict": decoder.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": asdict(rlt_config),
                    "loss": loss_val,
                }
                ckpt_path = output_dir / f"checkpoint_step{step}.pt"
                torch.save(ckpt, ckpt_path)
                logger.info(f"Saved checkpoint: {ckpt_path}")

                if loss_val < best_loss:
                    best_loss = loss_val
                    torch.save(ckpt, output_dir / "best_checkpoint.pt")
                    logger.info(f"New best loss: {best_loss:.4f}")
    finally:
        if wandb_run is not None:
            if total_time is None:
                total_time = time.time() - start_time
            wandb_run.summary["best_loss"] = best_loss
            wandb_run.summary["total_time_s"] = total_time
            wandb_run.summary["steps"] = args.steps
            wandb_run.finish()

    # Save final loss history
    with open(output_dir / "loss_history.json", "w") as f:
        json.dump(loss_history, f)

    if total_time is None:
        total_time = time.time() - start_time
    logger.info(f"Training complete! {args.steps} steps in {total_time:.1f}s ({total_time/60:.1f}min)")
    logger.info(f"Best loss: {best_loss:.4f}")
    logger.info(f"Checkpoints saved to: {output_dir}")


if __name__ == "__main__":
    main()
