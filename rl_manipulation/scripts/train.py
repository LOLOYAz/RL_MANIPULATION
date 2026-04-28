"""Main training script for the Kinova wiping task.

Usage:
    # Full AMP-PPO training
    python train.py --total_timesteps 5000000

    # Quick test run
    python train.py --total_timesteps 1000 --test

    # Without AMP (pure task reward)
    python train.py --no_amp

    # With custom expert trajectories
    python train.py --expert_path data/expert_trajectories/expert_trajs.npy
"""

import os
import sys
import argparse
import numpy as np
import torch

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from rl_manipulation.configs.env_config import EnvConfig
from rl_manipulation.configs.robot_config import RobotConfig
from rl_manipulation.configs.train_config import TrainConfig
from rl_manipulation.envs.wiping_env import WipingEnv
from rl_manipulation.algorithms.amp_ppo import AMPPPO


def main():
    parser = argparse.ArgumentParser(description="Train Kinova wiping task with AMP-PPO")
    parser.add_argument("--total_timesteps", type=int, default=None,
                        help="Total training timesteps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="auto",
                        help="Device (cuda/cpu/auto)")
    parser.add_argument("--expert_path", type=str, default=None,
                        help="Path to expert trajectories .npy")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")
    parser.add_argument("--no_amp", action="store_true",
                        help="Disable AMP (pure task reward)")
    parser.add_argument("--test", action="store_true",
                        help="Quick test run (100 steps)")
    parser.add_argument("--render", action="store_true",
                        help="Enable rendering during training")
    parser.add_argument("--log_dir", type=str, default=None,
                        help="TensorBoard log directory")
    args = parser.parse_args()

    # Set device
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print(f"[INFO] Using device: {device}")
    print(f"[INFO] PyTorch version: {torch.__version__}")
    if device == "cuda":
        print(f"[INFO] CUDA device: {torch.cuda.get_device_name(0)}")

    # Configuration
    env_cfg = EnvConfig()
    robot_cfg = RobotConfig()
    train_cfg = TrainConfig()

    env_cfg.render_mode = "human" if args.render else None
    train_cfg.seed = args.seed
    train_cfg.device = device

    if args.total_timesteps is not None:
        train_cfg.total_timesteps = args.total_timesteps
    if args.test:
        train_cfg.total_timesteps = 1000
        train_cfg.n_steps = 64
        train_cfg.batch_size = 32
        env_cfg.episode_length_s = 3.0
        print("[INFO] Test mode: short training run")

    if args.no_amp:
        train_cfg.use_amp = False
        train_cfg.amp_weight_initial = 0.0
        train_cfg.amp_weight_final = 0.0
        print("[INFO] AMP disabled: pure task reward training")

    # Create environment
    print("[INFO] Creating environment...")
    env = WipingEnv(
        env_config=env_cfg,
        robot_config=robot_cfg,
        render_mode=env_cfg.render_mode,
    )

    # Create trainer
    log_dir = args.log_dir or train_cfg.log_dir
    print(f"[INFO] Logging to: {log_dir}")

    amp_ppo = AMPPPO(
        env=env,
        config=train_cfg,
        tensorboard_log=log_dir,
    )

    # Load expert trajectories for AMP
    if train_cfg.use_amp:
        expert_path = args.expert_path or os.path.join(
            os.path.dirname(__file__), "..", "data",
            "expert_trajectories", "expert_trajs.npy"
        )
        amp_ppo.load_expert_trajectories(expert_path)

    # Resume from checkpoint
    if args.resume:
        print(f"[INFO] Resuming from: {args.resume}")
        amp_ppo.load(args.resume)

    # Train
    save_path = os.path.join(log_dir, "final_model")
    amp_ppo.train(
        total_timesteps=train_cfg.total_timesteps,
        save_path=save_path,
    )

    # Cleanup
    env.close()
    print("[INFO] Training complete!")


if __name__ == "__main__":
    main()
