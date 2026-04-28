"""Standard PPO training script for the Kinova wiping task (No AMP).

Usage:
    python train_baseline.py --total_timesteps 2000000
    python train_baseline.py --test
"""

import os
import sys
import argparse
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from rl_manipulation.configs.env_config import EnvConfig
from rl_manipulation.configs.robot_config import RobotConfig
from rl_manipulation.configs.train_config import TrainConfig
from rl_manipulation.envs.wiping_env import WipingEnv


def main():
    parser = argparse.ArgumentParser(description="Train Kinova wiping task with standard PPO (No AMP)")
    parser.add_argument("--total_timesteps", type=int, default=2000000,
                        help="Total training timesteps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="auto",
                        help="Device (cuda/cpu/auto)")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")
    parser.add_argument("--test", action="store_true",
                        help="Quick test run (1000 steps)")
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
    
    # Configuration
    env_cfg = EnvConfig()
    robot_cfg = RobotConfig()
    train_cfg = TrainConfig()
    
    env_cfg.render_mode = "human" if args.render else None
    
    if args.test:
        args.total_timesteps = 1000
        train_cfg.n_steps = 64
        train_cfg.batch_size = 32
        print("[INFO] Test mode: short training run")

    # Create environment
    print("[INFO] Creating environment...")
    env = WipingEnv(
        env_config=env_cfg,
        robot_config=robot_cfg,
        render_mode=env_cfg.render_mode,
    )

    # For evaluation
    eval_env = WipingEnv(
        env_config=env_cfg,
        robot_config=robot_cfg,
        render_mode=None,
    )

    log_dir = args.log_dir or os.path.join(train_cfg.log_dir, "baseline_ppo")
    print(f"[INFO] Logging to: {log_dir}")
    os.makedirs(log_dir, exist_ok=True)

    # Callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=train_cfg.save_interval,
        save_path=os.path.join(log_dir, "checkpoints"),
        name_prefix="ppo_wiping"
    )
    
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(log_dir, "best_model"),
        log_path=log_dir,
        eval_freq=10000,
        deterministic=True,
        render=False
    )

    # Create model
    if args.resume:
        print(f"[INFO] Resuming from: {args.resume}")
        model = PPO.load(args.resume, env=env, device=device, custom_objects={
            "learning_rate": train_cfg.learning_rate,
            "clip_range": train_cfg.clip_range
        })
    else:
        model = PPO(
            policy="MultiInputPolicy",
            env=env,
            learning_rate=train_cfg.learning_rate,
            n_steps=train_cfg.n_steps,
            batch_size=train_cfg.batch_size,
            n_epochs=train_cfg.n_epochs,
            gamma=train_cfg.gamma,
            gae_lambda=train_cfg.gae_lambda,
            clip_range=train_cfg.clip_range,
            ent_coef=train_cfg.ent_coef,
            vf_coef=train_cfg.vf_coef,
            max_grad_norm=train_cfg.max_grad_norm,
            tensorboard_log=log_dir,
            device=device,
            seed=args.seed,
            policy_kwargs=dict(
                net_arch=dict(pi=list(train_cfg.policy_hidden_dims), vf=list(train_cfg.policy_hidden_dims))
            ),
            verbose=1
        )

    # Train
    print("[INFO] Starting standard PPO training...")
    model.learn(
        total_timesteps=args.total_timesteps,
        callback=[checkpoint_callback, eval_callback],
        tb_log_name="PPO"
    )

    # Save final model
    save_path = os.path.join(log_dir, "final_model")
    model.save(save_path)
    
    # Cleanup
    env.close()
    eval_env.close()
    print("[INFO] Training complete!")


if __name__ == "__main__":
    main()
