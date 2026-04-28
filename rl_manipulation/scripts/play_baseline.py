"""Evaluation and visualization script for trained baseline PPO models.

Usage:
    # Play with rendering
    python play_baseline.py --checkpoint logs/rl_manipulation_wiping/baseline_ppo/best_model/best_model.zip
"""

import os
import sys
import argparse
import time
from stable_baselines3 import PPO

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from rl_manipulation.configs.env_config import EnvConfig
from rl_manipulation.configs.robot_config import RobotConfig
from rl_manipulation.envs.wiping_env import WipingEnv


def play(env: WipingEnv, model: PPO, n_episodes: int = 5):
    for ep in range(n_episodes):
        obs, _ = env.reset()
        done = False
        step = 0
        total_reward = 0.0
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, float_reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += float_reward
            step += 1
            env.render()
            time.sleep(0.02)  # slow down a bit for visualization
            
        print(f"Episode {ep + 1}/{n_episodes} completed in {step} steps. Total reward: {total_reward:.2f}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained baseline model")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint (.zip)")
    parser.add_argument("--n_episodes", type=int, default=5,
                        help="Number of evaluation episodes")
    args = parser.parse_args()

    env_cfg = EnvConfig()
    robot_cfg = RobotConfig()
    env_cfg.render_mode = "human"

    print("[INFO] Creating environment...")
    env = WipingEnv(
        env_config=env_cfg,
        robot_config=robot_cfg,
        render_mode="human",
    )

    print(f"[INFO] Loading checkpoint: {args.checkpoint}")
    # Load model with custom environment
    model = PPO.load(args.checkpoint, env=env)

    play(env, model, n_episodes=args.n_episodes)
    env.close()


if __name__ == "__main__":
    main()
