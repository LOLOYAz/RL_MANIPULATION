"""Evaluation and visualization script for trained models.

Usage:
    # Play with rendering
    python play.py --checkpoint logs/rl_manipulation_wiping/final_model

    # Record video
    python play.py --checkpoint logs/rl_manipulation_wiping/final_model --record

    # Run evaluation metrics
    python play.py --checkpoint logs/rl_manipulation_wiping/final_model --eval --n_episodes 50
"""

import os
import sys
import argparse
import numpy as np
import time

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from rl_manipulation.configs.env_config import EnvConfig
from rl_manipulation.configs.robot_config import RobotConfig
from rl_manipulation.configs.train_config import TrainConfig
from rl_manipulation.envs.wiping_env import WipingEnv
from rl_manipulation.algorithms.amp_ppo import AMPPPO


def evaluate(
    env: WipingEnv,
    agent: AMPPPO,
    n_episodes: int = 10,
    render: bool = True,
    verbose: bool = True,
) -> dict:
    """Run evaluation episodes and collect metrics.

    Args:
        env: Environment instance.
        agent: Trained AMP-PPO agent.
        n_episodes: Number of episodes to evaluate.
        render: Whether to render.
        verbose: Whether to print per-episode results.

    Returns:
        Dictionary of aggregated metrics.
    """
    all_rewards = []
    all_marks_wiped = []
    all_max_forces = []
    all_mean_forces = []
    all_force_violations = []
    all_durations = []

    for ep in range(n_episodes):
        obs, info = env.reset()
        done = False
        total_reward = 0.0
        step = 0
        max_force = 0.0
        force_sum = 0.0
        force_violations = 0

        while not done:
            action, _ = agent.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            total_reward += reward
            step += 1

            # Track force metrics
            force_mag = np.linalg.norm(obs["contact_force"])
            max_force = max(max_force, force_mag)
            force_sum += force_mag
            if force_mag > 10.0:  # above safety limit
                force_violations += 1

            if render:
                env.render()
                time.sleep(0.01)

        marks_wiped = info.get("marks_wiped", 0)
        mean_force = force_sum / max(step, 1)

        all_rewards.append(total_reward)
        all_marks_wiped.append(marks_wiped)
        all_max_forces.append(max_force)
        all_mean_forces.append(mean_force)
        all_force_violations.append(force_violations)
        all_durations.append(step)

        if verbose:
            print(f"Episode {ep+1}/{n_episodes}: "
                  f"reward={total_reward:.2f}, "
                  f"marks_wiped={marks_wiped}, "
                  f"max_force={max_force:.2f}N, "
                  f"mean_force={mean_force:.2f}N, "
                  f"violations={force_violations}, "
                  f"steps={step}")

    metrics = {
        "mean_reward": np.mean(all_rewards),
        "std_reward": np.std(all_rewards),
        "mean_marks_wiped": np.mean(all_marks_wiped),
        "mean_max_force": np.mean(all_max_forces),
        "mean_mean_force": np.mean(all_mean_forces),
        "mean_force_violations": np.mean(all_force_violations),
        "mean_duration": np.mean(all_durations),
        "success_rate": np.mean([m >= 40 for m in all_marks_wiped]),  # >80% marks
    }

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")
    print("=" * 60)

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained wiping model")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint")
    parser.add_argument("--n_episodes", type=int, default=10,
                        help="Number of evaluation episodes")
    parser.add_argument("--eval", action="store_true",
                        help="Run quantitative evaluation")
    parser.add_argument("--no_render", action="store_true",
                        help="Disable rendering")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    # Configuration
    env_cfg = EnvConfig()
    robot_cfg = RobotConfig()
    train_cfg = TrainConfig()

    render_mode = None if args.no_render else "human"
    env_cfg.render_mode = render_mode

    # Create environment
    print("[INFO] Creating environment...")
    env = WipingEnv(
        env_config=env_cfg,
        robot_config=robot_cfg,
        render_mode=render_mode,
    )

    # Load agent
    print(f"[INFO] Loading checkpoint: {args.checkpoint}")
    agent = AMPPPO(env=env, config=train_cfg)
    agent.load(args.checkpoint)

    # Run evaluation
    render = not args.no_render
    metrics = evaluate(
        env=env,
        agent=agent,
        n_episodes=args.n_episodes,
        render=render,
    )

    # Cleanup
    env.close()


if __name__ == "__main__":
    main()
