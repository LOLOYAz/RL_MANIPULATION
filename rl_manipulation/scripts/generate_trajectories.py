"""Expert trajectory generation script.

Generates expert trajectories using RRT* + trajectory smoothing
for AMP training. Produces smooth, collision-free paths from
various start configurations to positions above the wiping sphere.
"""

import os
import sys
import argparse
import numpy as np
import mujoco

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from rl_manipulation.configs.robot_config import RobotConfig
from rl_manipulation.configs.env_config import EnvConfig
from rl_manipulation.envs.scene_builder import save_mjcf
from rl_manipulation.planning.rrt_planner import RRTStarPlanner, RRTConfig, compute_goal_config_above_sphere
from rl_manipulation.planning.trajectory_smoother import TrajectorySmoother, save_trajectories


def generate_expert_trajectories(
    n_trajectories: int = 50,
    output_path: str = None,
    seed: int = 42,
):
    """Generate expert trajectories for AMP training.

    Args:
        n_trajectories: Number of trajectories to generate.
        output_path: Output .npy file path.
        seed: Random seed.
    """
    robot_cfg = RobotConfig()
    env_cfg = EnvConfig()
    rng = np.random.default_rng(seed)

    # Ensure MJCF model exists
    mjcf_path = robot_cfg.mjcf_path
    if not os.path.exists(mjcf_path):
        save_mjcf(output_path=mjcf_path)

    # Load model
    model = mujoco.MjModel.from_xml_path(mjcf_path)
    data = mujoco.MjData(model)

    # Configure planner
    rrt_config = RRTConfig(
        max_iterations=3000,
        step_size=0.15,
        goal_bias=0.15,
        goal_threshold=0.2,
        rewire_radius=0.8,
    )

    planner = RRTStarPlanner(
        model=model,
        joint_names=list(robot_cfg.arm_joint_names),
        joint_limits_low=np.array(robot_cfg.joint_lower_limits),
        joint_limits_high=np.array(robot_cfg.joint_upper_limits),
        config=rrt_config,
        allowed_contact_pairs=[],
    )

    # Trajectory smoother
    smoother = TrajectorySmoother(
        velocity_limits=np.array(robot_cfg.velocity_limits),
        dt=env_cfg.control_dt,
    )

    trajectories = []
    failed = 0

    for i in range(n_trajectories):
        print(f"\n[{i+1}/{n_trajectories}] Generating trajectory...")

        # Random start configuration (near default, small perturbation)
        start = np.array(robot_cfg.init_joint_pos) + rng.uniform(-0.1, 0.1, size=7)
        start = np.clip(start, robot_cfg.joint_lower_limits, robot_cfg.joint_upper_limits)

        # Find goal configuration above sphere
        sphere_center = np.array(env_cfg.sphere_pos)
        # Add some variation to approach point
        offset = rng.uniform(-0.05, 0.05, size=3)
        offset[2] = abs(offset[2])  # always approach from above
        sphere_center_varied = sphere_center + offset

        goal = compute_goal_config_above_sphere(
            model=model,
            joint_names=list(robot_cfg.arm_joint_names),
            sphere_center=sphere_center_varied,
            sphere_radius=env_cfg.sphere_radius,
            approach_height=0.10,
            n_attempts=200,
        )

        if goal is None:
            print(f"  [SKIP] Could not find goal configuration")
            failed += 1
            continue

        # Plan path
        path = planner.plan(start, goal, rng=rng)

        if path is None:
            print(f"  [SKIP] RRT* failed to find path")
            failed += 1
            continue

        # Smooth trajectory
        try:
            traj = smoother.smooth(path, velocity_scale=0.4 + rng.random() * 0.3)
            if traj.duration > 0 and len(traj.timestamps) > 5:
                trajectories.append(traj)
                print(f"  [OK] Duration: {traj.duration:.2f}s, "
                      f"Waypoints: {len(path)}, "
                      f"Samples: {len(traj.timestamps)}")
            else:
                print(f"  [SKIP] Trajectory too short")
                failed += 1
        except Exception as e:
            print(f"  [SKIP] Smoothing failed: {e}")
            failed += 1

    print(f"\n{'='*60}")
    print(f"Generated {len(trajectories)}/{n_trajectories} trajectories "
          f"({failed} failed)")

    # Save
    if output_path is None:
        output_path = os.path.join(
            os.path.dirname(__file__), "..", "data",
            "expert_trajectories", "expert_trajs.npy"
        )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    save_trajectories(trajectories, output_path)

    return trajectories


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate expert trajectories for AMP")
    parser.add_argument("--n_trajs", type=int, default=50, help="Number of trajectories")
    parser.add_argument("--output", type=str, default=None, help="Output file path")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    generate_expert_trajectories(
        n_trajectories=args.n_trajs,
        output_path=args.output,
        seed=args.seed,
    )
