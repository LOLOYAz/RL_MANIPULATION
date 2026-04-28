"""Script to visualize the OMPL-generated expert trajectories in MuJoCo."""

import os
import sys
import time
import argparse
import numpy as np
import mujoco
import mujoco.viewer

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from rl_manipulation.configs.robot_config import RobotConfig

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--traj_file", type=str, 
                        default="rl_manipulation/data/expert_trajectories/expert_trajs.npy",
                        help="Path to the .npy trajectory file.")
    args = parser.parse_args()

    if not os.path.exists(args.traj_file):
        print(f"[ERROR] Trajectory file not found at {args.traj_file}")
        return

    # Load trajectories
    trajectories = np.load(args.traj_file, allow_pickle=True)
    print(f"[INFO] Loaded {len(trajectories)} trajectories from {args.traj_file}.")

    # Load model
    robot_cfg = RobotConfig()
    mjcf_path = robot_cfg.mjcf_path
    
    if not os.path.exists(mjcf_path):
        print(f"[ERROR] MJCF file not found at {mjcf_path}. Run generate_trajectories.py or scene_builder.py first.")
        return
        
    model = mujoco.MjModel.from_xml_path(mjcf_path)
    data = mujoco.MjData(model)

    # Get joint IDs to map the trajectory positions
    joint_names = list(robot_cfg.arm_joint_names)
    jnt_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]
    qpos_idxs = [model.jnt_qposadr[jid] for jid in jnt_ids if jid >= 0]

    # Open viewer
    print("[INFO] Starting MuJoCo viewer. Press ESC to exit or wait for trajectories to finish.")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        # Initial forward
        mujoco.mj_forward(model, data)
        viewer.sync()
        time.sleep(1.0)
        
        for idx, traj in enumerate(trajectories):
            print(f"[INFO] Playing trajectory {idx+1}/{len(trajectories)}...")
            
            # Traj shape is (N, 15) -> [timestamp, q1..q7, qdot1..qdot7]
            for step in range(len(traj)):
                if not viewer.is_running():
                    return
                
                # Extract time and positions
                t = traj[step, 0]
                qpos_vals = traj[step, 1:8]
                
                # Apply to MuJoCo
                data.time = t
                for i, qidx in enumerate(qpos_idxs):
                    data.qpos[qidx] = qpos_vals[i]
                
                # Forward kinematics for rendering
                mujoco.mj_forward(model, data)
                viewer.sync()
                
                # Maintain roughly the correct playback speed
                if step < len(traj) - 1:
                    dt = traj[step+1, 0] - t
                    time.sleep(max(0, dt))
            
            # Short pause between trajectories
            time.sleep(0.5)

    print("[INFO] Done playing all trajectories.")

if __name__ == "__main__":
    main()
