# RL Manipulation: Kinova Wiping Task

A standalone Reinforcement Learning framework for training a 7-DOF Kinova Gen3 robotic arm on a surface wiping/polishing task. 

This project was built from the ground up to completely decouple from Isaac Sim/Isaac Lab. It transitions the physics backend to **MuJoCo** and the RL platform to **Stable-Baselines3 (PPO)**. 

## 🌟 Key Features

1. **Lightweight & Fast**: Powered by MuJoCo (via DeepMind's native Python bindings) rather than Isaac Sim. No heavy GPU memory footprints, no long startup times, and easy deployment via Docker.
2. **Standard Interfaces**: The environment utilizes the standard `Gymnasium` API, making it compatible with any modern RL framework.
3. **Advanced Control Methods**: 
   - Uses a custom **Joint-Space Impedance Controller**, where the agent outputs both joint deltas $\Delta q$ and stiffness parameters $K_p$, allowing dynamic compliance.
4. **Multimodal Perception via PointNet**: 
   - A fully functional `WipingMarkManager` simulates dirty spots on a sphere.
   - Point clouds are extracted, padded, and fed into an integrated **PointNet Encoder** to generate abstract state features for the RL agent.
5. **AMP (Adversarial Motion Priors)**:
   - Contains an integrated `AMPDiscriminator` using WGAN-GP to enforce human-like trajectories.
   - Features a dynamic `RewardScheduler` that seamlessly fades the AMP imitation reward into force-tracking task rewards over time.

## 📂 Architecture

```text
RL_MANIPULATION/
├── rl_manipulation/
│   ├── algorithms/        # PPO + AMP Discriminator, Scheduler
│   ├── configs/           # Global Env, Robot, and Training Hyperparameters
│   ├── envs/              # Gymnasium Env, Impedance Controller, MJCF Scene Builder
│   ├── perception/        # PointNet implementation & Point Cloud managers
│   ├── planning/          # RRT* Planner + Smoothing for generating Expert Data
│   ├── rewards/           # 5-stage reward computations
│   ├── scripts/           # Entrypoints: train, play, generate expert paths
│   └── utils/
├── assets/                  
│   ├── kinova_gen3_wiping.xml   # Auto-generated MuJoCo config
│   ├── meshes/                  # Raw STL/OBJ mesh files
│   └── urdf/
├── Dockerfile              # Setup with PyTorch, CUDA, and MuJoCo EGL
└── docker_run.sh           # Script for standalone GPU docker execution
```

## 🚀 Quick Start (via Docker)

This project has been heavily tested in Docker. Using Docker ensures that MuJoCo's Headless GPU acceleration (EGL) runs out-of-the-box via NVIDIA Container Toolkit.

### 1. Generate Expert Trajectories
Before using AMP, you need reference data. Run the built-in RRT* planner to simulate a set of "expert" paths above the sphere.
```bash
sudo bash docker_run.sh python3 rl_manipulation/scripts/generate_trajectories.py --n_trajs 50
```

### 2. Run Training
Start the AMP-PPO pipeline for millions of steps. Checkpoints and tensorboard events will be saved to `logs/rl_manipulation_wiping/`.
```bash
sudo bash docker_run.sh python3 rl_manipulation/scripts/train.py --total_timesteps 5000000
```
*(Append `--no_amp` to train on pure task rewards without the discriminator).*

### 3. Evaluate Policy
Watch the agent perform the wiping task visually (if your Linux host is set up for X11/Wayland display forwarding) or evaluate it quantitatively.
```bash
# Quantitative head-less metrics run
sudo bash docker_run.sh python3 rl_manipulation/scripts/play.py --checkpoint logs/rl_manipulation_wiping/final_model --eval --no_render
```
*(Remove `--no_render` if you have X11 forwarding configured in your environment to view the GUI).*
