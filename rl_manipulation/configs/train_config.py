"""Training configuration for AMP-PPO."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TrainConfig:
    """Training hyperparameters for the AMP-PPO algorithm."""

    # --- General ---
    seed: int = 42
    device: str = "cuda"
    total_timesteps: int = 5_000_000
    log_dir: str = "logs/rl_manipulation_wiping"
    save_interval: int = 50_000  # save checkpoint every N steps
    eval_interval: int = 10_000  # evaluate every N steps
    eval_episodes: int = 10

    # --- PPO ---
    learning_rate: float = 3e-4
    n_steps: int = 2048
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    clip_range_vf: Optional[float] = None
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    normalize_advantage: bool = True

    # --- Policy network ---
    # Actor and Critic both use these hidden dims
    # PointNet is embedded as a sub-module
    policy_hidden_dims: tuple = (256, 128, 64)
    activation: str = "elu"
    ortho_init: bool = True
    log_std_init: float = -1.0

    # --- AMP (Adversarial Motion Priors) ---
    use_amp: bool = True
    amp_replay_buffer_size: int = 100_000
    amp_batch_size: int = 256
    amp_learning_rate: float = 1e-5
    amp_hidden_dims: tuple = (256, 128)
    amp_gradient_penalty_coef: float = 10.0
    amp_disc_update_freq: int = 2  # update disc every N policy updates
    expert_traj_path: str = "data/expert_trajectories/expert_trajs.npy"

    # --- Reward scheduling ---
    amp_weight_initial: float = 0.7
    amp_weight_final: float = 0.1
    amp_decay_steps: int = 3_000_000
    amp_decay_type: str = "linear"  # "linear" or "exponential"

    # --- Task reward weights ---
    w_distance: float = 1.0
    w_wiping: float = 2.0
    w_tracking: float = 0.5
    w_velocity: float = 0.1
    w_force: float = 3.0

    # Force reward weight schedule (increases over time)
    w_force_initial: float = 0.5
    w_force_final: float = 5.0
    w_force_ramp_steps: int = 2_000_000
