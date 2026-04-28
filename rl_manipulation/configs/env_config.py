"""Environment configuration for the wiping task."""

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class EnvConfig:
    """Configuration for the MuJoCo wiping environment."""

    # --- Simulation parameters ---
    sim_dt: float = 0.002           # 500 Hz physics timestep
    control_dt: float = 0.02        # 50 Hz control loop (10 substeps)
    episode_length_s: float = 10.0  # episode duration in seconds
    render_mode: str = "human"      # "human", "rgb_array", or None

    @property
    def substeps(self) -> int:
        """Number of physics substeps per control step."""
        return int(self.control_dt / self.sim_dt)

    @property
    def max_episode_steps(self) -> int:
        """Maximum number of control steps per episode."""
        return int(self.episode_length_s / self.control_dt)

    # --- Scene ---
    # Table
    table_pos: Tuple[float, float, float] = (0.55, 0.0, 0.0)
    table_size: Tuple[float, float, float] = (0.4, 0.6, 0.02)
    table_height: float = 0.0  # robot base is at table height

    # Spherical wiping target
    sphere_pos: Tuple[float, float, float] = (0.5, 0.0, 0.25)
    sphere_radius: float = 0.15
    sphere_mass: float = 5.0  # heavy enough not to move much

    # --- Wiping marks ---
    num_marks: int = 50            # number of marks on sphere surface
    mark_radius: float = 0.005    # visual radius of each mark
    wipe_threshold: float = 0.015  # distance to consider a mark wiped (m)
    wipe_min_marks: int = 5        # minimum marks to be valid for reward

    # --- Force parameters ---
    force_min: float = 5.0    # minimum desired contact force (N)
    force_max: float = 10.0   # maximum safe contact force (N)
    force_penalty_scale: float = 1.0  # scaling for force violations

    # --- Observation noise ---
    joint_pos_noise: float = 0.01
    joint_vel_noise: float = 0.01
    force_noise: float = 0.5

    # --- PointNet ---
    pointnet_feature_dim: int = 64  # output dimension of PointNet encoder
    max_points_input: int = 128     # max points fed to PointNet

    # --- Randomization ---
    randomize_sphere_pos: bool = True
    sphere_pos_range: Tuple[float, float] = (-0.05, 0.05)  # randomization range
    randomize_init_joints: bool = True
    init_joint_noise: float = 0.1  # noise in initial joint positions
