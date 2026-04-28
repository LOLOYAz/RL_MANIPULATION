"""Robot-specific configuration for Kinova Gen3 7-DOF."""

from dataclasses import dataclass, field
from typing import List, Tuple
import os


@dataclass
class RobotConfig:
    """Configuration parameters for the Kinova Gen3 robotic arm."""

    # --- Model paths ---
    _base_dir: str = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

    urdf_path: str = os.path.join(
        _base_dir, "assets", "urdf",
        "kinova_robotiq", "urdf", "kinova_robotiq.urdf"
    )
    mjcf_path: str = os.path.join(_base_dir, "assets", "kinova_gen3_wiping.xml")
    mesh_dir: str = os.path.join(_base_dir, "assets", "meshes")

    # --- Joint configuration ---
    num_arm_joints: int = 7
    arm_joint_names: Tuple[str, ...] = (
        "joint_1", "joint_2", "joint_3", "joint_4",
        "joint_5", "joint_6", "joint_7",
    )

    # Joint limits (rad) - continuous joints use ±2π
    joint_lower_limits: Tuple[float, ...] = (
        -6.2832, -2.24, -6.2832, -2.57, -6.2832, -2.09, -6.2832,
    )
    joint_upper_limits: Tuple[float, ...] = (
        6.2832, 2.24, 6.2832, 2.57, 6.2832, 2.09, 6.2832,
    )

    # Effort limits (Nm)
    effort_limits: Tuple[float, ...] = (39.0, 39.0, 39.0, 39.0, 9.0, 9.0, 9.0)

    # Velocity limits (rad/s)
    velocity_limits: Tuple[float, ...] = (
        1.3963, 1.3963, 1.3963, 1.3963, 1.2218, 1.2218, 1.2218,
    )

    # --- Default initial joint configuration ---
    # Arm starting at zero position
    init_joint_pos: Tuple[float, ...] = (
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    )

    # From Isaac Lab reference KINOVA_ROBOTIQ_HPD:
    default_kp: Tuple[float, ...] = (600.0, 600.0, 600.0, 600.0, 450.0, 450.0, 450.0)
    default_kd: Tuple[float, ...] = (30.0, 30.0, 30.0, 30.0, 15.0, 15.0, 15.0)

    # Kp range for RL action
    kp_min: Tuple[float, ...] = (100.0, 100.0, 100.0, 100.0, 30.0, 30.0, 30.0)
    kp_max: Tuple[float, ...] = (1200.0, 1200.0, 1200.0, 1200.0, 450.0, 450.0, 450.0)

    # --- End-effector ---
    ee_link_name: str = "end_effector_link"
    tool_link_name: str = "tool_frame"

    # Wiping tool dimensions (flat circular pad)
    tool_radius: float = 0.03  # 3cm radius pad
    tool_thickness: float = 0.005  # 5mm thick

    # --- Action scaling ---
    delta_q_scale: float = 0.01  # scale factor for delta_q actions
    delta_kp_scale: float = 10.0  # scale factor for delta_kp actions
