"""MuJoCo Gymnasium environment for the Kinova wiping/polishing task.

Implements:
- Joint-space impedance control with RL-tunable Kp
- Multi-modal observations (joint state, EE pose, F/T, PointNet features)
- Multi-stage reward functions
- Spherical surface wiping with mark tracking
"""

import os
import gymnasium as gym
import mujoco
import mujoco.viewer
import numpy as np
from gymnasium import spaces
from typing import Optional, Dict, Any, Tuple

from ..configs.env_config import EnvConfig
from ..configs.robot_config import RobotConfig
from .impedance_controller import JointImpedanceController
from .scene_builder import generate_mjcf_xml, save_mjcf
from ..perception.point_cloud_utils import WipingMarkManager
from ..rewards.reward_functions import RewardComputer
from ..utils.mujoco_utils import (
    get_body_pos, get_body_quat, get_body_vel,
    get_sensor_data, get_joint_positions, get_joint_velocities,
    set_joint_positions, get_site_pos,
)


class WipingEnv(gym.Env):
    """MuJoCo-based Kinova arm wiping task environment.

    Action Space (14-dim):
        - delta_q (7): Joint position increments
        - kp (7): Dynamic stiffness parameters

    Observation Space (dict):
        - target_pose (6): Target position + euler angles
        - ee_pose (7): End-effector position (3) + quaternion (4)
        - contact_force (3): F/T sensor force vector
        - joint_pos (7): Current joint positions
        - point_cloud_features (64): PointNet-encoded wiping features

    Reward:
        Multi-stage reward combining distance, wiping, tracking,
        velocity, and contact force terms.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(
        self,
        env_config: EnvConfig = None,
        robot_config: RobotConfig = None,
        render_mode: Optional[str] = None,
        pointnet_encoder=None,
    ):
        """Initialize the wiping environment.

        Args:
            env_config: Environment configuration.
            robot_config: Robot configuration.
            render_mode: Rendering mode ("human", "rgb_array", or None).
            pointnet_encoder: Optional pre-initialized PointNet encoder.
        """
        super().__init__()

        self.env_cfg = env_config or EnvConfig()
        self.robot_cfg = robot_config or RobotConfig()
        self.render_mode = render_mode or self.env_cfg.render_mode

        # ---- Build MuJoCo model ----
        self._build_model()

        # ---- Impedance controller ----
        self.controller = JointImpedanceController(
            num_joints=self.robot_cfg.num_arm_joints,
            default_kp=np.array(self.robot_cfg.default_kp),
            default_kd=np.array(self.robot_cfg.default_kd),
            kp_range=(np.array(self.robot_cfg.kp_min), np.array(self.robot_cfg.kp_max)),
            effort_limits=np.array(self.robot_cfg.effort_limits),
        )

        # ---- Wiping mark manager ----
        self.mark_manager = WipingMarkManager(
            sphere_center=np.array(self.env_cfg.sphere_pos),
            sphere_radius=self.env_cfg.sphere_radius,
            num_marks=self.env_cfg.num_marks,
            wipe_threshold=self.env_cfg.wipe_threshold,
        )

        # ---- Reward computer ----
        self.reward_computer = RewardComputer(
            force_min=self.env_cfg.force_min,
            force_max=self.env_cfg.force_max,
        )

        # ---- PointNet encoder (lazy init) ----
        self.pointnet_encoder = pointnet_encoder
        self._pointnet_feature_dim = self.env_cfg.pointnet_feature_dim

        # ---- Define action and observation spaces ----
        n_joints = self.robot_cfg.num_arm_joints

        # Action: [delta_q (7), kp (7)] -> 14-dim
        self.action_space = spaces.Box(
            low=-1.0, high=1.0,
            shape=(n_joints * 2,),
            dtype=np.float32,
        )

        # Observation: dictionary space
        self.observation_space = spaces.Dict({
            "target_pose": spaces.Box(-10, 10, shape=(6,), dtype=np.float32),
            "ee_pose": spaces.Box(-10, 10, shape=(7,), dtype=np.float32),
            "contact_force": spaces.Box(-100, 100, shape=(3,), dtype=np.float32),
            "joint_pos": spaces.Box(-10, 10, shape=(n_joints,), dtype=np.float32),
            "point_cloud_features": spaces.Box(
                -10, 10,
                shape=(self._pointnet_feature_dim,),
                dtype=np.float32,
            ),
        })

        # ---- State tracking ----
        self._step_count = 0
        self._prev_joint_pos = None
        self._prev_ee_pos = None
        self._prev_marks = None
        self._total_marks_wiped = 0
        self._current_kp = np.array(self.robot_cfg.default_kp, dtype=np.float64)

        # ---- Rendering ----
        self._viewer = None
        self._renderer = None

    def _build_model(self) -> None:
        """Build or load the MuJoCo model."""
        mjcf_path = self.robot_cfg.mjcf_path

        # Generate MJCF if it doesn't exist
        if not os.path.exists(mjcf_path):
            print("[INFO] Generating MJCF model...")
            save_mjcf(
                output_path=mjcf_path,
                sphere_pos=self.env_cfg.sphere_pos,
                sphere_radius=self.env_cfg.sphere_radius,
            )

        # Load model
        try:
            self.model = mujoco.MjModel.from_xml_path(mjcf_path)
        except Exception as e:
            # If loading from file fails, try generating from string
            print(f"[WARN] Failed to load MJCF from {mjcf_path}: {e}")
            print("[INFO] Generating MJCF from string...")
            xml_string = generate_mjcf_xml(
                sphere_pos=self.env_cfg.sphere_pos,
                sphere_radius=self.env_cfg.sphere_radius,
                mesh_dir=os.path.join(
                    os.path.dirname(__file__), "..", "..", "assets", "meshes"
                ),
            )
            self.model = mujoco.MjModel.from_xml_string(xml_string)

        self.data = mujoco.MjData(self.model)

        # Set simulation timestep
        self.model.opt.timestep = self.env_cfg.sim_dt

        # Cache joint and actuator IDs
        self._joint_ids = []
        self._actuator_ids = []
        for name in self.robot_cfg.arm_joint_names:
            jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            self._joint_ids.append(jnt_id)
            act_name = f"act_{name}"
            act_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, act_name)
            self._actuator_ids.append(act_id)

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """Reset the environment.

        Args:
            seed: Random seed.
            options: Additional reset options.

        Returns:
            Tuple of (observation, info).
        """
        super().reset(seed=seed)

        # Reset MuJoCo
        mujoco.mj_resetData(self.model, self.data)

        # Set initial joint positions
        init_pos = np.array(self.robot_cfg.init_joint_pos, dtype=np.float64)
        if self.env_cfg.randomize_init_joints:
            noise = self.np_random.uniform(
                -self.env_cfg.init_joint_noise,
                self.env_cfg.init_joint_noise,
                size=init_pos.shape,
            )
            init_pos = init_pos + noise

        # Apply initial positions
        set_joint_positions(
            self.model, self.data,
            list(self.robot_cfg.arm_joint_names), init_pos,
        )

        # Randomize sphere position if configured
        if self.env_cfg.randomize_sphere_pos:
            sphere_body_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, "wiping_sphere"
            )
            base_pos = np.array(self.env_cfg.sphere_pos)
            noise = self.np_random.uniform(
                self.env_cfg.sphere_pos_range[0],
                self.env_cfg.sphere_pos_range[1],
                size=3,
            )
            new_pos = base_pos + noise
            # Update model body position
            self.model.body_pos[sphere_body_id] = new_pos

        # Forward to compute positions
        mujoco.mj_forward(self.model, self.data)

        # Reset controller
        q_current = get_joint_positions(
            self.model, self.data, list(self.robot_cfg.arm_joint_names)
        )
        self.controller.reset(q_current)

        # Reset wiping marks
        sphere_center = get_body_pos(self.model, self.data, "wiping_sphere")
        self.mark_manager.reset(sphere_center, rng=self.np_random)

        # Reset state tracking
        self._step_count = 0
        self._prev_joint_pos = q_current.copy()
        self._prev_ee_pos = self._get_ee_position()
        self._prev_marks = self.mark_manager.get_active_marks().copy()
        self._total_marks_wiped = 0
        self._current_kp = np.array(self.robot_cfg.default_kp, dtype=np.float64)

        # Reset reward computer
        self.reward_computer.reset()

        obs = self._get_observation()
        info = self._get_info()

        if self.render_mode == "human":
            self.render()

        return obs, info

    def step(
        self, action: np.ndarray
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        """Execute one environment step.

        Args:
            action: Action array of shape (14,). First 7: delta_q (scaled),
                    last 7: delta_kp (scaled, added to current kp).

        Returns:
            Tuple of (observation, reward, terminated, truncated, info).
        """
        n_joints = self.robot_cfg.num_arm_joints
        action = np.clip(action, -1.0, 1.0)

        # Decode action
        delta_q_raw = action[:n_joints]
        delta_kp_raw = action[n_joints:]

        # Scale delta_q
        delta_q = delta_q_raw * self.robot_cfg.delta_q_scale

        # Scale and apply delta_kp
        delta_kp = delta_kp_raw * self.robot_cfg.delta_kp_scale
        kp_min = np.array(self.robot_cfg.kp_min)
        kp_max = np.array(self.robot_cfg.kp_max)
        self._current_kp = np.clip(self._current_kp + delta_kp, kp_min, kp_max)
        kp = self._current_kp

        # Get current joint state
        q_current = get_joint_positions(
            self.model, self.data, list(self.robot_cfg.arm_joint_names)
        )

        # Update controller
        q_target = q_current + delta_q
        self.controller.set_target(q_target)
        self.controller.q_target = np.clip(
            self.controller.q_target,
            self.robot_cfg.joint_lower_limits,
            self.robot_cfg.joint_upper_limits
        )
        self.controller.set_gains(kp)

        # Apply control and simulate substeps
        for _ in range(self.env_cfg.substeps):
            self.controller.apply_to_mujoco(
                self.model, self.data, list(self.robot_cfg.arm_joint_names)
            )
            mujoco.mj_step(self.model, self.data)

        # Get new state
        q_new = get_joint_positions(
            self.model, self.data, list(self.robot_cfg.arm_joint_names)
        )
        ee_pos = self._get_ee_position()

        # Update wiping marks
        tool_pos = self._get_tool_position()
        marks_wiped = self.mark_manager.update_wiped_marks(tool_pos)
        self._total_marks_wiped += marks_wiped

        # Compute reward
        delta_q = self.controller.q_target - q_current
        reward_info = self._compute_reward(q_new, delta_q, ee_pos)
        reward = reward_info["total"]

        # Update state tracking
        self._prev_joint_pos = q_new.copy()
        self._prev_ee_pos = ee_pos.copy()
        self._prev_marks = self.mark_manager.get_active_marks().copy()
        self._step_count += 1

        # Check termination
        terminated = False
        truncated = self._step_count >= self.env_cfg.max_episode_steps

        # Early success: all marks wiped
        if self.mark_manager.all_wiped():
            terminated = True

        obs = self._get_observation()
        info = self._get_info()
        info["reward_info"] = reward_info
        info["marks_wiped"] = self._total_marks_wiped
        info["marks_remaining"] = self.mark_manager.num_active_marks()

        if self.render_mode == "human":
            self.render()

        return obs, reward, terminated, truncated, info

    def _get_observation(self) -> Dict[str, np.ndarray]:
        """Compute the current observation.

        Returns:
            Observation dictionary.
        """
        # Target pose (sphere center + euler orientation [0,0,0])
        sphere_pos = get_body_pos(self.model, self.data, "wiping_sphere")
        target_pose = np.concatenate([sphere_pos, np.zeros(3)]).astype(np.float32)

        # End-effector pose
        ee_pos = self._get_ee_position()
        ee_quat = get_body_quat(self.model, self.data, "end_effector_link")
        ee_pose = np.concatenate([ee_pos, ee_quat]).astype(np.float32)

        # Contact force from F/T sensor
        try:
            contact_force = get_sensor_data(
                self.model, self.data, "ft_force"
            ).astype(np.float32)
        except Exception:
            contact_force = np.zeros(3, dtype=np.float32)

        # Add noise
        if self.env_cfg.force_noise > 0:
            contact_force += self.np_random.normal(
                0, self.env_cfg.force_noise, size=3
            ).astype(np.float32)

        # Joint positions
        joint_pos = get_joint_positions(
            self.model, self.data, list(self.robot_cfg.arm_joint_names)
        ).astype(np.float32)

        if self.env_cfg.joint_pos_noise > 0:
            joint_pos += self.np_random.normal(
                0, self.env_cfg.joint_pos_noise, size=joint_pos.shape
            ).astype(np.float32)

        # Point cloud features
        active_marks = self.mark_manager.get_active_marks()
        active_normals = self.mark_manager.get_active_normals()
        if self.pointnet_encoder is not None and len(active_marks) > 0:
            # Pad or truncate to fixed size
            pc, normals = self.mark_manager.get_padded_point_cloud(
                self.env_cfg.max_points_input
            )
            pc_combined = np.concatenate([pc, normals], axis=-1)
            point_cloud_features = self.pointnet_encoder.encode(pc_combined)
        else:
            # Use simplified features: mean/std of active marks relative to tool
            point_cloud_features = self._compute_simple_pc_features(active_marks, active_normals)

        return {
            "target_pose": target_pose,
            "ee_pose": ee_pose,
            "contact_force": contact_force,
            "joint_pos": joint_pos,
            "point_cloud_features": point_cloud_features,
        }

    def _compute_simple_pc_features(self, marks: np.ndarray, normals: np.ndarray) -> np.ndarray:
        """Compute simplified point cloud features when PointNet is not available.

        Uses statistical features of mark positions relative to tool tip.

        Args:
            marks: Active mark positions, shape (N, 3).
            normals: Active mark normals, shape (N, 3).

        Returns:
            Feature vector, shape (pointnet_feature_dim,).
        """
        features = np.zeros(self._pointnet_feature_dim, dtype=np.float32)

        if len(marks) == 0:
            return features

        tool_pos = self._get_tool_position()
        relative = marks - tool_pos[None, :]

        # First 3: mean relative position
        features[:3] = relative.mean(axis=0)
        # Next 3: std of relative positions
        features[3:6] = relative.std(axis=0) if len(marks) > 1 else 0.0
        # Next 3: closest mark relative position
        dists = np.linalg.norm(relative, axis=1)
        features[6:9] = relative[np.argmin(dists)]
        # Next 1: number of active marks (normalized)
        features[9] = len(marks) / self.env_cfg.num_marks
        # Next 1: mean distance
        features[10] = dists.mean()
        # Next 1: min distance
        features[11] = dists.min()
        # Remaining: zero-padded

        return features

    def _compute_reward(
        self,
        q_new: np.ndarray,
        delta_q: np.ndarray,
        ee_pos: np.ndarray,
    ) -> Dict[str, float]:
        """Compute multi-stage reward.

        Args:
            q_new: New joint positions after step.
            delta_q: Applied joint deltas.
            ee_pos: Current end-effector position.

        Returns:
            Dictionary with individual reward terms and total.
        """
        # Get required state information
        sphere_center = get_body_pos(self.model, self.data, "wiping_sphere")
        tool_pos = self._get_tool_position()
        active_marks = self.mark_manager.get_active_marks()
        contact_force = get_sensor_data(self.model, self.data, "ft_force")

        # Velocities
        ee_vel, _ = get_body_vel(self.model, self.data, "end_effector_link")
        q_dot = get_joint_velocities(self.model, self.data, list(self.robot_cfg.arm_joint_names))

        # Desired vs actual joint position
        q_desired = self.controller.q_target
        q_actual = q_new

        # Check if tool is in contact with sphere
        tool_sphere_dist = np.linalg.norm(tool_pos - sphere_center) - self.env_cfg.sphere_radius
        in_target_region = tool_sphere_dist < 0.02  # within 2cm of surface

        return self.reward_computer.compute(
            tool_pos=tool_pos,
            sphere_center=sphere_center,
            sphere_radius=self.env_cfg.sphere_radius,
            active_marks=active_marks,
            prev_marks=self._prev_marks,
            contact_force=contact_force,
            ee_velocity=ee_vel,
            joint_velocity=q_dot,
            q_desired=q_desired,
            q_actual=q_actual,
            in_target_region=in_target_region,
        )

    def _get_ee_position(self) -> np.ndarray:
        """Get end-effector position in world frame."""
        return get_body_pos(self.model, self.data, "end_effector_link")

    def _get_tool_position(self) -> np.ndarray:
        """Get tool tip position in world frame."""
        try:
            return get_site_pos(self.model, self.data, "tool_tip")
        except Exception:
            return get_body_pos(self.model, self.data, "wiping_tool")

    def _get_info(self) -> Dict[str, Any]:
        """Get auxiliary information."""
        return {
            "step": self._step_count,
            "controller_state": self.controller.get_state(),
            "marks_remaining": self.mark_manager.num_active_marks(),
            "total_marks": self.env_cfg.num_marks,
        }

    def render(self):
        """Render the environment."""
        if self.render_mode == "human":
            if self._viewer is None:
                self._viewer = mujoco.viewer.launch_passive(
                    self.model, self.data
                )
            self._viewer.sync()
        elif self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, 480, 640)
            self._renderer.update_scene(self.data)
            return self._renderer.render()

    def close(self):
        """Clean up resources."""
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


# Register as a Gymnasium environment
gym.register(
    id="KinovaWiping-v0",
    entry_point="rl_manipulation.envs.wiping_env:WipingEnv",
    max_episode_steps=500,
)
