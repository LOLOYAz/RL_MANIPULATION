"""Joint-space impedance controller for the Kinova Gen3 arm.

Implements: τ = Kp * (q_target - q) - Kd * q_dot
with dynamically adjustable Kp and Kd gains per joint.
"""

import mujoco
import numpy as np
from typing import Optional, Tuple


class JointImpedanceController:
    """Joint-space impedance controller with dynamic gain tuning.

    The controller computes torques as:
        τ_i = Kp_i * (q_target_i - q_i) - Kd_i * q_dot_i

    The RL agent can adjust Kp dynamically (Kd is derived from Kp via
    a damping ratio), allowing the robot to vary its compliance.

    Attributes:
        num_joints: Number of controlled joints.
        kp: Current stiffness gains, shape (num_joints,).
        kd: Current damping gains, shape (num_joints,).
        q_target: Current target joint positions, shape (num_joints,).
    """

    def __init__(
        self,
        num_joints: int = 7,
        default_kp: np.ndarray = None,
        default_kd: np.ndarray = None,
        kp_range: Tuple[np.ndarray, np.ndarray] = None,
        effort_limits: np.ndarray = None,
    ):
        """Initialize the impedance controller.

        Args:
            num_joints: Number of joints to control.
            default_kp: Default stiffness gains per joint.
            default_kd: Default damping gains per joint.
            kp_range: Tuple of (kp_min, kp_max) per joint.
            effort_limits: Maximum torque per joint.
        """
        self.num_joints = num_joints

        # Set defaults
        if default_kp is None:
            default_kp = np.array([300.0, 300.0, 300.0, 300.0, 200.0, 200.0, 200.0])
        if default_kd is None:
            default_kd = np.array([10.0, 10.0, 10.0, 10.0, 5.0, 5.0, 5.0])

        self.default_kp = np.array(default_kp[:num_joints], dtype=np.float64)
        self.default_kd = np.array(default_kd[:num_joints], dtype=np.float64)

        # Dynamic damping ratio array: ζ_i = Kd_i / sqrt(Kp_i)
        self.damping_ratio = self.default_kd / np.sqrt(self.default_kp)

        # Gain limits
        if kp_range is not None:
            self.kp_min = np.array(kp_range[0][:num_joints], dtype=np.float64)
            self.kp_max = np.array(kp_range[1][:num_joints], dtype=np.float64)
        else:
            self.kp_min = np.full(num_joints, 30.0)
            self.kp_max = np.full(num_joints, 600.0)

        # Effort limits
        if effort_limits is not None:
            self.effort_limits = np.array(effort_limits[:num_joints], dtype=np.float64)
        else:
            self.effort_limits = np.array([39.0, 39.0, 39.0, 39.0, 9.0, 9.0, 9.0])

        # Current state
        self.kp = self.default_kp.copy()
        self.kd = self.default_kd.copy()
        self.q_target = np.zeros(num_joints)

    def reset(self, q_init: np.ndarray) -> None:
        """Reset controller state.

        Args:
            q_init: Initial joint positions to use as target.
        """
        self.q_target = q_init.copy()
        self.kp = self.default_kp.copy()
        self.kd = self.default_kd.copy()

    def set_gains(self, kp: np.ndarray, kd: Optional[np.ndarray] = None) -> None:
        """Set impedance gains.

        Args:
            kp: Desired stiffness gains, shape (num_joints,).
            kd: Optional damping gains. If None, computed from kp using
                damping ratio.
        """
        self.kp = np.clip(kp, self.kp_min, self.kp_max)
        if kd is not None:
            self.kd = np.clip(kd, 0.1, 100.0)
        else:
            # Setting dynamic damping explicitly to Kd = ζ * sqrt(Kp)
            self.kd = self.damping_ratio * np.sqrt(self.kp)

    def set_target(self, q_target: np.ndarray) -> None:
        """Set target joint positions.

        Args:
            q_target: Desired joint positions, shape (num_joints,).
        """
        self.q_target = q_target.copy()

    def update_target_delta(self, delta_q: np.ndarray, q_current: np.ndarray) -> None:
        """Update target by adding a position delta.

        Args:
            delta_q: Joint position increments, shape (num_joints,).
            q_current: Current joint positions for integration.
        """
        self.q_target = self.q_target + delta_q

    def compute_torques(
        self, q_current: np.ndarray, q_dot_current: np.ndarray
    ) -> np.ndarray:
        """Compute impedance control torques.

        τ = Kp * (q_target - q) - Kd * q_dot

        Args:
            q_current: Current joint positions, shape (num_joints,).
            q_dot_current: Current joint velocities, shape (num_joints,).

        Returns:
            Control torques, shape (num_joints,), clipped to effort limits.
        """
        # Position error
        pos_error = self.q_target - q_current

        # Impedance control law
        torques = self.kp * pos_error - self.kd * q_dot_current

        # Clip to effort limits
        torques = np.clip(torques, -self.effort_limits, self.effort_limits)

        return torques

    def apply_to_mujoco(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        joint_names: list,
    ) -> None:
        """Apply impedance control directly to MuJoCo actuators.

        This method updates the MuJoCo position actuator gains (kp) and
        sets the control targets. MuJoCo's position actuator handles:
            force = kp * (ctrl - q) + kd * (0 - q_dot)
        where kd is set via the joint damping parameter.

        Args:
            model: MuJoCo model.
            data: MuJoCo data state.
            joint_names: List of joint names corresponding to actuators.
        """
        for i, name in enumerate(joint_names):
            # Find actuator for this joint
            act_name = f"act_{name}"
            act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, act_name)
            if act_id < 0:
                continue

            # Set the position target (ctrl)
            data.ctrl[act_id] = self.q_target[i]

            # Update actuator stiffness (gainprm[0] = kp for position actuator)
            model.actuator_gainprm[act_id, 0] = self.kp[i]

            # Update joint damping for the corresponding joint
            jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jnt_id >= 0:
                model.dof_damping[model.jnt_dofadr[jnt_id]] = self.kd[i]

    def get_state(self) -> dict:
        """Get current controller state for logging.

        Returns:
            Dictionary with current Kp, Kd, and target.
        """
        return {
            "kp": self.kp.copy(),
            "kd": self.kd.copy(),
            "q_target": self.q_target.copy(),
        }
