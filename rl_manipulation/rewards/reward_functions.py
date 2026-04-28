"""Multi-stage reward functions for the wiping task.

Implements all reward terms from the project spec:
- R_d(S): Phased distance reward (approach + wiping)
- R_b(S): Wiping reward (Hausdorff-based continuity)
- R_t(S): Trajectory tracking reward
- R_v(S): Velocity penalty
- R_f(S): Contact force reward (safety-critical)
"""

import numpy as np
from typing import Dict, Optional

from ..utils.math_utils import hausdorff_distance


class RewardComputer:
    """Computes all reward terms for the wiping task.

    The total reward is a weighted sum of individual terms:
        R = w_d * R_d + w_b * R_b + w_t * R_t + w_v * R_v + w_f * R_f

    Weights can be adjusted dynamically by the reward scheduler
    during training.

    Args:
        force_min: Minimum desired contact force (N).
        force_max: Maximum safe contact force (N).
        distance_threshold: Distance threshold for phased reward switch (m).
        weights: Dict of reward weights.
    """

    def __init__(
        self,
        force_min: float = 5.0,
        force_max: float = 10.0,
        distance_threshold: float = 0.10,
        weights: Optional[Dict[str, float]] = None,
    ):
        self.force_min = force_min
        self.force_max = force_max
        self.distance_threshold = distance_threshold

        # Default weights
        self.weights = {
            "distance": 1.0,
            "wiping": 2.0,
            "tracking": 0.5,
            "velocity": 5.0,
            "force": 3.0,
        }
        if weights is not None:
            self.weights.update(weights)

        # Internal state for Hausdorff computation
        self._prev_newly_wiped_positions = None
        self._step_count = 0

    def reset(self):
        """Reset internal state at episode start."""
        self._prev_newly_wiped_positions = None
        self._step_count = 0

    def set_weights(self, weights: Dict[str, float]) -> None:
        """Update reward weights (for schedule-based adjustment).

        Args:
            weights: Dictionary of weight_name -> value.
        """
        self.weights.update(weights)

    def compute(
        self,
        tool_pos: np.ndarray,
        sphere_center: np.ndarray,
        sphere_radius: float,
        active_marks: np.ndarray,
        prev_marks: np.ndarray,
        contact_force: np.ndarray,
        ee_velocity: np.ndarray,
        joint_velocity: np.ndarray,
        q_desired: np.ndarray,
        q_actual: np.ndarray,
        in_target_region: bool,
    ) -> Dict[str, float]:
        """Compute all reward terms.

        Args:
            tool_pos: Tool tip position, shape (3,).
            sphere_center: Sphere center position, shape (3,).
            sphere_radius: Sphere radius.
            active_marks: Currently active mark positions, shape (N, 3).
            prev_marks: Previous step active mark positions, shape (M, 3).
            contact_force: Contact force vector at F/T sensor, shape (3,).
            ee_velocity: End-effector linear velocity, shape (3,).
            joint_velocity: Current joint velocities, shape (n_joints,).
            q_desired: Desired (target) joint positions, shape (n_joints,).
            q_actual: Actual joint positions, shape (n_joints,).
            in_target_region: Whether tool is in the wiping region.

        Returns:
            Dictionary with individual rewards and 'total'.
        """
        self._step_count += 1

        r_d = self._distance_reward(tool_pos, sphere_center, sphere_radius, active_marks)
        r_b = self._wiping_reward(active_marks, prev_marks, tool_pos)
        r_t = self._tracking_reward(q_desired, q_actual)
        r_v = self._velocity_reward(ee_velocity, joint_velocity)
        r_f = self._force_reward(contact_force, in_target_region)

        total = (
            self.weights["distance"] * r_d +
            self.weights["wiping"] * r_b +
            self.weights["tracking"] * r_t +
            self.weights["velocity"] * r_v +
            self.weights["force"] * r_f
        )

        return {
            "distance": r_d,
            "wiping": r_b,
            "tracking": r_t,
            "velocity": r_v,
            "force": r_f,
            "total": total,
            "weights": self.weights.copy(),
        }

    def _distance_reward(
        self,
        tool_pos: np.ndarray,
        sphere_center: np.ndarray,
        sphere_radius: float,
        active_marks: np.ndarray,
    ) -> float:
        """Phased distance reward R_d(S).

        Phase 1 (distance > threshold): Penalize distance from tool to
                 sphere surface. Encourages approach.
        Phase 2 (distance <= threshold): Reward proximity to active marks.
                 Encourages precise wiping.

        Args:
            tool_pos: Tool position.
            sphere_center: Sphere center.
            sphere_radius: Sphere radius.
            active_marks: Active mark positions.

        Returns:
            Distance reward value.
        """
        # Distance from tool to sphere surface
        tool_to_center = np.linalg.norm(tool_pos - sphere_center)
        surface_dist = abs(tool_to_center - sphere_radius)

        if surface_dist > self.distance_threshold:
            # Phase 1: Penalize distance to sphere surface
            # Use tanh kernel for smooth gradient
            reward = -np.tanh(surface_dist / 0.2)
        else:
            # Phase 2: Reward proximity to wiping marks
            if len(active_marks) == 0:
                reward = 1.0  # all marks wiped - maximum reward
            else:
                # Mean distance to all active marks
                distances = np.linalg.norm(active_marks - tool_pos[None, :], axis=1)
                mean_dist = np.mean(distances)
                # Reward inversely proportional to mean distance
                reward = 1.0 - np.tanh(mean_dist / 0.1)

        return float(reward)

    def _wiping_reward(
        self,
        active_marks: np.ndarray,
        prev_marks: np.ndarray,
        tool_pos: np.ndarray,
    ) -> float:
        """Wiping reward R_b(S) based on mark removal and continuity.

        Rewards successful mark removal while penalizing discontinuous
        (jumping) wiping patterns using Hausdorff distance.

        Args:
            active_marks: Current active marks.
            prev_marks: Previous active marks.
            tool_pos: Current tool position.

        Returns:
            Wiping reward value.
        """
        # Count newly wiped marks
        n_prev = len(prev_marks) if prev_marks is not None else 0
        n_current = len(active_marks)
        newly_wiped = max(0, n_prev - n_current)

        if newly_wiped == 0:
            return 0.0

        # Base reward for wiping marks
        reward = float(newly_wiped) * 0.5

        # Continuity penalty via Hausdorff distance
        if prev_marks is not None and len(prev_marks) > 0 and len(active_marks) > 0:
            h_dist = hausdorff_distance(active_marks, prev_marks)

            # If Hausdorff distance is large, the wiping pattern jumped
            # Apply discount factor
            if h_dist > 0.05:  # 5cm threshold for discontinuity
                continuity_discount = np.exp(-h_dist / 0.1)
                reward *= continuity_discount

        return float(reward)

    def _tracking_reward(
        self,
        q_desired: np.ndarray,
        q_actual: np.ndarray,
    ) -> float:
        """Trajectory tracking reward R_t(S).

        Penalizes deviation between desired and actual joint positions.
        Encourages the policy to generate commands that the impedance
        controller can accurately track.

        Args:
            q_desired: Desired joint positions.
            q_actual: Actual joint positions.

        Returns:
            Tracking reward (negative penalty).
        """
        error = np.linalg.norm(q_desired - q_actual)
        # Negative penalty, scaled by squared error
        return float(-error ** 2)

    def _velocity_reward(self, ee_velocity: np.ndarray, joint_velocity: np.ndarray) -> float:
        """Velocity penalty R_v(S).

        Penalizes excessive end-effector and joint velocity to prevent dangerous
        fast movements in the workspace.

        Args:
            ee_velocity: End-effector linear velocity, shape (3,).
            joint_velocity: Current joint velocities, shape (n_joints,).

        Returns:
            Velocity reward (negative penalty).
        """
        ee_speed = np.linalg.norm(ee_velocity)
        j_speed = np.linalg.norm(joint_velocity)
        # Soft penalty that increases with speed
        return float(-(ee_speed ** 2) - 0.5 * (j_speed ** 2))

    def _force_reward(
        self,
        contact_force: np.ndarray,
        in_target_region: bool,
    ) -> float:
        """Contact force reward R_f(S).

        Two sub-terms:
        1. R_f,f: Strict penalty for ANY force in non-target regions
        2. R_f,c: Reward for maintaining force in [force_min, force_max]
                  in the target wiping region

        Args:
            contact_force: Contact force vector, shape (3,).
            in_target_region: Whether tool is contacting the target.

        Returns:
            Force reward value.
        """
        force_magnitude = np.linalg.norm(contact_force)

        if not in_target_region:
            # R_f,f: ANY force outside target is severely penalized
            if force_magnitude > 0.5:  # small threshold to avoid sensor noise
                return float(-5.0 * force_magnitude)
            return 0.0
        else:
            # R_f,c: Force should be in [force_min, force_max]
            if force_magnitude < self.force_min:
                # Below minimum - penalize proportionally
                deficit = self.force_min - force_magnitude
                return float(-deficit / self.force_min)
            elif force_magnitude > self.force_max:
                # Above maximum - penalize proportionally (safety critical!)
                excess = force_magnitude - self.force_max
                return float(-2.0 * excess / self.force_max)
            else:
                # In safe range - positive reward!
                # Bonus for being closer to the center of the range
                center = (self.force_min + self.force_max) / 2.0
                deviation = abs(force_magnitude - center)
                max_deviation = (self.force_max - self.force_min) / 2.0
                return float(1.0 - deviation / max_deviation)
