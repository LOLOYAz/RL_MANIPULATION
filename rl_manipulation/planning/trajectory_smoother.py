"""Trajectory smoother for converting geometric paths to smooth trajectories.

Converts RRT waypoint sequences into smooth, time-parameterized trajectories
with continuous velocity and acceleration profiles, suitable for AMP training.

Methods:
- Cubic spline interpolation for smooth position profiles
- Velocity/acceleration limit enforcement
- Time parameterization with trapezoidal velocity profiles
"""

import numpy as np
from typing import List, Optional, Tuple
from dataclasses import dataclass
from scipy import interpolate


@dataclass
class TrajectoryPoint:
    """A single trajectory point with timing information."""
    timestamp: float      # seconds
    positions: np.ndarray  # joint positions (n_joints,)
    velocities: np.ndarray  # joint velocities (n_joints,)
    accelerations: Optional[np.ndarray] = None  # joint accelerations


@dataclass
class Trajectory:
    """A complete smooth trajectory."""
    timestamps: np.ndarray        # (T,)
    positions: np.ndarray         # (T, n_joints)
    velocities: np.ndarray        # (T, n_joints)
    accelerations: np.ndarray     # (T, n_joints)
    duration: float               # total duration in seconds

    def to_numpy(self) -> np.ndarray:
        """Convert to numpy array format for saving.

        Returns:
            Array of shape (T, 1 + 2*n_joints) containing
            [timestamp, positions, velocities] per timestep.
        """
        return np.column_stack([
            self.timestamps[:, None],
            self.positions,
            self.velocities,
        ])

    @classmethod
    def from_numpy(cls, data: np.ndarray, n_joints: int = 7) -> 'Trajectory':
        """Load from numpy array format.

        Args:
            data: Array of shape (T, 1 + 2*n_joints).
            n_joints: Number of joints.

        Returns:
            Trajectory object.
        """
        timestamps = data[:, 0]
        positions = data[:, 1:1+n_joints]
        velocities = data[:, 1+n_joints:1+2*n_joints]
        # Compute accelerations via finite differences
        dt = np.diff(timestamps, prepend=timestamps[0] - (timestamps[1] - timestamps[0]))
        dt = np.maximum(dt, 1e-6)
        accelerations = np.diff(velocities, axis=0, prepend=velocities[:1])
        accelerations = accelerations / dt[:, None]
        return cls(
            timestamps=timestamps,
            positions=positions,
            velocities=velocities,
            accelerations=accelerations,
            duration=float(timestamps[-1] - timestamps[0]),
        )


class TrajectorySmoother:
    """Converts geometric paths to smooth, dynamically feasible trajectories.

    Uses cubic spline interpolation with velocity/acceleration constraints
    to produce smooth trajectories suitable for robot execution and
    AMP training data.

    Args:
        velocity_limits: Maximum joint velocities, shape (n_joints,).
        acceleration_limits: Maximum joint accelerations, shape (n_joints,).
        dt: Time resolution for the output trajectory.
    """

    def __init__(
        self,
        velocity_limits: np.ndarray = None,
        acceleration_limits: np.ndarray = None,
        dt: float = 0.02,  # 50Hz control rate
    ):
        if velocity_limits is None:
            velocity_limits = np.array([1.3963, 1.3963, 1.3963, 1.3963, 1.2218, 1.2218, 1.2218])
        if acceleration_limits is None:
            acceleration_limits = velocity_limits * 2.0  # reasonable default

        self.vel_limits = velocity_limits
        self.acc_limits = acceleration_limits
        self.dt = dt

    def smooth(
        self,
        waypoints: List[np.ndarray],
        velocity_scale: float = 0.5,
    ) -> Trajectory:
        """Smooth a sequence of waypoints into a continuous trajectory.

        Steps:
        1. Compute path-length parameterization
        2. Apply trapezoidal velocity profile for timing
        3. Fit cubic spline through waypoints
        4. Resample at fixed dt with velocity/acceleration limits

        Args:
            waypoints: List of joint configurations, each shape (n_joints,).
            velocity_scale: Fraction of max velocity to use (0-1).

        Returns:
            Smooth trajectory.
        """
        waypoints = np.array(waypoints)
        n_points, n_joints = waypoints.shape

        if n_points < 2:
            # Degenerate case: single point
            return Trajectory(
                timestamps=np.array([0.0]),
                positions=waypoints,
                velocities=np.zeros_like(waypoints),
                accelerations=np.zeros_like(waypoints),
                duration=0.0,
            )

        # Step 1: Compute cumulative path-length parameter
        diffs = np.diff(waypoints, axis=0)
        segment_lengths = np.linalg.norm(diffs, axis=1)
        cum_lengths = np.concatenate([[0], np.cumsum(segment_lengths)])
        total_length = cum_lengths[-1]

        if total_length < 1e-6:
            return Trajectory(
                timestamps=np.array([0.0]),
                positions=waypoints[:1],
                velocities=np.zeros((1, n_joints)),
                accelerations=np.zeros((1, n_joints)),
                duration=0.0,
            )

        # Normalize to [0, 1]
        s_params = cum_lengths / total_length

        # Step 2: Time parameterization via trapezoidal velocity profile
        # Max velocity along the path (joint-space limited)
        v_max = np.min(self.vel_limits * velocity_scale)
        a_max = np.min(self.acc_limits * velocity_scale)

        # Trapezoidal motion profile
        duration = self._compute_trapezoidal_time(total_length, v_max, a_max)

        # Step 3: Cubic spline interpolation
        if n_points >= 4:
            # Use cubic spline for smooth interpolation
            splines = []
            for j in range(n_joints):
                spline = interpolate.CubicSpline(
                    s_params, waypoints[:, j],
                    bc_type='clamped',  # zero velocity at endpoints
                )
                splines.append(spline)
        else:
            # Use linear interpolation for few points
            splines = []
            for j in range(n_joints):
                spline = interpolate.interp1d(
                    s_params, waypoints[:, j],
                    kind='linear', fill_value='extrapolate',
                )
                splines.append(spline)

        # Step 4: Resample at fixed dt
        n_steps = max(int(duration / self.dt) + 1, 2)
        timestamps = np.linspace(0, duration, n_steps)

        # Map time to path parameter using trapezoidal profile
        s_of_t = np.array([
            self._trapezoidal_s_of_t(t, duration, total_length, v_max, a_max)
            for t in timestamps
        ])

        # Evaluate splines
        positions = np.zeros((n_steps, n_joints))
        velocities = np.zeros((n_steps, n_joints))
        for j in range(n_joints):
            positions[:, j] = splines[j](s_of_t / total_length)
            if hasattr(splines[j], 'derivative'):
                # Cubic spline derivative
                ds_dt = np.gradient(s_of_t, timestamps)
                ds_ds_norm = 1.0 / total_length
                vel_spline = splines[j].derivative()
                velocities[:, j] = vel_spline(s_of_t / total_length) * ds_ds_norm * ds_dt
            else:
                # Finite differences
                velocities[:, j] = np.gradient(positions[:, j], timestamps)

        # Clip velocities to limits
        for j in range(n_joints):
            velocities[:, j] = np.clip(
                velocities[:, j],
                -self.vel_limits[j],
                self.vel_limits[j],
            )

        # Ensure zero velocity at endpoints
        velocities[0] = 0.0
        velocities[-1] = 0.0

        # Compute accelerations
        accelerations = np.gradient(velocities, timestamps, axis=0)
        for j in range(n_joints):
            accelerations[:, j] = np.clip(
                accelerations[:, j],
                -self.acc_limits[j],
                self.acc_limits[j],
            )

        return Trajectory(
            timestamps=timestamps,
            positions=positions,
            velocities=velocities,
            accelerations=accelerations,
            duration=duration,
        )

    def _compute_trapezoidal_time(
        self, distance: float, v_max: float, a_max: float
    ) -> float:
        """Compute duration for trapezoidal velocity profile.

        Args:
            distance: Total path distance.
            v_max: Maximum velocity.
            a_max: Maximum acceleration.

        Returns:
            Total time to traverse the path.
        """
        # Time to accelerate to v_max
        t_accel = v_max / a_max
        # Distance during acceleration
        d_accel = 0.5 * a_max * t_accel**2

        if 2 * d_accel >= distance:
            # Triangular profile (never reach v_max)
            return 2 * np.sqrt(distance / a_max)
        else:
            # Trapezoidal profile
            d_cruise = distance - 2 * d_accel
            t_cruise = d_cruise / v_max
            return 2 * t_accel + t_cruise

    def _trapezoidal_s_of_t(
        self, t: float, T: float, D: float, v_max: float, a_max: float
    ) -> float:
        """Compute path parameter s at time t for trapezoidal profile.

        Args:
            t: Current time.
            T: Total duration.
            D: Total distance.
            v_max: Maximum velocity.
            a_max: Maximum acceleration.

        Returns:
            Path parameter s in [0, D].
        """
        t_accel = v_max / a_max
        d_accel = 0.5 * a_max * t_accel**2

        if 2 * d_accel >= D:
            # Triangular profile
            t_accel = np.sqrt(D / a_max)
            if t <= t_accel:
                return 0.5 * a_max * t**2
            else:
                t_decel = t - t_accel
                v_peak = a_max * t_accel
                return d_accel + v_peak * t_decel - 0.5 * a_max * t_decel**2
        else:
            # Trapezoidal profile
            d_cruise = D - 2 * d_accel
            t_cruise = d_cruise / v_max

            if t <= t_accel:
                return 0.5 * a_max * t**2
            elif t <= t_accel + t_cruise:
                return d_accel + v_max * (t - t_accel)
            else:
                t_decel = t - t_accel - t_cruise
                return d_accel + d_cruise + v_max * t_decel - 0.5 * a_max * t_decel**2

        return min(max(0, D), D)


def save_trajectories(
    trajectories: List[Trajectory], filepath: str, n_joints: int = 7
) -> None:
    """Save multiple trajectories to a .npy file.

    Format: List of arrays, each (T_i, 1 + 2*n_joints).

    Args:
        trajectories: List of trajectories.
        filepath: Output file path.
        n_joints: Number of joints.
    """
    data_list = [traj.to_numpy() for traj in trajectories]
    np.save(filepath, np.array(data_list, dtype=object), allow_pickle=True)
    print(f"[INFO] Saved {len(trajectories)} trajectories to {filepath}")


def load_trajectories(filepath: str, n_joints: int = 7) -> List[Trajectory]:
    """Load trajectories from a .npy file.

    Args:
        filepath: Input file path.
        n_joints: Number of joints.

    Returns:
        List of trajectories.
    """
    data_list = np.load(filepath, allow_pickle=True)
    trajectories = []
    for data in data_list:
        trajectories.append(Trajectory.from_numpy(data, n_joints))
    print(f"[INFO] Loaded {len(trajectories)} trajectories from {filepath}")
    return trajectories
