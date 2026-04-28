"""Wiping mark point cloud management utilities.

Handles:
- Generating synthetic wiping marks on spherical surfaces
- Tracking which marks have been wiped
- Computing point cloud features for RL observations
- Hausdorff distance between consecutive point cloud snapshots
"""

import numpy as np
from typing import Optional, Tuple

from ..utils.math_utils import hausdorff_distance, sample_sphere_points


class WipingMarkManager:
    """Manages wiping marks on a spherical surface.

    Marks are generated on the upper hemisphere of the target sphere.
    During wiping, marks are removed when the tool tip comes within
    a threshold distance. The manager tracks wiping progress and
    provides point cloud data for the RL observation.

    Attributes:
        sphere_center: Center of the target sphere, shape (3,).
        sphere_radius: Radius of the target sphere.
        num_marks: Total number of marks.
        marks: All mark positions, shape (num_marks, 3).
        active_mask: Boolean mask of still-active marks, shape (num_marks,).
    """

    def __init__(
        self,
        sphere_center: np.ndarray = np.array([0.5, 0.0, 0.25]),
        sphere_radius: float = 0.15,
        num_marks: int = 50,
        wipe_threshold: float = 0.015,
    ):
        """Initialize the wiping mark manager.

        Args:
            sphere_center: Center of the wiping sphere.
            sphere_radius: Radius of the wiping sphere.
            num_marks: Number of marks to generate.
            wipe_threshold: Distance threshold to consider a mark wiped.
        """
        self.sphere_center = sphere_center.copy()
        self.sphere_radius = sphere_radius
        self.num_marks = num_marks
        self.wipe_threshold = wipe_threshold

        # Initialize marks (will be overwritten on reset)
        self.marks = np.zeros((num_marks, 3))
        self.normals = np.zeros((num_marks, 3))
        self.active_mask = np.ones(num_marks, dtype=bool)
        self._prev_active_count = num_marks

    def reset(
        self,
        sphere_center: Optional[np.ndarray] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """Reset marks by generating new ones on the sphere surface.

        Args:
            sphere_center: Optional new sphere center position.
            rng: Random number generator.

        Returns:
            Initial mark positions, shape (num_marks, 3).
        """
        if sphere_center is not None:
            self.sphere_center = sphere_center.copy()

        if rng is None:
            rng = np.random.default_rng()

        # Generate marks on the upper hemisphere (reachable by the arm)
        self.marks, self.normals = self._generate_marks_on_hemisphere(rng)
        self.active_mask = np.ones(self.num_marks, dtype=bool)
        self._prev_active_count = self.num_marks

        return self.marks.copy()

    def _generate_marks_on_hemisphere(self, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        """Generate marks distributed on the upper hemisphere.

        Uses polar coordinates to sample points on the hemisphere
        facing upward (z > sphere_center_z).

        Args:
            rng: Random number generator.

        Returns:
            Tuple of:
            - Mark positions, shape (num_marks, 3).
            - Mark normals (pointing inside), shape (num_marks, 3).
        """
        marks = []
        normals = []
        for _ in range(self.num_marks):
            # Sample on upper 60% of hemisphere for reachability
            theta = rng.uniform(0, np.pi * 0.4)  # polar angle from top
            phi = rng.uniform(0, 2 * np.pi)       # azimuthal angle

            x = self.sphere_radius * np.sin(theta) * np.cos(phi)
            y = self.sphere_radius * np.sin(theta) * np.sin(phi)
            z = self.sphere_radius * np.cos(theta)
            
            p = np.array([x, y, z])
            marks.append(self.sphere_center + p)
            # Normal vector pointing into the sphere (perpendicular to surface)
            normals.append(-p / self.sphere_radius)

        return np.array(marks), np.array(normals)

    def update_wiped_marks(self, tool_pos: np.ndarray) -> int:
        """Update mark states based on tool position.

        Marks within wipe_threshold of the tool tip are marked as wiped.

        Args:
            tool_pos: Current tool tip position, shape (3,).

        Returns:
            Number of newly wiped marks in this update.
        """
        if not np.any(self.active_mask):
            return 0

        active_marks = self.marks[self.active_mask]
        distances = np.linalg.norm(active_marks - tool_pos[None, :], axis=1)

        # Find marks within threshold
        wiped = distances < self.wipe_threshold

        # Update mask
        active_indices = np.where(self.active_mask)[0]
        newly_wiped = 0
        for i, idx in enumerate(active_indices):
            if wiped[i]:
                self.active_mask[idx] = False
                newly_wiped += 1

        return newly_wiped

    def get_active_marks(self) -> np.ndarray:
        """Get positions of still-active (un-wiped) marks.

        Returns:
            Active mark positions, shape (N_active, 3).
        """
        return self.marks[self.active_mask].copy()

    def get_active_normals(self) -> np.ndarray:
        """Get inward normal vectors of still-active (un-wiped) marks.

        Returns:
            Active mark normals, shape (N_active, 3).
        """
        return self.normals[self.active_mask].copy()

    def get_padded_point_cloud(self, max_points: int) -> Tuple[np.ndarray, np.ndarray]:
        """Get point cloud and normals padded/truncated to fixed size.

        Args:
            max_points: Fixed size for the output.

        Returns:
            Tuple of:
            - Point cloud, shape (max_points, 3). Padded with zeros.
            - Normals, shape (max_points, 3). Padded with zeros.
        """
        active_marks = self.get_active_marks()
        active_normals = self.get_active_normals()
        
        res_marks = np.zeros((max_points, 3), dtype=np.float32)
        res_normals = np.zeros((max_points, 3), dtype=np.float32)

        if len(active_marks) == 0:
            return res_marks, res_normals

        if len(active_marks) <= max_points:
            res_marks[:len(active_marks)] = active_marks
            res_normals[:len(active_normals)] = active_normals
        else:
            # Subsample
            indices = np.random.choice(len(active_marks), max_points, replace=False)
            res_marks = active_marks[indices]
            res_normals = active_normals[indices]

        return res_marks, res_normals

    def get_point_cloud_mask(self, max_points: int) -> np.ndarray:
        """Get validity mask for padded point cloud.

        Args:
            max_points: Size of padded point cloud.

        Returns:
            Boolean mask, shape (max_points,). True for valid points.
        """
        n_active = self.num_active_marks()
        mask = np.zeros(max_points, dtype=bool)
        mask[:min(n_active, max_points)] = True
        return mask

    def num_active_marks(self) -> int:
        """Get number of still-active marks."""
        return int(np.sum(self.active_mask))

    def all_wiped(self) -> bool:
        """Check if all marks have been wiped."""
        return not np.any(self.active_mask)

    def wiping_progress(self) -> float:
        """Get wiping progress as fraction [0, 1]."""
        return 1.0 - self.num_active_marks() / max(self.num_marks, 1)

    def compute_hausdorff_to_prev(self, prev_marks: np.ndarray) -> float:
        """Compute Hausdorff distance between current and previous active marks.

        Used to detect discontinuous wiping patterns (jumping around).

        Args:
            prev_marks: Previous active mark positions, shape (N_prev, 3).

        Returns:
            Hausdorff distance.
        """
        current_marks = self.get_active_marks()
        return hausdorff_distance(current_marks, prev_marks)

    def get_nearest_mark_distance(self, tool_pos: np.ndarray) -> float:
        """Get distance from tool to nearest active mark.

        Args:
            tool_pos: Tool tip position, shape (3,).

        Returns:
            Distance to nearest mark (or large value if no marks remain).
        """
        active = self.get_active_marks()
        if len(active) == 0:
            return 0.0
        distances = np.linalg.norm(active - tool_pos[None, :], axis=1)
        return float(np.min(distances))

    def get_mean_mark_distance(self, tool_pos: np.ndarray) -> float:
        """Get mean distance from tool to all active marks.

        Args:
            tool_pos: Tool tip position, shape (3,).

        Returns:
            Mean distance to active marks.
        """
        active = self.get_active_marks()
        if len(active) == 0:
            return 0.0
        distances = np.linalg.norm(active - tool_pos[None, :], axis=1)
        return float(np.mean(distances))
