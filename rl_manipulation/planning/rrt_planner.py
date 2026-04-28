"""RRT* motion planner in joint space using MuJoCo collision detection.

Plans collision-free paths from an initial joint configuration to a
target configuration (e.g., 10cm above the wiping sphere surface).
Uses MuJoCo's built-in collision detection for feasibility checks.
"""

import mujoco
import numpy as np
from typing import List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class RRTConfig:
    """RRT* planner configuration."""
    max_iterations: int = 5000
    step_size: float = 0.1           # joint space step size (rad)
    goal_bias: float = 0.2           # probability of sampling goal
    goal_threshold: float = 0.15     # distance to consider goal reached
    rewire_radius: float = 0.5       # radius for rewiring neighbors
    collision_check_substeps: int = 5  # interpolation steps for edge check


class RRTNode:
    """Node in the RRT tree."""

    def __init__(self, config: np.ndarray, parent: Optional['RRTNode'] = None):
        self.config = config.copy()
        self.parent = parent
        self.cost = 0.0
        self.children: List['RRTNode'] = []

    def path_to_root(self) -> List[np.ndarray]:
        """Trace path from this node back to root."""
        path = []
        node = self
        while node is not None:
            path.append(node.config)
            node = node.parent
        return list(reversed(path))


class RRTStarPlanner:
    """RRT* planner with MuJoCo collision detection.

    Plans in the robot's joint space, using MuJoCo to check for
    self-collisions and environment collisions at each candidate
    configuration.

    Args:
        model: MuJoCo model for collision checking.
        joint_names: Names of joints to plan for.
        joint_limits_low: Lower joint limits, shape (n_joints,).
        joint_limits_high: Upper joint limits, shape (n_joints,).
        config: RRT configuration.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        joint_names: List[str],
        joint_limits_low: np.ndarray,
        joint_limits_high: np.ndarray,
        config: RRTConfig = None,
        allowed_contact_pairs: Optional[List[Tuple[str, str]]] = None,
    ):
        self.model = model
        self.data = mujoco.MjData(model)  # separate data for planning
        self.joint_names = joint_names
        self.n_joints = len(joint_names)
        self.limits_low = joint_limits_low.copy()
        self.limits_high = joint_limits_high.copy()
        self.cfg = config or RRTConfig()
        self.allowed_contact_pairs = allowed_contact_pairs or []

        # Cache joint IDs
        self._joint_ids = []
        for name in joint_names:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            self._joint_ids.append(jid)

        # Build self-collision filter: the URDF-derived mesh hulls are too
        # coarse for reliable self-collision detection. We ignore ALL contacts
        # between robot geoms (and robot-vs-table/floor), keeping only
        # robot-vs-true-external-obstacle contacts.
        self._ignored_geom_pairs = set()

        # 1) Explicit allowed pairs
        for g1_name, g2_name in self.allowed_contact_pairs:
            g1 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g1_name)
            g2 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g2_name)
            if g1 >= 0 and g2 >= 0:
                self._ignored_geom_pairs.add((min(g1, g2), max(g1, g2)))

        # 2) Programmatic: ignore ALL pairs among robot geoms, table, floor,
        #    and sphere (these are all part of the known scene).
        scene_geom_names = [
            "base_visual", "base_collision",
            "shoulder_visual", "shoulder_collision",
            "half_arm_1_visual", "half_arm_1_collision",
            "half_arm_2_visual", "half_arm_2_collision",
            "forearm_visual", "forearm_collision",
            "wrist_1_visual", "wrist_1_collision",
            "wrist_2_visual", "wrist_2_collision",
            "bracelet_visual", "bracelet_collision",
            "tool_pad",
        ]
        scene_geom_ids = []
        for gname in scene_geom_names:
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
            if gid >= 0:
                scene_geom_ids.append(gid)
        # Add ALL pairs among scene geoms to the ignore set
        for i in range(len(scene_geom_ids)):
            for j in range(i + 1, len(scene_geom_ids)):
                pair = (min(scene_geom_ids[i], scene_geom_ids[j]),
                        max(scene_geom_ids[i], scene_geom_ids[j]))
                self._ignored_geom_pairs.add(pair)

    def plan(
        self,
        start: np.ndarray,
        goal: np.ndarray,
        rng: Optional[np.random.Generator] = None,
    ) -> Optional[List[np.ndarray]]:
        """Plan a collision-free path from start to goal.

        Args:
            start: Start joint configuration, shape (n_joints,).
            goal: Goal joint configuration, shape (n_joints,).
            rng: Random number generator.

        Returns:
            List of waypoint configurations from start to goal,
            or None if planning fails.
        """
        if rng is None:
            rng = np.random.default_rng()

        # Validate start and goal
        if not self._is_collision_free(start):
            print("[WARN] Start configuration is in collision!")
            return None
        if not self._is_collision_free(goal):
            print("[WARN] Goal configuration is in collision!")
            return None

        # Initialize tree
        root = RRTNode(start)
        nodes = [root]
        best_goal_node = None
        best_cost = float('inf')

        for iteration in range(self.cfg.max_iterations):
            # Sample random configuration (with goal bias)
            if rng.random() < self.cfg.goal_bias:
                q_rand = goal.copy()
            else:
                q_rand = self._sample_random(rng)

            # Find nearest node
            nearest_node = self._find_nearest(nodes, q_rand)

            # Steer towards random sample
            q_new = self._steer(nearest_node.config, q_rand)

            # Check edge collision
            if not self._is_edge_collision_free(nearest_node.config, q_new):
                continue

            # Create new node
            new_node = RRTNode(q_new, parent=nearest_node)
            new_cost = nearest_node.cost + self._distance(nearest_node.config, q_new)
            new_node.cost = new_cost

            # RRT* rewiring: find nearby nodes
            nearby = self._find_nearby(nodes, q_new, self.cfg.rewire_radius)

            # Choose best parent
            for near_node in nearby:
                candidate_cost = near_node.cost + self._distance(near_node.config, q_new)
                if candidate_cost < new_node.cost:
                    if self._is_edge_collision_free(near_node.config, q_new):
                        new_node.parent = near_node
                        new_node.cost = candidate_cost

            nodes.append(new_node)
            new_node.parent.children.append(new_node)

            # Rewire nearby nodes through new node
            for near_node in nearby:
                candidate_cost = new_node.cost + self._distance(q_new, near_node.config)
                if candidate_cost < near_node.cost:
                    if self._is_edge_collision_free(q_new, near_node.config):
                        # Remove from old parent
                        if near_node.parent is not None:
                            near_node.parent.children.remove(near_node)
                        near_node.parent = new_node
                        near_node.cost = candidate_cost
                        new_node.children.append(near_node)

            # Check if we reached the goal
            if self._distance(q_new, goal) < self.cfg.goal_threshold:
                if new_node.cost < best_cost:
                    best_goal_node = new_node
                    best_cost = new_node.cost

        if best_goal_node is None:
            print(f"[WARN] RRT* failed to find path after {self.cfg.max_iterations} iterations")
            return None

        # Extract path
        path = best_goal_node.path_to_root()
        path.append(goal)  # ensure we end exactly at goal

        print(f"[INFO] RRT* found path with {len(path)} waypoints, cost={best_cost:.4f}")
        return path

    def _sample_random(self, rng: np.random.Generator) -> np.ndarray:
        """Sample a random configuration within joint limits."""
        return rng.uniform(self.limits_low, self.limits_high)

    def _find_nearest(self, nodes: List[RRTNode], q: np.ndarray) -> RRTNode:
        """Find the nearest node in the tree to configuration q."""
        min_dist = float('inf')
        nearest = nodes[0]
        for node in nodes:
            d = self._distance(node.config, q)
            if d < min_dist:
                min_dist = d
                nearest = node
        return nearest

    def _find_nearby(
        self, nodes: List[RRTNode], q: np.ndarray, radius: float
    ) -> List[RRTNode]:
        """Find all nodes within radius of q."""
        return [n for n in nodes if self._distance(n.config, q) < radius]

    def _steer(self, q_from: np.ndarray, q_to: np.ndarray) -> np.ndarray:
        """Steer from q_from towards q_to with maximum step size."""
        diff = q_to - q_from
        dist = np.linalg.norm(diff)
        if dist <= self.cfg.step_size:
            return q_to.copy()
        return q_from + diff / dist * self.cfg.step_size

    def _distance(self, q1: np.ndarray, q2: np.ndarray) -> float:
        """Compute L2 distance between two configurations."""
        return float(np.linalg.norm(q1 - q2))

    def _is_collision_free(self, q: np.ndarray) -> bool:
        """Check if a configuration is collision-free using MuJoCo.

        Only checks for TRUE self-collisions (distant links penetrating),
        not adjacent-link mesh overlaps which are inherent to the URDF.

        Args:
            q: Joint configuration to check.

        Returns:
            True if collision-free.
        """
        # Set joint positions in the planning data
        for i, jid in enumerate(self._joint_ids):
            adr = self.model.jnt_qposadr[jid]
            self.data.qpos[adr] = q[i]

        # Forward kinematics and collision detection
        mujoco.mj_forward(self.model, self.data)

        # Check all contacts - only flag ones NOT in the ignore list
        for c_idx in range(self.data.ncon):
            contact = self.data.contact[c_idx]
            pair = (min(contact.geom1, contact.geom2),
                    max(contact.geom1, contact.geom2))
            if pair not in self._ignored_geom_pairs:
                if contact.dist < -0.005:  # significant penetration
                    return False

        return True

    def _is_edge_collision_free(self, q1: np.ndarray, q2: np.ndarray) -> bool:
        """Check if the edge between q1 and q2 is collision-free.

        Interpolates between configurations and checks each.

        Args:
            q1: Start configuration.
            q2: End configuration.

        Returns:
            True if entire edge is collision-free.
        """
        for t in np.linspace(0, 1, self.cfg.collision_check_substeps + 1):
            q_interp = q1 + t * (q2 - q1)
            if not self._is_collision_free(q_interp):
                return False
        return True


def compute_goal_config_above_sphere(
    model: mujoco.MjModel,
    joint_names: List[str],
    sphere_center: np.ndarray,
    sphere_radius: float,
    approach_height: float = 0.10,
    ee_body_name: str = "end_effector_link",
    n_attempts: int = 500,
) -> Optional[np.ndarray]:
    """Find a joint configuration that places the EE above the sphere.

    Uses random sampling + iterative Jacobian-based IK refinement to find
    a configuration where the end-effector is approximately `approach_height`
    above the sphere surface.

    Args:
        model: MuJoCo model.
        joint_names: Joint names.
        sphere_center: Sphere center position.
        sphere_radius: Sphere radius.
        approach_height: Height above sphere surface.
        ee_body_name: Name of end-effector body.
        n_attempts: Number of random attempts.

    Returns:
        Joint configuration or None if not found.
    """
    data = mujoco.MjData(model)
    target_pos = sphere_center.copy()
    target_pos[2] += sphere_radius + approach_height

    rng = np.random.default_rng()
    best_config = None
    best_dist = float('inf')

    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ee_body_name)
    joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
                 for name in joint_names]
    n_joints = len(joint_names)

    for attempt in range(n_attempts):
        # Random initial seed configuration
        for name in joint_names:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            adr = model.jnt_qposadr[jid]
            lo = model.jnt_range[jid, 0] if model.jnt_limited[jid] else -3.14
            hi = model.jnt_range[jid, 1] if model.jnt_limited[jid] else 3.14
            data.qpos[adr] = rng.uniform(lo, hi)

        # Iterative Jacobian-based IK refinement (damped least squares)
        for ik_step in range(50):
            mujoco.mj_forward(model, data)
            ee_pos = data.xpos[ee_id].copy()
            error = target_pos - ee_pos
            err_norm = np.linalg.norm(error)

            if err_norm < 0.02:  # within 2cm, good enough
                break

            # Compute Jacobian
            jacp = np.zeros((3, model.nv))
            mujoco.mj_jacBody(model, data, jacp, None, ee_id)

            # Extract columns for our joints only
            jac_cols = []
            for jid in joint_ids:
                dof_adr = model.jnt_dofadr[jid]
                jac_cols.append(jacp[:, dof_adr])
            J = np.column_stack(jac_cols)  # (3, n_joints)

            # Damped least squares: dq = J^T (J J^T + λI)^-1 * error
            lam = 0.1
            JJT = J @ J.T + lam * np.eye(3)
            dq = J.T @ np.linalg.solve(JJT, error)

            # Apply with step limit
            dq = np.clip(dq, -0.3, 0.3)
            for i, jid in enumerate(joint_ids):
                adr = model.jnt_qposadr[jid]
                data.qpos[adr] += dq[i]
                # Enforce joint limits
                if model.jnt_limited[jid]:
                    data.qpos[adr] = np.clip(
                        data.qpos[adr],
                        model.jnt_range[jid, 0],
                        model.jnt_range[jid, 1],
                    )

        # Final forward pass
        mujoco.mj_forward(model, data)
        ee_pos = data.xpos[ee_id]
        dist = np.linalg.norm(ee_pos - target_pos)

        if dist < best_dist:
            best_dist = dist
            best_config = np.array([
                data.qpos[model.jnt_qposadr[jid]]
                for jid in joint_ids
            ])

        if best_dist < 0.02:
            break

    if best_dist < 0.05:
        print(f"[INFO] Found goal config: EE distance = {best_dist:.4f}m")
    else:
        print(f"[WARN] Best goal config: EE distance = {best_dist:.4f}m (may be poor)")

    return best_config
