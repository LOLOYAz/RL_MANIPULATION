"""MuJoCo utility functions for model manipulation and sensor reading."""

import mujoco
import numpy as np
from typing import Optional, Tuple, List


def get_body_pos(model: mujoco.MjModel, data: mujoco.MjData, body_name: str) -> np.ndarray:
    """Get the world position of a body.

    Args:
        model: MuJoCo model.
        data: MuJoCo data.
        body_name: Name of the body.

    Returns:
        Position vector, shape (3,).
    """
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    return data.xpos[body_id].copy()


def get_body_quat(model: mujoco.MjModel, data: mujoco.MjData, body_name: str) -> np.ndarray:
    """Get the world orientation (quaternion w,x,y,z) of a body.

    Args:
        model: MuJoCo model.
        data: MuJoCo data.
        body_name: Name of the body.

    Returns:
        Quaternion (w, x, y, z), shape (4,).
    """
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    return data.xquat[body_id].copy()


def get_body_vel(
    model: mujoco.MjModel, data: mujoco.MjData, body_name: str
) -> Tuple[np.ndarray, np.ndarray]:
    """Get the linear and angular velocity of a body in world frame.

    Args:
        model: MuJoCo model.
        data: MuJoCo data.
        body_name: Name of the body.

    Returns:
        Tuple of (linear_vel, angular_vel), each shape (3,).
    """
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jacBody(model, data, jacp, jacr, body_id)
    lin_vel = jacp @ data.qvel
    ang_vel = jacr @ data.qvel
    return lin_vel.copy(), ang_vel.copy()


def get_site_pos(model: mujoco.MjModel, data: mujoco.MjData, site_name: str) -> np.ndarray:
    """Get the world position of a site.

    Args:
        model: MuJoCo model.
        data: MuJoCo data.
        site_name: Name of the site.

    Returns:
        Position vector, shape (3,).
    """
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    return data.site_xpos[site_id].copy()


def get_sensor_data(
    model: mujoco.MjModel, data: mujoco.MjData, sensor_name: str
) -> np.ndarray:
    """Get data from a named sensor.

    Args:
        model: MuJoCo model.
        data: MuJoCo data.
        sensor_name: Name of the sensor.

    Returns:
        Sensor data array.
    """
    sensor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, sensor_name)
    adr = model.sensor_adr[sensor_id]
    dim = model.sensor_dim[sensor_id]
    return data.sensordata[adr:adr + dim].copy()


def get_joint_positions(
    model: mujoco.MjModel, data: mujoco.MjData, joint_names: List[str]
) -> np.ndarray:
    """Get positions for specified joints.

    Args:
        model: MuJoCo model.
        data: MuJoCo data.
        joint_names: List of joint names.

    Returns:
        Joint positions array, shape (len(joint_names),).
    """
    positions = []
    for name in joint_names:
        jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        adr = model.jnt_qposadr[jnt_id]
        positions.append(data.qpos[adr])
    return np.array(positions)


def get_joint_velocities(
    model: mujoco.MjModel, data: mujoco.MjData, joint_names: List[str]
) -> np.ndarray:
    """Get velocities for specified joints.

    Args:
        model: MuJoCo model.
        data: MuJoCo data.
        joint_names: List of joint names.

    Returns:
        Joint velocities array, shape (len(joint_names),).
    """
    velocities = []
    for name in joint_names:
        jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        adr = model.jnt_dofadr[jnt_id]
        velocities.append(data.qvel[adr])
    return np.array(velocities)


def set_joint_positions(
    model: mujoco.MjModel, data: mujoco.MjData,
    joint_names: List[str], positions: np.ndarray
) -> None:
    """Set positions for specified joints.

    Args:
        model: MuJoCo model.
        data: MuJoCo data.
        joint_names: List of joint names.
        positions: Joint positions to set.
    """
    for i, name in enumerate(joint_names):
        jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        adr = model.jnt_qposadr[jnt_id]
        data.qpos[adr] = positions[i]


def get_contact_forces(
    model: mujoco.MjModel, data: mujoco.MjData,
    geom_name_1: str, geom_name_2: Optional[str] = None
) -> np.ndarray:
    """Get contact forces involving specified geom(s).

    Args:
        model: MuJoCo model.
        data: MuJoCo data.
        geom_name_1: First geom name to check contacts for.
        geom_name_2: Optional second geom name. If None, sum all contacts
                     involving geom_name_1.

    Returns:
        Total contact force vector, shape (3,).
    """
    geom_id_1 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name_1)
    geom_id_2 = None
    if geom_name_2 is not None:
        geom_id_2 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name_2)

    total_force = np.zeros(3)
    for i in range(data.ncon):
        contact = data.contact[i]
        g1, g2 = contact.geom1, contact.geom2

        match = False
        if geom_id_2 is None:
            match = (g1 == geom_id_1) or (g2 == geom_id_1)
        else:
            match = ((g1 == geom_id_1 and g2 == geom_id_2) or
                     (g1 == geom_id_2 and g2 == geom_id_1))

        if match:
            # Get contact force in world frame
            c_force = np.zeros(6)
            mujoco.mj_contactForce(model, data, i, c_force)
            # Transform normal force to world frame
            frame = contact.frame.reshape(3, 3)
            force_world = frame.T @ c_force[:3]
            total_force += force_world

    return total_force


def check_collision(
    model: mujoco.MjModel, data: mujoco.MjData,
    exclude_geom_pairs: Optional[List[Tuple[str, str]]] = None
) -> bool:
    """Check if any contacts exist (optionally excluding specified pairs).

    Args:
        model: MuJoCo model.
        data: MuJoCo data.
        exclude_geom_pairs: List of (geom_name_1, geom_name_2) pairs to exclude.

    Returns:
        True if any (non-excluded) contacts exist.
    """
    exclude_ids = set()
    if exclude_geom_pairs:
        for g1_name, g2_name in exclude_geom_pairs:
            g1 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g1_name)
            g2 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g2_name)
            exclude_ids.add((min(g1, g2), max(g1, g2)))

    for i in range(data.ncon):
        contact = data.contact[i]
        pair = (min(contact.geom1, contact.geom2), max(contact.geom1, contact.geom2))
        if pair not in exclude_ids:
            return True
    return False
