"""MuJoCo MJCF scene builder for the Kinova wiping task.

Generates a complete MuJoCo XML model including:
- Kinova Gen3 7-DOF arm (from existing mesh files)
- Wiping tool attached to end-effector
- Spherical target with wiping marks
- F/T sensor, contact sensors
- Table, ground, lighting
"""

import os
import numpy as np
from typing import List, Tuple

# Path to asset and mesh directories
_MJLAB_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_ASSET_DIR = os.path.join(_MJLAB_DIR, "assets")
_MESH_DIR = os.path.join(_ASSET_DIR, "meshes")


def generate_mjcf_xml(
    sphere_pos: Tuple[float, float, float] = (0.5, 0.0, 0.25),
    sphere_radius: float = 0.15,
    mark_positions: np.ndarray = None,
    mesh_dir: str = None,
    output_path: str = None,
) -> str:
    """Generate the complete MJCF XML string for the wiping task scene.

    Args:
        sphere_pos: Position of the wiping target sphere.
        sphere_radius: Radius of the sphere.
        mark_positions: Optional (N, 3) array of mark positions on sphere.
        mesh_dir: Path to mesh directory (only used for from_xml_string fallback).
        output_path: Path where the XML will be saved. Used to compute
                     a relative meshdir for portability.

    Returns:
        MJCF XML string.
    """
    # Compute meshdir relative to the output XML location for portability.
    # If the XML lives at assets/kinova_gen3_wiping.xml and meshes at
    # assets/meshes/, then meshdir should be "meshes".
    if output_path is not None:
        xml_dir = os.path.dirname(os.path.abspath(output_path))
        abs_mesh = os.path.abspath(mesh_dir if mesh_dir else _MESH_DIR)
        meshdir_value = os.path.relpath(abs_mesh, xml_dir)
    elif mesh_dir is not None:
        meshdir_value = os.path.realpath(mesh_dir)
    else:
        meshdir_value = os.path.realpath(_MESH_DIR)

    xml = f"""<?xml version="1.0" ?>
<mujoco model="kinova_wiping">
  <compiler angle="radian" meshdir="{meshdir_value}" autolimits="true"/>

  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicit">
    <flag contact="enable" />
  </option>

  <default>
    <joint armature="0.01" damping="0.1" />
    <geom condim="4" friction="1.0 0.005 0.0001" />
    <motor ctrlrange="-1.0 1.0" />
  </default>

  <asset>
    <!-- Kinova arm meshes (visual) -->
    <mesh name="base_link"           file="visual/base_link.STL" scale="1 1 1"/>
    <mesh name="shoulder_link"       file="visual/shoulder_link.STL" scale="1 1 1"/>
    <mesh name="half_arm_1_link"     file="visual/half_arm_1_link.STL" scale="1 1 1"/>
    <mesh name="half_arm_2_link"     file="visual/half_arm_2_link.STL" scale="1 1 1"/>
    <mesh name="forearm_link"        file="visual/forearm_link.STL" scale="1 1 1"/>
    <mesh name="spherical_wrist_1"   file="visual/spherical_wrist_1_link.STL" scale="1 1 1"/>
    <mesh name="spherical_wrist_2"   file="visual/spherical_wrist_2_link.STL" scale="1 1 1"/>
    <mesh name="bracelet_link"       file="visual/bracelet_no_vision_link.STL" scale="1 1 1"/>

    <!-- Kinova arm meshes (collision) -->
    <mesh name="base_link_col"       file="collision/base_link.STL" scale="1 1 1"/>
    <mesh name="shoulder_link_col"   file="collision/shoulder_link.STL" scale="1 1 1"/>
    <mesh name="half_arm_1_col"      file="collision/half_arm_1_link.STL" scale="1 1 1"/>
    <mesh name="half_arm_2_col"      file="collision/half_arm_2_link.STL" scale="1 1 1"/>
    <mesh name="forearm_link_col"    file="collision/forearm_link.STL" scale="1 1 1"/>
    <mesh name="sph_wrist_1_col"     file="collision/spherical_wrist_1_link.STL" scale="1 1 1"/>
    <mesh name="sph_wrist_2_col"     file="collision/spherical_wrist_2_link.STL" scale="1 1 1"/>
    <mesh name="bracelet_col"        file="collision/bracelet_no_vision_link.STL" scale="1 1 1"/>

    <!-- Materials -->
    <material name="robot_grey"  rgba="0.75 0.75 0.75 1"/>
    <material name="robot_dark"  rgba="0.3 0.3 0.3 1"/>
    <material name="table_wood"  rgba="0.6 0.45 0.3 1"/>
    <material name="sphere_blue" rgba="0.3 0.5 0.8 0.6"/>
    <material name="tool_green"  rgba="0.3 0.8 0.4 1"/>
    <material name="mark_red"    rgba="0.9 0.1 0.1 1"/>
    <material name="floor_grey"  rgba="0.8 0.8 0.8 1"/>
  </asset>

  <worldbody>
    <!-- Ground plane -->
    <geom name="floor" type="plane" size="2 2 0.01" pos="0 0 -1.05"
          material="floor_grey" contype="1" conaffinity="1"/>

    <!-- Table -->
    <body name="table" pos="0.55 0 -0.02">
      <geom name="table_top" type="box" size="0.4 0.6 0.02"
            material="table_wood" mass="50" contype="1" conaffinity="1"/>
    </body>

    <!-- Light -->
    <light pos="0.5 0 1.5" dir="0 0 -1" diffuse="0.8 0.8 0.8" specular="0.3 0.3 0.3"/>
    <light pos="-0.5 0.5 1.0" dir="0.5 -0.5 -1" diffuse="0.4 0.4 0.4"/>

    <!-- ========== Kinova Gen3 Robot Arm ========== -->
    <body name="base_link" pos="0 0 0">
      <!-- Fixed to world -->
      <inertial pos="0 0 0" mass="0.01" diaginertia="0.001 0.001 0.001"/>

      <body name="arm_base_link" pos="0 0 0" euler="1.5708 0 -3.14159">
        <inertial pos="-0.000648 -0.000166 0.084487" mass="1.697"
                  fullinertia="0.004622 0.004495 0.002079 9e-06 6e-05 9e-06"/>
        <geom name="base_visual" type="mesh" mesh="base_link"
              euler="1.57 0 0" material="robot_grey" contype="0" conaffinity="0" group="1"/>
        <geom name="base_collision" type="mesh" mesh="base_link_col"
              euler="1.57 0 0" contype="1" conaffinity="1" group="0"/>

        <!-- Joint 1 -->
        <body name="shoulder_link" pos="0 -0.15643 0" euler="-1.5708 0 0">
          <joint name="joint_1" type="hinge" axis="0 0 1"
                 range="-6.2832 6.2832" damping="1.0" armature="0.1"/>
          <inertial pos="-2.3e-05 -0.010364 -0.07336" mass="1.3773"
                    fullinertia="0.00457 0.004831 0.001409 1e-06 2e-06 0.000448"/>
          <geom name="shoulder_visual" type="mesh" mesh="shoulder_link"
                material="robot_grey" contype="0" conaffinity="0" group="1"/>
          <geom name="shoulder_collision" type="mesh" mesh="shoulder_link_col"
                contype="1" conaffinity="1" group="0"/>

          <!-- Joint 2 -->
          <body name="half_arm_1_link" pos="0 0.005375 -0.12838" euler="1.5708 0 0">
            <joint name="joint_2" type="hinge" axis="0 0 1"
                   range="-2.24 2.24" damping="1.0" armature="0.1"/>
            <inertial pos="-4.4e-05 -0.09958 -0.013278" mass="1.1636"
                      fullinertia="0.011088 0.001072 0.011255 5e-06 0 -0.000691"/>
            <geom name="half_arm_1_visual" type="mesh" mesh="half_arm_1_link"
                  material="robot_grey" contype="0" conaffinity="0" group="1"/>
            <geom name="half_arm_1_collision" type="mesh" mesh="half_arm_1_col"
                  contype="1" conaffinity="1" group="0"/>

            <!-- Joint 3 -->
            <body name="half_arm_2_link" pos="0 -0.21038 -0.006375" euler="-1.5708 0 0">
              <joint name="joint_3" type="hinge" axis="0 0 1"
                     range="-6.2832 6.2832" damping="1.0" armature="0.1"/>
              <inertial pos="-4.4e-05 -0.006641 -0.117892" mass="1.1636"
                        fullinertia="0.010932 0.001156 0.011127 0 6e-06 0.000606"/>
              <geom name="half_arm_2_visual" type="mesh" mesh="half_arm_2_link"
                    material="robot_grey" contype="0" conaffinity="0" group="1"/>
              <geom name="half_arm_2_collision" type="mesh" mesh="half_arm_2_col"
                    contype="1" conaffinity="1" group="0"/>

              <!-- Joint 4 -->
              <body name="forearm_link" pos="0 0.006375 -0.21038" euler="1.5708 0 0">
                <joint name="joint_4" type="hinge" axis="0 0 1"
                       range="-2.57 2.57" damping="0.5" armature="0.05"/>
                <inertial pos="-1.8e-05 -0.075478 -0.015006" mass="0.9302"
                          fullinertia="0.008147 0.000631 0.008316 0 1e-06 0.000501"/>
                <geom name="forearm_visual" type="mesh" mesh="forearm_link"
                      material="robot_dark" contype="0" conaffinity="0" group="1"/>
                <geom name="forearm_collision" type="mesh" mesh="forearm_link_col"
                      contype="1" conaffinity="1" group="0"/>

                <!-- Joint 5 -->
                <body name="spherical_wrist_1_link" pos="0 -0.20843 -0.006375" euler="-1.5708 0 0">
                  <joint name="joint_5" type="hinge" axis="0 0 1"
                         range="-6.2832 6.2832" damping="0.3" armature="0.03"/>
                  <inertial pos="1e-05 -0.009432 -0.063883" mass="0.6781"
                            fullinertia="0.001596 0.001607 0.000399 0 0 0.000256"/>
                  <geom name="wrist_1_visual" type="mesh" mesh="spherical_wrist_1"
                        material="robot_dark" contype="0" conaffinity="0" group="1"/>
                  <geom name="wrist_1_collision" type="mesh" mesh="sph_wrist_1_col"
                        contype="1" conaffinity="1" group="0"/>

                  <!-- Joint 6 -->
                  <body name="spherical_wrist_2_link" pos="0 0.00017505 -0.10593" euler="1.5708 0 0">
                    <joint name="joint_6" type="hinge" axis="0 0 1"
                           range="-2.09 2.09" damping="0.3" armature="0.03"/>
                    <inertial pos="1e-05 -0.045483 -0.00965" mass="0.6781"
                              fullinertia="0.001641 0.00041 0.001641 0 0 -0.000278"/>
                    <geom name="wrist_2_visual" type="mesh" mesh="spherical_wrist_2"
                          material="robot_grey" contype="0" conaffinity="0" group="1"/>
                    <geom name="wrist_2_collision" type="mesh" mesh="sph_wrist_2_col"
                          contype="1" conaffinity="1" group="0"/>

                    <!-- Joint 7 -->
                    <body name="bracelet_link" pos="0 -0.10593 -0.00017505" euler="-1.5708 0 0">
                      <joint name="joint_7" type="hinge" axis="0 0 1"
                             range="-6.2832 6.2832" damping="0.2" armature="0.02"/>
                      <inertial pos="0.000281 -0.011402 -0.029798" mass="0.5"
                                fullinertia="0.0003 0.0003 0.0003 0 0 0"/>
                      <geom name="bracelet_visual" type="mesh" mesh="bracelet_link"
                            material="robot_dark" contype="0" conaffinity="0" group="1"/>
                      <geom name="bracelet_collision" type="mesh" mesh="bracelet_col"
                            contype="1" conaffinity="1" group="0"/>

                      <!-- End-effector link (fixed) -->
                      <body name="end_effector_link" pos="0 0 -0.061525" euler="3.14159 0 0">
                        <inertial pos="0 0 -0.02" mass="0.1"
                                  diaginertia="0.0001 0.0001 0.0001"/>

                        <!-- Wiping tool (flat circular pad) -->
                        <body name="wiping_tool" pos="0 0 -0.05">
                          <inertial pos="0 0 0" mass="0.05"
                                    diaginertia="0.00001 0.00001 0.00001"/>
                          <geom name="tool_pad" type="cylinder" size="0.03 0.005"
                                material="tool_green" contype="1" conaffinity="1"
                                friction="0.8 0.01 0.001" mass="0.05"/>
                          <!-- Force/Torque sensor site -->
                          <site name="ft_sensor_site" pos="0 0 0.005" size="0.005"/>
                          <!-- Tool tip site for EE tracking -->
                          <site name="tool_tip" pos="0 0 -0.005" size="0.003"
                                rgba="1 0 0 1"/>
                        </body>

                        <!-- EE site for position tracking -->
                        <site name="ee_site" pos="0 0 0" size="0.005"
                              rgba="0 1 0 0.5"/>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <!-- ========== Wiping Target (Sphere) ========== -->
    <body name="wiping_sphere" pos="{sphere_pos[0]} {sphere_pos[1]} {sphere_pos[2]}">
      <geom name="sphere_surface" type="sphere" size="{sphere_radius}"
            material="sphere_blue" mass="{5.0}" contype="1" conaffinity="1"
            friction="0.5 0.01 0.001"/>
      <!-- Sphere site for position tracking -->
      <site name="sphere_center" pos="0 0 0" size="0.005" rgba="0 0 1 0.5"/>
{_generate_mark_sites(sphere_radius, mark_positions)}
    </body>
  </worldbody>

  <!-- ========== Actuators (Joint-Space Impedance) ========== -->
  <!-- Using position actuators with configurable kp (stiffness) -->
  <!-- kd (damping) is handled by the joint damping parameter -->
  <actuator>
    <position name="act_joint_1" joint="joint_1" kp="300"
              ctrlrange="-6.2832 6.2832" forcerange="-39 39"/>
    <position name="act_joint_2" joint="joint_2" kp="300"
              ctrlrange="-2.24 2.24" forcerange="-39 39"/>
    <position name="act_joint_3" joint="joint_3" kp="300"
              ctrlrange="-6.2832 6.2832" forcerange="-39 39"/>
    <position name="act_joint_4" joint="joint_4" kp="300"
              ctrlrange="-2.57 2.57" forcerange="-39 39"/>
    <position name="act_joint_5" joint="joint_5" kp="200"
              ctrlrange="-6.2832 6.2832" forcerange="-9 9"/>
    <position name="act_joint_6" joint="joint_6" kp="200"
              ctrlrange="-2.09 2.09" forcerange="-9 9"/>
    <position name="act_joint_7" joint="joint_7" kp="200"
              ctrlrange="-6.2832 6.2832" forcerange="-9 9"/>
  </actuator>

  <!-- ========== Sensors ========== -->
  <sensor>
    <!-- Force/Torque sensor at wrist -->
    <force name="ft_force" site="ft_sensor_site"/>
    <torque name="ft_torque" site="ft_sensor_site"/>

    <!-- Joint position and velocity sensors -->
    <jointpos name="jpos_1" joint="joint_1"/>
    <jointpos name="jpos_2" joint="joint_2"/>
    <jointpos name="jpos_3" joint="joint_3"/>
    <jointpos name="jpos_4" joint="joint_4"/>
    <jointpos name="jpos_5" joint="joint_5"/>
    <jointpos name="jpos_6" joint="joint_6"/>
    <jointpos name="jpos_7" joint="joint_7"/>

    <jointvel name="jvel_1" joint="joint_1"/>
    <jointvel name="jvel_2" joint="joint_2"/>
    <jointvel name="jvel_3" joint="joint_3"/>
    <jointvel name="jvel_4" joint="joint_4"/>
    <jointvel name="jvel_5" joint="joint_5"/>
    <jointvel name="jvel_6" joint="joint_6"/>
    <jointvel name="jvel_7" joint="joint_7"/>

    <!-- End-effector position/orientation -->
    <framepos name="ee_pos" objtype="site" objname="ee_site"/>
    <framequat name="ee_quat" objtype="site" objname="ee_site"/>
    <framelinvel name="ee_linvel" objtype="site" objname="ee_site"/>

    <!-- Tool contact force sensor (touch) -->
    <touch name="tool_touch" site="ft_sensor_site"/>
  </sensor>
</mujoco>
"""
    return xml


def _generate_mark_sites(
    sphere_radius: float,
    mark_positions: np.ndarray = None,
) -> str:
    """Generate XML for wiping mark sites on the sphere surface.

    Args:
        sphere_radius: Radius of the sphere.
        mark_positions: (N, 3) positions relative to sphere center.
                       If None, generates default marks.

    Returns:
        XML string for mark sites.
    """
    if mark_positions is None:
        # Generate default marks on upper hemisphere
        rng = np.random.default_rng(42)
        n_marks = 50
        mark_positions = []
        for _ in range(n_marks):
            # Sample on upper hemisphere for reachability
            theta = rng.uniform(0, np.pi / 2)  # polar (upper hemisphere)
            phi = rng.uniform(0, 2 * np.pi)    # azimuthal
            x = sphere_radius * np.sin(theta) * np.cos(phi)
            y = sphere_radius * np.sin(theta) * np.sin(phi)
            z = sphere_radius * np.cos(theta)
            mark_positions.append([x, y, z])
        mark_positions = np.array(mark_positions)

    lines = []
    for i, pos in enumerate(mark_positions):
        lines.append(
            f'      <site name="mark_{i}" pos="{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}" '
            f'size="0.005" rgba="0.9 0.1 0.1 1" group="2"/>'
        )
    return "\n".join(lines)


def save_mjcf(
    output_path: str = None,
    sphere_pos: Tuple[float, float, float] = (0.5, 0.0, 0.25),
    sphere_radius: float = 0.15,
) -> str:
    """Generate and save the MJCF model file.

    Args:
        output_path: Where to save the XML file.
        sphere_pos: Position of wiping sphere.
        sphere_radius: Radius of wiping sphere.

    Returns:
        Path to the saved file.
    """
    if output_path is None:
        output_path = os.path.join(_ASSET_DIR, "kinova_gen3_wiping.xml")

    xml = generate_mjcf_xml(
        sphere_pos=sphere_pos, sphere_radius=sphere_radius,
        output_path=output_path,
    )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        f.write(xml)

    print(f"[INFO] MJCF model saved to: {output_path}")
    return output_path


if __name__ == "__main__":
    save_mjcf()
