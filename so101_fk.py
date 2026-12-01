"""Lightweight Forward Kinematics (FK) and table-plane projection for SO-101.

Uses calibrated LeRobot degrees:
  shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll
Returns gripper-tip position (x, y, z) in meters relative to the robot base
sitting on the table (z = 0 at table surface).
"""
from __future__ import annotations

import math
import numpy as np

# Approximate SO-101 link lengths (meters)
L_BASE_Z = 0.062      # table surface to shoulder_lift axis
L_UPPER = 0.1125      # shoulder_lift to elbow_flex
L_FORE = 0.1349       # elbow_flex to wrist_flex
L_WRIST = 0.0611      # wrist_flex to gripper base
L_JAW = 0.060         # gripper base to jaw tips


def _rot_z(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)


def _rot_y(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]], dtype=float)


def _trans(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> np.ndarray:
    m = np.eye(4, dtype=float)
    m[:3, 3] = [x, y, z]
    return m


def fk_gripper(joints: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """Compute (pos_xyz_m, rot_3x3) of the SO-101 gripper tips in base frame.

    Base frame: +X forward, +Y left, +Z up (table at z=0).
    """
    pan = joints.get("shoulder_pan", 0.0)
    lift = joints.get("shoulder_lift", 0.0)
    elbow = joints.get("elbow_flex", 0.0)
    wrist = joints.get("wrist_flex", 0.0)

    T = (
        _rot_z(pan)
        @ _trans(z=L_BASE_Z)
        @ _rot_y(lift)
        @ _trans(z=L_UPPER)
        @ _rot_y(elbow)
        @ _trans(x=L_FORE)
        @ _rot_y(wrist)
        @ _trans(x=L_WRIST + L_JAW)
    )
    return T[:3, 3].copy(), T[:3, :3].copy()


def pixel_to_plane(
    u: int,
    v: int,
    w: int,
    h: int,
    cam_pos: np.ndarray,
    cam_rot: np.ndarray,
    z_plane: float = 0.02,
    fov_deg: float = 60.0,
) -> tuple[np.ndarray, float] | None:
    """Project image pixel (u, v) onto horizontal plane z = z_plane.

    Assumes camera optical axis points along gripper +X, with image +u right (-Y)
    and image +v down (-Z). Returns (hit_xyz, distance_m) or None if ray points up.
    """
    fx = (w / 2.0) / math.tan(math.radians(fov_deg / 2.0))
    fy = fx
    dx_cam = 1.0
    dy_cam = -(u - w / 2.0) / fx
    dz_cam = -(v - h / 2.0) / fy
    ray_cam = np.array([dx_cam, dy_cam, dz_cam], dtype=float)
    ray_cam /= np.linalg.norm(ray_cam)

    ray_world = cam_rot @ ray_cam
    if ray_world[2] >= -1e-4:
        return None  # pointing horizontally or upward

    t = (z_plane - cam_pos[2]) / ray_world[2]
    if t <= 0:
        return None
    hit = cam_pos + t * ray_world
    return hit, float(t)


def ik_step(
    target_xyz: np.ndarray,
    joints: dict[str, float],
    max_deg: float = 3.0,
    damping: float = 0.02,
) -> dict[str, float]:
    """One damped least-squares IK step toward target_xyz (meters) using
    shoulder_pan, shoulder_lift, elbow_flex, and wrist_flex.
    """
    active = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex")
    cur_xyz, _ = fk_gripper(joints)
    err = target_xyz - cur_xyz
    if np.linalg.norm(err) < 1e-4:
        return dict(joints)

    eps = 0.5  # deg
    J = np.zeros((3, len(active)), dtype=float)
    for i, name in enumerate(active):
        j_pert = dict(joints)
        j_pert[name] = joints.get(name, 0.0) + eps
        p_pert, _ = fk_gripper(j_pert)
        J[:, i] = (p_pert - cur_xyz) / eps

    # Damped least squares: dq = J^T (J J^T + lambda^2 I)^-1 err
    jjt = J @ J.T + (damping ** 2) * np.eye(3)
    dq = J.T @ np.linalg.solve(jjt, err)
    dq = np.clip(dq, -max_deg, max_deg)

    out = dict(joints)
    for i, name in enumerate(active):
        out[name] = out.get(name, 0.0) + float(dq[i])
    return out


if __name__ == "__main__":
    sample = {"shoulder_pan": 0.0, "shoulder_lift": 20.0, "elbow_flex": 30.0, "wrist_flex": 40.0}
    pos, rot = fk_gripper(sample)
    print(f"Sample FK pos (m): x={pos[0]:.3f}, y={pos[1]:.3f}, z={pos[2]:.3f}")
    proj = pixel_to_plane(320, 240, 640, 480, pos, rot, z_plane=0.02)
    if proj is not None:
        hit, dist = proj
        print(f"Center ray hits z=0.02 at ({hit[0]:.3f}, {hit[1]:.3f}), dist={dist:.3f}m")
