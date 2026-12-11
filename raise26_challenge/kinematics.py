"""Panda kinematics in plain numpy (kit module): forward kinematics of the gripper site and a
damped least-squares IK. Built from the published robot geometry (calibration: link offsets of
the vendored Panda model), so it needs no simulator access (tests/test_kit_boundary.py);
tests/test_kinematics.py checks it against MuJoCo.
"""
from __future__ import annotations

import numpy as np

from raise26_challenge.spec import JOINT_HIGH, JOINT_LOW


def _quat_mat(w, x, y, z):
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


# (position, rotation) of each joint frame in its parent; every joint turns about its local z
CHAIN = [((0, 0, 0.333), _quat_mat(1, 0, 0, 0)),
         ((0, 0, 0), _quat_mat(1, -1, 0, 0)),
         ((0, -0.316, 0), _quat_mat(1, 1, 0, 0)),
         ((0.0825, 0, 0), _quat_mat(1, 1, 0, 0)),
         ((-0.0825, 0.384, 0), _quat_mat(1, -1, 0, 0)),
         ((0, 0, 0), _quat_mat(1, 1, 0, 0)),
         ((0.088, 0, 0), _quat_mat(1, 1, 0, 0))]
HAND = (np.array([0, 0, 0.107]), _quat_mat(0.9238795, 0, 0, -0.3826834))
SITE = np.array([0, 0, 0.1])            # gripper site in the hand frame
HOME_Q = np.array([0, 0.3, 0, -1.57079, 0, 2.0, -0.7853])
PERCEIVE_Q = np.array([0, -1.6, 0, -2.9, 0, 1.4, 0.785])


# link masses (kg) and centres of mass in each link frame (published Panda model), the
# fingers (2 x 0.015 kg at 0.0584 m) lumped into the hand; arm actuator stiffness (N m / rad)
LINK_MASS = np.array([4.9707, 0.6469, 3.2286, 3.5879, 1.2259, 1.6666, 0.7355, 0.76])
LINK_COM = np.array([[0.00388, 0.00208, -0.04762], [-0.00314, -0.02872, 0.0035],
                     [0.02752, 0.03925, -0.0665], [-0.05317, 0.10442, 0.02745],
                     [-0.01195, 0.04106, -0.03844], [0.06015, -0.01412, -0.01052],
                     [0.01052, -0.00425, 0.0616],
                     [-0.73 * 0.01 / 0.76, 0.0, (0.73 * 0.03 + 0.03 * 0.0584) / 0.76]])
KP = np.array([1000.0, 1000.0, 750.0, 750.0, 300.0, 300.0, 300.0])
GRAVITY = np.array([0.0, 0.0, -9.81])


def _rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def fk(q) -> tuple[np.ndarray, np.ndarray]:
    """Gripper site position (3,) and rotation (3, 3) in the world (robot base) frame."""
    p, R = np.zeros(3), np.eye(3)
    for (off, rot), qi in zip(CHAIN, q):
        p = p + R @ np.asarray(off, float)
        R = R @ rot @ _rz(qi)
    p = p + R @ HAND[0]
    R = R @ HAND[1]
    return p + R @ SITE, R


def _err(q, pos, rot):
    p, R = fk(q)
    e_r = 0.5 * sum(np.cross(R[:, i], rot[:, i]) for i in range(3))
    return np.concatenate([pos - p, e_r])


def ik(pos, rot, q0, iters: int = 300, damping: float = 1e-3, tol=(1e-4, 1e-3)):
    """Damped least squares from q0. Returns (q, position error m, rotation error)."""
    q = np.asarray(q0, float).copy()
    pos, rot = np.asarray(pos, float), np.asarray(rot, float)
    h = 1e-6
    for _ in range(iters):
        e = _err(q, pos, rot)
        if np.linalg.norm(e[:3]) < tol[0] and np.linalg.norm(e[3:]) < tol[1]:
            break
        J = np.empty((6, 7))
        for j in range(7):
            dq = q.copy()
            dq[j] += h
            J[:, j] = (e - _err(dq, pos, rot)) / h        # d(fk)/dq = -d(err)/dq
        q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), e), JOINT_LOW, JOINT_HIGH)
    e = _err(q, pos, rot)
    return q, float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))


def vertical(r):
    """Closest rotation to r whose z axis points straight down."""
    x = np.array([r[0, 0], r[1, 0], 0.0])
    x /= np.linalg.norm(x)
    z = np.array([0.0, 0.0, -1.0])
    return np.stack([x, np.cross(z, x), z], 1)


def grasp_rotation(cube_yaw: float) -> np.ndarray:
    """Hand pointing down, fingers square to the cube faces, wrist yaw nearest the home pose
    (the convention of the training env's near-cube starts)."""
    r_home = vertical(fk(HOME_Q)[1])
    yaw_home = np.arctan2(r_home[1, 0], r_home[0, 0])
    dyaw = (cube_yaw - yaw_home + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return _rz(dyaw) @ r_home


def _log_rot(R):
    """Rotation matrix -> rotation vector."""
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    if th < 1e-9:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.pi - th < 1e-6:            # 180 deg: axis from the symmetric part
        A = (R + np.eye(3)) / 2
        axis = A[:, np.argmax(np.diag(A))]
        return th * axis / np.linalg.norm(axis)
    return th * w / (2 * np.sin(th))


def _exp_rot(v):
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K_ = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K_ + (1 - np.cos(th)) * K_ @ K_


def cartesian_path(q0, pos1, rot1, step: float = 0.03, rot_step: float = 0.15):
    """Joint configurations along a straight line of the gripper site from fk(q0) to (pos1, rot1),
    rotation blended along the way; each solved from the previous one. Returns a list (may be
    empty if q0 is already there) or None if IK fails."""
    p0, R0 = fk(q0)
    w = _log_rot(R0.T @ rot1)
    n = int(max(np.ceil(np.linalg.norm(pos1 - p0) / step), np.ceil(np.linalg.norm(w) / rot_step), 1))
    out, q = [], np.asarray(q0, float)
    for i in range(1, n + 1):
        f = i / n
        q, ep, er = ik(p0 + f * (pos1 - p0), R0 @ _exp_rot(f * w), q)
        if ep > 1e-3 or er > 1e-2:
            return None
        out.append(q.copy())
    return out


def gravity_torque(q) -> np.ndarray:
    """Joint torques (7,) that hold configuration q against gravity (MuJoCo's qfrc_bias at rest)."""
    p, R = np.zeros(3), np.eye(3)
    origins, axes, coms = [], [], []
    for (off, rot), qi in zip(CHAIN, q):
        p = p + R @ np.asarray(off, float)
        R = R @ rot @ _rz(qi)
        origins.append(p.copy()); axes.append(R[:, 2].copy())
        coms.append(p + R @ LINK_COM[len(coms)])
    hp, hR = p + R @ HAND[0], R @ HAND[1]
    coms.append(hp + hR @ LINK_COM[7])
    tau = np.zeros(7)
    for j in range(7):
        for i in range(j, 8):
            tau[j] -= axes[j] @ np.cross(coms[i] - origins[j], LINK_MASS[i] * GRAVITY)
    return tau


def hold_target(q) -> np.ndarray:
    """Arm position targets that hold q at rest: the position actuators sag by gravity / KP."""
    return np.asarray(q, float) + gravity_torque(q) / KP
