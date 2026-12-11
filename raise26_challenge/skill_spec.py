"""Kit baseline: the learned skill's per-cube interface (v0.1 3 Dec, v0.3 8 Dec 2026).

NOT the team submission interface (that is ``spec.py``: one policy per episode, cameras +
robot readings in, motor commands out). This is the internal interface between the kit's
perception/planners and its learned skill; teams may reuse it or ignore it. Shared constants
(timing, action decoding, joint ranges, cameras) come from ``spec.py``.

The skill policy runs at 50 Hz (spec.CTRL_DT) for one cube at a time (grasp, carry, place), from the moment the
kit runner hands it a task until it reports done, gives up, or times out. It is exported as ONNX.

ONNX signature
--------------
inputs
  ``obs``      float32 [1, OBS_SIZE]          required. Fields below, SI units, world frame
                                              (origin at the robot base, z up, table top z = 0).
  ``images``   uint8   [1, 5, IMG_H, IMG_W, 3] optional. The bird's-eye and four corner cameras,
                                              order ``CAMERAS`` (spec.py), RGB, rendered at the
                                              control step
                                              (published poses/intrinsics: cameras.yaml).
  ``state_in`` float32 [1, R]                 optional, recurrent policies only (R <= MAX_STATE).
                                              Zeros at the start of each episode.
outputs
  ``action``    float32 [1, ACT_SIZE]         clipped to [-1, 1] by the runner. See below.
  ``flags``     float32 [1, 2]                logits: [done, give_up]; > 0 means raised.
  ``state_out`` float32 [1, R]                only with ``state_in``; fed back next step.

A policy that ignores the cameras simply omits the ``images`` input (the kit baseline does).

Action (``decode_action``)
--------------------------
  a[0:7]  arm joint position-target deltas: target += a * JOINT_DELTA (rad per step), clipped to
          the joint ranges. Same convention as playground PandaPickCube (action_scale 0.04).
  a[7]    gripper, absolute: -1 closed ... +1 open (per-finger opening 0 ... 0.04 m).

Flags
-----
  done     the policy believes the cube is placed and the hand is clear; the runner re-perceives
           and moves to the next task.
  give_up  the current cube is unreachable; the runner tells the task planner to skip it.
           (Organiser question 2: scoring of give-ups is still open.)
  A skill also ends after SKILL_TIMEOUT_STEPS.

The observation contains only what the kit can know at run time (robot encoders, kit perception
and planners); no simulator ground truth. In training, ``env_train`` adds perception-level noise
to the cube and target fields (PERCEPTION_NOISE).
"""
from __future__ import annotations

import numpy as np

from raise26_challenge.spec import (  # noqa: F401  (re-exported for the baseline modules)
    ACT_SIZE, CAMERAS, CTRL_DT, IMG_H, IMG_W, GRIPPER_OPEN, JOINT_DELTA, JOINT_HIGH, JOINT_LOW,
    MAX_STATE,
    SIM_DT, Field, decode_action)

SPEC_VERSION = "0.3-pathdq"  # 0.2: planned path (path_ahead, path_progress); 0.3: path_dq

SKILL_TIMEOUT_STEPS = 400  # 8 s per cube at 50 Hz (kit baseline setting, not a scoring rule)

N_WAYPOINTS = 2

# Planned transfer path (motion_planner.plan_transfer, gripper-site points from the grasp point to
# PRE_PLACE above the slot), resampled to PATH_POINTS points evenly spaced in arc length. The skill
# sees the points PATH_AHEAD metres of arc beyond the path point nearest the gripper site,
# relative to the gripper site, and the fraction of the path behind that nearest point.
PATH_POINTS = 64
PATH_AHEAD = (0.03, 0.06, 0.10, 0.15)
PATH_PRE_PLACE = 0.06   # m, the path ends this far above the slot (motion_planner.PRE_PLACE)

# Path hint in joint space (v0.3): the change of the arm position targets that would put the
# gripper site at the first path_ahead point (PATH_AHEAD[0] of arc ahead of the nearest path point)
# without turning the hand: dq from damped least squares on the site Jacobian (forward kinematics
# from the joint encoders), target wanted = q + dq + sag (sag = bias torque / kp, what the position
# actuators lose to gravity), hint = (wanted - current target) / JOINT_DELTA, scaled down so no
# component exceeds 1 (one action step). Zero unless the fingers are closed on a cube (per-finger
# opening within HOLD_OPENING), i.e. only while carrying. It is an input only: the policy still
# outputs every motor command.
ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 8))
PATH_DQ_DAMPING = 0.05      # m
PATH_DQ_ROT = 0.2           # m per rad: weight of "do not turn the hand" against position
HOLD_OPENING = (0.015, 0.022)

# measured kit perception errors (docs/STATUS.md), used as training noise (1 sigma)
PERCEPTION_NOISE = {"pos": 0.0005, "yaw": np.deg2rad(0.5), "target_pos": 0.0015}


OBS_FIELDS: tuple[Field, ...] = (
    # robot (encoders)
    Field("joint_pos", 7, "arm joint angles (rad)"),
    Field("joint_vel", 7, "arm joint velocities (rad/s)"),
    Field("gripper", 1, "per-finger opening (m), 0 closed ... 0.04 open"),
    Field("joint_target", 7, "current arm position targets (rad), i.e. the integrated actions"),
    Field("prev_action", ACT_SIZE, "action of the previous step (zeros at skill start)"),
    Field("ee_pos", 3, "gripper site position (m), forward kinematics"),
    Field("ee_rot", 6, "gripper site rotation, first two columns of the matrix"),
    # current cube (kit perception at skill start; constant during the skill)
    Field("cube_pos", 3, "cube centre (m)"),
    Field("cube_yaw", 2, "cos(4*yaw), sin(4*yaw): a cube looks the same every 90 deg"),
    Field("cube_rel", 3, "cube_pos - ee_pos (m)"),
    # target slot (kit task planner)
    Field("target_pos", 3, "slot centre = where the cube centre must end (m), touching neighbours"),
    Field("target_yaw", 2, "cos(4*yaw), sin(4*yaw) of the stacking area"),
    Field("target_rel", 3, "target_pos - ee_pos (m)"),
    Field("neighbours", 3, "slot to the -y side filled, +y side filled, slot below filled (0/1)"),
    # route (kit motion planner)
    Field("waypoints", 3 * N_WAYPOINTS, "next gripper waypoints (m); repeats the last when fewer"),
    # progress
    Field("skill_time", 1, "steps since skill start / SKILL_TIMEOUT_STEPS"),
    Field("cubes_left", 1, "tasks left including this one / 9"),
    # planned transfer path (v0.2; appended so v0.1 networks read the first OBS_SIZE_V01 values)
    Field("path_ahead", 3 * len(PATH_AHEAD), "path points PATH_AHEAD m ahead of the nearest one, minus ee_pos (m)"),
    Field("path_progress", 1, "arc length up to the path point nearest the gripper / path length"),
    # joint-space path hint (v0.3; appended so v0.2 networks read the first OBS_SIZE_V02 values)
    Field("path_dq", 7, "joint change toward the first path_ahead point (action units), 0 unless holding"),
)

OBS_SLICES: dict[str, slice] = {}
_i = 0
for _f in OBS_FIELDS:
    OBS_SLICES[_f.name] = slice(_i, _i + _f.size)
    _i += _f.size
OBS_SIZE = _i
del _i, _f
OBS_SIZE_V01 = OBS_SLICES["path_ahead"].start     # v0.1 networks: obs[:OBS_SIZE_V01]
OBS_SIZE_V02 = OBS_SLICES["path_dq"].start        # v0.2 networks: obs[:OBS_SIZE_V02]


def resample_path(points, n: int = PATH_POINTS) -> np.ndarray:
    """(n, 3) points evenly spaced in arc length along a polyline (M, 3)."""
    p = np.asarray(points, np.float64).reshape(-1, 3)
    if len(p) == 1:
        return np.repeat(p, n, 0)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, p[:, k]) for k in range(3)], 1)


def path_features(path, ee, xp=np) -> tuple:
    """(path_ahead (len(PATH_AHEAD), 3), path_progress) for a resampled path (PATH_POINTS, 3) and
    the gripper site position. xp: numpy or jax.numpy (the training env uses the same code)."""
    n = path.shape[0]
    seg = xp.linalg.norm(path[1:] - path[:-1], axis=-1)
    ds = xp.maximum(xp.sum(seg) / (n - 1), 1e-6)
    k = xp.argmin(xp.sum((path - ee) ** 2, axis=-1))
    off = xp.ceil(xp.asarray(PATH_AHEAD) / ds).astype(xp.int32)
    idx = xp.minimum(k + off, n - 1)
    return path[idx] - ee, k / (n - 1)


def arm_axes(model, data) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(axes, anchors, sag): world joint axes and anchor points of the arm joints (7, 3) from the
    forward kinematics of the current joint angles, and the position-actuator sag (7,) =
    bias torque / kp (data.qfrc_bias after mj_forward / mj_step)."""
    ids = [model.joint(j).id for j in ARM_JOINTS]
    sag = data.qfrc_bias[:7] / model.actuator_gainprm[:7, 0]
    return data.xaxis[ids].copy(), data.xanchor[ids].copy(), np.asarray(sag, float).copy()


def path_dq(axes, anchors, sag, q, target, ee, dx, gripper, xp=np):
    """The path_dq field (7,) from the arm joint axes/anchors (7, 3), the actuator sag (7,), joint
    angles q and position targets (7,), the gripper site position, the wanted site displacement dx
    (3,) and the per-finger opening (scalar). Element-wise sums only (no matmul), so numpy and jax
    on a GPU (TF32 matmuls) agree."""
    jp_ = xp.cross(axes, ee - anchors)                                   # (7, 3) linear part
    J = xp.concatenate([jp_.T, PATH_DQ_ROT * axes.T], 0)                 # (6, 7)
    e = xp.concatenate([dx, xp.zeros(3, dx.dtype)])
    A = (J[:, None, :] * J[None, :, :]).sum(-1) + PATH_DQ_DAMPING ** 2 * xp.eye(6, dtype=J.dtype)
    dq = (J * xp.linalg.solve(A, e)[:, None]).sum(0)
    h = (q + dq + sag - target) / JOINT_DELTA
    h = h / xp.maximum(1.0, xp.max(xp.abs(h)))
    hold = (gripper > HOLD_OPENING[0]) & (gripper < HOLD_OPENING[1])
    return xp.where(hold, h, 0.0)


def yaw4(yaw: float) -> np.ndarray:
    return np.array([np.cos(4 * yaw), np.sin(4 * yaw)])


def build_obs(**parts) -> np.ndarray:
    """Pack named parts into the observation vector (float32, shape [OBS_SIZE]).

    Every field in OBS_FIELDS must be given except the derived ones (cube_rel, target_rel), which
    are computed. ``cube_yaw``/``target_yaw`` may be passed as an angle (rad) or as the 2-vector.
    The path fields come from ``path`` (planned transfer points, any count; resampled here) unless
    given; without a path, the straight line from the cube to PRE_PLACE above the target.
    ``path_dq`` is computed from ``arm_axes`` (arm_axes(model, data)) unless given.
    """
    parts = dict(parts)
    for k in ("cube_yaw", "target_yaw"):
        if np.ndim(parts.get(k, 0.0)) == 0 and k in parts:
            parts[k] = yaw4(float(parts[k]))
    parts.setdefault("cube_rel", np.asarray(parts["cube_pos"]) - np.asarray(parts["ee_pos"]))
    parts.setdefault("target_rel", np.asarray(parts["target_pos"]) - np.asarray(parts["ee_pos"]))
    wp = np.asarray(parts["waypoints"], float).reshape(-1, 3)
    if len(wp) == 0:
        wp = np.asarray(parts["target_pos"], float).reshape(1, 3)
    wp = np.concatenate([wp, np.repeat(wp[-1:], N_WAYPOINTS, 0)])[:N_WAYPOINTS]
    parts["waypoints"] = wp.ravel()
    path = parts.pop("path", None)
    axes = parts.pop("arm_axes", None)
    if "path_ahead" not in parts or "path_dq" not in parts:
        if path is None:
            path = [parts["cube_pos"], np.asarray(parts["target_pos"], float) + [0.0, 0.0, PATH_PRE_PLACE]]
        path = np.asarray(path, float).reshape(-1, 3)
        if len(path) != PATH_POINTS:                      # already resampled: keep it as it is
            path = resample_path(path)
        ahead, prog = path_features(path, np.asarray(parts["ee_pos"], float))
        parts.setdefault("path_ahead", ahead)
        parts.setdefault("path_progress", prog)
        if "path_dq" not in parts and axes is not None:
            f = lambda k: np.asarray(parts[k], float)
            parts["path_dq"] = path_dq(*(np.asarray(a, float) for a in axes), f("joint_pos"),
                                       f("joint_target"), f("ee_pos"), ahead[0],
                                       float(np.ravel(parts["gripper"])[0]))
    missing = [f.name for f in OBS_FIELDS if f.name not in parts]
    if missing:
        raise KeyError(f"missing observation fields: {missing}")
    extra = set(parts) - set(OBS_SLICES)
    if extra:
        raise KeyError(f"unknown observation fields: {sorted(extra)}")
    obs = np.zeros(OBS_SIZE, np.float32)
    for f in OBS_FIELDS:
        v = np.asarray(parts[f.name], np.float32).ravel()
        if v.size != f.size:
            raise ValueError(f"{f.name}: expected {f.size} values, got {v.size}")
        obs[OBS_SLICES[f.name]] = v
    return obs


# Wall-bearing frame (optional, policy.yaml `canonical_frame: true`). The arm and the table are
# symmetric about the robot base axis and actions are joint deltas, so a skill trained with
# env_train's `canonical_frame` sees every quantity rotated about the base (z) by -theta, where
# theta = bearing of the stacking area centre (= bottom-row centre) minus DEFAULT_WALL_BEARING,
# and joint 1 (position and target) shifted by -theta. The default wall pose gives theta = 0.
DEFAULT_WALL_BEARING = float(np.arctan2(0.30, 0.55))      # default stack_area centre (ranges.yaml)
_ROT_VEC = ("ee_pos", "cube_pos", "cube_rel", "target_pos", "target_rel", "path_ahead")
_ROT_YAW = ("cube_yaw", "target_yaw")


def frame_angle(stack_xy) -> float:
    """theta for a stacking area centred at stack_xy (world, m)."""
    return float(np.arctan2(stack_xy[1], stack_xy[0])) - DEFAULT_WALL_BEARING


def canonicalize(obs: np.ndarray, theta: float) -> np.ndarray:
    """An observation from build_obs (world frame) in the wall-bearing frame (same transform as
    env_train with canonical_frame; tests/test_skill_spec.py checks the two agree)."""
    o = np.array(obs, np.float32, copy=True)
    c, s = np.cos(theta), np.sin(theta)

    def rot(v):                       # rows of 3: rotate by -theta about z
        v = v.reshape(-1, 3).astype(np.float64)
        return np.stack([c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1], v[:, 2]], 1).ravel()
    for k in ("joint_pos", "joint_target"):
        o[OBS_SLICES[k].start] -= theta
    for k in _ROT_VEC + ("ee_rot", "waypoints"):
        o[OBS_SLICES[k]] = rot(o[OBS_SLICES[k]])
    c4, s4 = np.cos(4 * theta), np.sin(4 * theta)
    for k in _ROT_YAW:                # (cos 4y, sin 4y) -> (cos 4(y - theta), sin 4(y - theta))
        x, y = o[OBS_SLICES[k]].astype(np.float64)
        o[OBS_SLICES[k]] = (c4 * x + s4 * y, -s4 * x + c4 * y)
    return o


def canonicalize_xp(obs, theta, xp=np):
    """canonicalize for numpy or jax ([..., OBS_SIZE], scalar theta), field by field."""
    obs = xp.asarray(obs)
    c, s = xp.cos(theta), xp.sin(theta)
    c4, s4 = xp.cos(4 * theta), xp.sin(4 * theta)

    def rot(v):
        v3 = v.reshape(v.shape[:-1] + (-1, 3))
        r = xp.stack([c * v3[..., 0] + s * v3[..., 1], -s * v3[..., 0] + c * v3[..., 1], v3[..., 2]], -1)
        return r.reshape(v.shape)
    out = []
    for f in OBS_FIELDS:
        v = obs[..., OBS_SLICES[f.name]]
        if f.name in ("joint_pos", "joint_target"):
            v = xp.concatenate([v[..., :1] - theta, v[..., 1:]], -1)
        elif f.name in _ROT_VEC + ("ee_rot", "waypoints"):
            v = rot(v)
        elif f.name in _ROT_YAW:
            v = xp.stack([c4 * v[..., 0] + s4 * v[..., 1], -s4 * v[..., 0] + c4 * v[..., 1]], -1)
        out.append(v.astype(obs.dtype))
    return xp.concatenate(out, -1)


# Mirror (optional, policy.yaml `mirror: true`, with canonical_frame). Wall poses are published
# symmetric in y (either side of the robot, yaw +-15 deg), and the Panda is mirror-symmetric about
# its x-z plane: the configuration q' = (-q1, q2, -q3, q4, -q5, q6, -q7 - pi/2) puts the gripper
# site at the mirror image (y -> -y) of q's with the fingers along the mirrored axis (exact; tests).
# A skill trained on walls at +y runs a scene whose wall is at -y as its mirror image: the
# observation (world frame, before canonicalize) is mirrored, the action mirrored back. Joint 7's
# limit +-2.897 then allows q7' <= 1.33 rad (the +y skills keep it within about -1.8 ... 0.7).
MIRROR_SIGN = np.array([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0], np.float32)
MIRROR_Q7 = -np.pi / 2
# neighbours under the mirror: the kit builds each row from the -y end, so the true mirror image
# ("+y side filled") never occurs at +y (a +y-trained normaliser has std ~0 there: z ~ 650). The
# side flags are dropped in mirrored scenes (the slot-below flag is kept).
def _MIRROR_NB(nb, xp):
    return nb * xp.asarray([0.0, 0.0, 1.0], nb.dtype)
_MIRROR_Y = ("ee_pos", "cube_pos", "cube_rel", "target_pos", "target_rel", "path_ahead", "waypoints")


def mirror_obs(obs, xp=np):
    """A build_obs observation (world frame, [..., OBS_SIZE]) of a scene seen in the mirror y -> -y.
    Its own inverse. Works with numpy and jax (xp)."""
    obs = xp.asarray(obs)
    sgn = xp.asarray(MIRROR_SIGN, obs.dtype)
    q7 = xp.asarray(np.eye(7, dtype=np.float32)[6] * MIRROR_Q7, obs.dtype)
    flip = lambda v: v * xp.asarray(np.tile([1.0, -1.0, 1.0], v.shape[-1] // 3), obs.dtype)
    out = []
    for f in OBS_FIELDS:
        v = obs[..., OBS_SLICES[f.name]]
        if f.name in ("joint_pos", "joint_target"):
            v = v * sgn + q7
        elif f.name in ("joint_vel", "path_dq"):
            v = v * sgn
        elif f.name == "prev_action":
            v = xp.concatenate([v[..., :7] * sgn, v[..., 7:]], -1)
        elif f.name in _MIRROR_Y:
            v = flip(v)
        elif f.name == "ee_rot":
            # R' = M R M diag(-1, -1, 1): columns c0' = -M c0, c1' = M c1 (tests check it on the arm)
            v = xp.concatenate([-flip(v[..., :3]), flip(v[..., 3:])], -1)
        elif f.name in ("cube_yaw", "target_yaw"):
            v = v * xp.asarray([1.0, -1.0], obs.dtype)
        elif f.name == "neighbours":
            v = _MIRROR_NB(v, xp)
        out.append(v)
    return xp.concatenate(out, -1)


def mirror_action(a, xp=np):
    """The policy's action for the mirrored scene, back in the real one (and vice versa)."""
    a = xp.asarray(a)
    return xp.concatenate([a[..., :7] * xp.asarray(MIRROR_SIGN, a.dtype), a[..., 7:]], -1)


def obs_field(obs: np.ndarray, name: str) -> np.ndarray:
    return np.asarray(obs)[..., OBS_SLICES[name]]


def decode_flags(flags) -> tuple[bool, bool]:
    f = np.asarray(flags, float).ravel()
    return bool(f[0] > 0), bool(f[1] > 0)


# ONNX signature, shared with validate.py
ONNX_INPUTS = {
    "obs": ("float32", (1, OBS_SIZE), True),
    "images": ("uint8", (1, len(CAMERAS), IMG_H, IMG_W, 3), False),
    "state_in": ("float32", (1, None), False),
}
ONNX_OUTPUTS = {
    "action": ("float32", (1, ACT_SIZE), True),
    "flags": ("float32", (1, 2), True),
    "state_out": ("float32", (1, None), False),
}


def robot_parts(model, data) -> dict[str, np.ndarray]:
    """The encoder-derived observation fields from a MuJoCo model/data (same code in training,
    the runner and the scorer). Arm joints are qpos[0:7], fingers qpos[7:9]."""
    sid = model.site("gripper").id
    rot = data.site_xmat[sid].reshape(3, 3)
    return {
        "joint_pos": data.qpos[:7].copy(),
        "joint_vel": data.qvel[:7].copy(),
        "gripper": data.qpos[7:8].copy(),
        "ee_pos": data.site_xpos[sid].copy(),
        "ee_rot": rot[:, :2].T.ravel().copy(),
    }
