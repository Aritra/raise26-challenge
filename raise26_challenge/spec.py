"""Team submission interface (PROPOSAL v0.2, 5 Dec 2026; frozen by 7 Dec, never changed after 19 Dec).

Organiser decisions (5 Dec): one policy per EPISODE (the whole wall), not per cube. Between the
sensors and the motors everything is the team's design choice: one end-to-end network, or a
chain of networks (e.g. vision localisation -> planner -> controller). The submission sees what
a physical robot setup would give: the bird's-eye and four corner-camera video feeds, the robot's own joint
readings, and the published calibration (``calibration.yaml``). The stacking-area (wall) pose is
NOT given: it changes per scene and must be found from the video. No simulator ground truth.

The kit's perception, task planner, motion planner and learned skill are only the baseline
behind this same interface (``skill_spec.py`` is that baseline's internal per-cube interface).

ONNX signature
--------------
inputs
  ``images``   uint8   [1, 5, IMG_H, IMG_W, 3]  optional. The bird's-eye camera and the four
                                               corner cameras, in the order ``CAMERAS``, RGB,
                                               native resolution (calibration.yaml), rendered
                                               at the control step. Resize inside the graph if
                                               a smaller input is wanted.
  ``proprio``  float32 [1, PROPRIO_SIZE]        optional. Robot readings, fields ``PROPRIO_FIELDS``,
                                               SI units, world frame (robot base at the origin,
                                               z up, table top z = 0).
  ``rows``     float32 [1, 1]                   optional. Wall rows this scene asks for: 1 (L1,
                                               bottom row only) or 3 (L2, L3). Scenes are labelled
                                               with their level, so this is task information, not
                                               a hint.
  ``state_in`` float32 [1, R]                   optional, recurrent policies only (R <= MAX_STATE).
                                               Zeros at the start of the episode.
  A network declares only the inputs it uses; the runner feeds exactly those.
outputs
  ``action``    float32 [1, ACT_SIZE]           clipped to [-1, 1] by the runner (``decode_action``).
  ``finished``  float32 [1, 1]                  logit; > 0 ends the episode (the team believes the
                                               wall is done, or that nothing more can be placed).
  ``state_out`` float32 [1, R]                  only with ``state_in``; fed back next step.

Action (``decode_action``)
--------------------------
  a[0:7]  arm joint position-target deltas: target += a * JOINT_DELTA (rad per step), clipped to
          the joint ranges.
  a[7]    gripper, absolute: -1 closed ... +1 open (per-finger opening 0 ... GRIPPER_OPEN m).

Episode
-------
  Starts with the arm in the perceive pose. Runs at 50 Hz (CTRL_DT) until ``finished`` is raised or
  EPISODE_TIMEOUT_STEPS. Cubes may lie where they cannot be reached; skipping them is the
  team's choice. Scoring (organiser, 5 Dec): teams are ranked on each metric, and the ranks are
  weighted and summed. Practice scenes come from the same generator as the evaluation scenes;
  the 30 evaluation scenes themselves stay private (organiser, 10 Dec; was 10): 6 x L1 (bottom
  row, no obstacles), 6 x L2 (full wall, no obstacles), 18 x L3 (full wall, obstacles).

Kit modules on the scorer (organiser, 5 Dec, option a)
------------------------------------------------------
  A team may declare in policy.yaml that it uses the kit's perception and/or planners. The scorer
  then runs ITS OWN pinned copy of those modules (never the team's copy), fed only with the same
  images, robot readings and calibration the policy gets; their outputs go to the team's ONNX
  network(s). A team's local edits to the kit (e.g. feeding true poses from the simulator) have
  no effect on its score. tests/test_kit_boundary.py keeps those modules from importing the
  simulator or the scene code.

  Kit mode (policy.yaml ``kit: true``): the kit runs perception (bird's-eye + corner feeds), the
  task planner and the motion planner, sequences the cubes and ends the episode; the team's
  network is a per-cube skill with the ``skill_spec.py`` signature (input ``obs``, optional
  ``images``/``state_in``; outputs ``action``, ``flags`` = [done, give_up] logits). The kit
  baseline is such a submission.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SPEC_VERSION = "0.2-proposal"

CTRL_DT = 0.02             # 50 Hz policy (organiser, 10 Dec)
SIM_DT = 0.005             # 4 physics substeps per policy step
EPISODE_TIMEOUT_STEPS = 15000  # 300 s for the whole wall (organiser, 5 Dec)

CAMERAS = ("birdseye", "cam_far_left", "cam_far_right", "cam_near_left", "cam_near_right")
IMG_W, IMG_H = 640, 480    # native camera resolution (cameras.yaml), all five cameras
MAX_STATE = 1024

ACT_SIZE = 8
JOINT_DELTA = 0.04         # rad per step at |a| = 1 (2 rad/s)
GRIPPER_OPEN = 0.04        # per-finger opening (m)

# arm joint ranges (from the vendored Panda); joint 7 has no ctrlrange in the MJCF
JOINT_LOW = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
JOINT_HIGH = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])


@dataclass(frozen=True)
class Field:
    name: str
    size: int
    doc: str


# What a physical Panda controller reports (libfranka RobotState has all of these).
PROPRIO_FIELDS: tuple[Field, ...] = (
    Field("joint_pos", 7, "arm joint angles (rad)"),
    Field("joint_vel", 7, "arm joint velocities (rad/s)"),
    Field("joint_torque", 7, "measured arm joint torques (N m)"),
    Field("joint_target", 7, "current arm position targets (rad), i.e. the integrated actions"),
    Field("gripper", 2, "finger openings (m), 0 closed ... GRIPPER_OPEN open"),
    Field("ee_pos", 3, "gripper site position (m), forward kinematics"),
    Field("ee_rot", 6, "gripper site rotation, first two columns of the matrix"),
    Field("prev_action", ACT_SIZE, "action of the previous step (zeros at episode start)"),
    Field("episode_time", 1, "steps since episode start / EPISODE_TIMEOUT_STEPS"),
)

PROPRIO_SLICES: dict[str, slice] = {}
_i = 0
for _f in PROPRIO_FIELDS:
    PROPRIO_SLICES[_f.name] = slice(_i, _i + _f.size)
    _i += _f.size
PROPRIO_SIZE = _i
del _i, _f

# Keys of the published calibration.yaml (generated from the scene, never typed by hand).
# Everything fixed across scenes; per-scene things (cube poses, wall pose, obstacles) are not here.
CALIBRATION_KEYS = (
    "cameras",            # per camera (bird's-eye + 4 corners): pose, intrinsics, resolution
    "cube",               # edge length (m), colours (RGB ranges under the published lighting)
    "table",              # top size (m), height of the top (z = 0), surface colour
    "robot",              # base pose and footprint, joint ranges, velocity limits, gripper range
    "wall",               # 3 x 3 layout, slot pitch, row colours (bottom->top), platform shape;
                          # its pose is NOT given (find it from the video)
    "obstacles",          # published shape set (sizes); per-scene placement is not given
    "control",            # CTRL_DT, JOINT_DELTA, GRIPPER_OPEN, EPISODE_TIMEOUT_STEPS
)

ONNX_INPUTS = {
    "images": ("uint8", (1, len(CAMERAS), IMG_H, IMG_W, 3), False),
    "proprio": ("float32", (1, PROPRIO_SIZE), False),
    "rows": ("float32", (1, 1), False),
    "state_in": ("float32", (1, None), False),
}
ONNX_OUTPUTS = {
    "action": ("float32", (1, ACT_SIZE), True),
    "finished": ("float32", (1, 1), True),
    "state_out": ("float32", (1, None), False),
}


def build_proprio(**parts) -> np.ndarray:
    """Pack named parts into the proprio vector (float32, shape [PROPRIO_SIZE])."""
    missing = [f.name for f in PROPRIO_FIELDS if f.name not in parts]
    if missing:
        raise KeyError(f"missing proprio fields: {missing}")
    extra = set(parts) - set(PROPRIO_SLICES)
    if extra:
        raise KeyError(f"unknown proprio fields: {sorted(extra)}")
    out = np.zeros(PROPRIO_SIZE, np.float32)
    for f in PROPRIO_FIELDS:
        v = np.asarray(parts[f.name], np.float32).ravel()
        if v.size != f.size:
            raise ValueError(f"{f.name}: expected {f.size} values, got {v.size}")
        out[PROPRIO_SLICES[f.name]] = v
    return out


def proprio_field(proprio: np.ndarray, name: str) -> np.ndarray:
    return np.asarray(proprio)[..., PROPRIO_SLICES[name]]


def robot_parts(model, data) -> dict[str, np.ndarray]:
    """The robot readings from a MuJoCo model/data (same code in training, the runner and the
    scorer). Arm joints are qpos[0:7], fingers qpos[7:9]; the arm actuators are the first 7."""
    sid = model.site("gripper").id
    rot = data.site_xmat[sid].reshape(3, 3)
    return {
        "joint_pos": data.qpos[:7].copy(),
        "joint_vel": data.qvel[:7].copy(),
        "joint_torque": data.actuator_force[:7].copy(),
        "gripper": data.qpos[7:9].copy(),
        "ee_pos": data.site_xpos[sid].copy(),
        "ee_rot": rot[:, :2].T.ravel().copy(),
    }


def decode_action(action, joint_target) -> tuple[np.ndarray, float]:
    """Policy action -> (new arm position targets [7], gripper command per finger [m])."""
    a = np.clip(np.asarray(action, float).ravel(), -1.0, 1.0)
    if a.size != ACT_SIZE:
        raise ValueError(f"action must have {ACT_SIZE} values, got {a.size}")
    target = np.clip(np.asarray(joint_target, float) + a[:7] * JOINT_DELTA, JOINT_LOW, JOINT_HIGH)
    grip = (a[7] + 1.0) * 0.5 * GRIPPER_OPEN
    return target, grip


def decode_finished(finished) -> bool:
    return bool(np.asarray(finished, float).ravel()[0] > 0)
