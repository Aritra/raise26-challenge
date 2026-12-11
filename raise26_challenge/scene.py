"""Tricolour scene: loading, names, slot poses and cube pose helpers.

The scene XML (`scenes/tricolour.xml`) is the single source of truth for geometry; this module only
reads names and poses from the compiled model.
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

SCENE_DIR = Path(__file__).parent / "scenes"
TRICOLOUR_XML = SCENE_DIR / "tricolour.xml"

COLOURS = ("green", "white", "saffron")  # row 0 (bottom) -> row 2 (top)
N_ROWS = N_COLS = 3
CUBE_HALF = 0.02
PLATFORM_HEIGHT = 0.1524  # red stacking platform top above the table (6 in)
CUBE_NAMES = tuple(f"cube_{c}_{i}" for c in COLOURS for i in range(3))
SLOT_NAMES = tuple(f"slot_r{r}_c{c}" for r in range(N_ROWS) for c in range(N_COLS))
OBSTACLE_NAMES = tuple(f"obstacle_{i}" for i in range(4))
ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 8))
CORNER_CAMERAS = ("cam_far_left", "cam_far_right", "cam_near_left", "cam_near_right")
CAMERAS = ("birdseye", "front") + CORNER_CAMERAS


def load_model(xml_path: Path = TRICOLOUR_XML) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(xml_path))


def reset_home(model: mujoco.MjModel, data: mujoco.MjData, key: str = "home") -> None:
    """Reset to a keyframe: "home" (arm over workspace) or "perceive" (arm tucked, camera clear)."""
    mujoco.mj_resetDataKeyframe(model, data, model.key(key).id)
    mujoco.mj_forward(model, data)


def slot_colour(slot_name: str) -> str:
    return COLOURS[int(slot_name.split("_")[1][1])]


def slot_positions(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, np.ndarray]:
    """World positions of slot centres (needs mj_forward / mj_kinematics on `data`)."""
    return {s: data.site(s).xpos.copy() for s in SLOT_NAMES}


def slot_yaw(data: mujoco.MjData) -> float:
    """Yaw of the stacking area (all slots share it)."""
    m = data.site("stack_area").xmat.reshape(3, 3)
    return float(np.arctan2(m[1, 0], m[0, 0]))


def cube_qpos_adr(model: mujoco.MjModel, cube: str) -> int:
    return int(model.joint(cube).qposadr[0])


def cube_qvel_adr(model: mujoco.MjModel, cube: str) -> int:
    return int(model.joint(cube).dofadr[0])


def yaw_quat(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def set_cube_pose(model, data, cube: str, pos, yaw: float = 0.0) -> None:
    a, v = cube_qpos_adr(model, cube), cube_qvel_adr(model, cube)
    data.qpos[a:a + 3] = pos
    data.qpos[a + 3:a + 7] = yaw_quat(yaw)
    data.qvel[v:v + 6] = 0.0


def cube_pos(model, data, cube: str) -> np.ndarray:
    a = cube_qpos_adr(model, cube)
    return data.qpos[a:a + 3].copy()


def cube_quat(model, data, cube: str) -> np.ndarray:
    a = cube_qpos_adr(model, cube)
    return data.qpos[a + 3:a + 7].copy()


def cube_speed(model, data, cube: str) -> tuple[float, float]:
    """(linear speed m/s, angular speed rad/s)."""
    v = cube_qvel_adr(model, cube)
    return float(np.linalg.norm(data.qvel[v:v + 3])), float(np.linalg.norm(data.qvel[v + 3:v + 6]))


def quat_angle(q1: np.ndarray, q2: np.ndarray) -> float:
    """Rotation angle between two unit quaternions (rad)."""
    d = abs(float(np.dot(q1, q2)))
    return 2.0 * float(np.arccos(min(1.0, d)))


def wall_metrics(model: mujoco.MjModel, data: mujoco.MjData) -> dict:
    """Placement fraction and compactness of the current wall (no stillness gate here)."""
    from raise26_challenge import metrics as M

    yaw = slot_yaw(data)
    slots = {s: (slot_colour(s), data.site(s).xpos.copy()) for s in SLOT_NAMES}
    cubes = [(n.split("_")[1], cube_pos(model, data, n), cube_quat(model, data, n)) for n in CUBE_NAMES]
    pl = M.match_slots(slots, yaw, cubes)
    placed = [(cubes[i][1], cubes[i][2]) for i in pl.filled.values()]
    ideal = [slots[s][1] for s in pl.filled]
    comp = M.compactness(placed, ideal, data.site("stack_area").xpos.copy(), yaw)
    return {"placement": pl.fraction, "compactness": comp, "filled": sorted(pl.filled)}
