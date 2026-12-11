"""Episode scenes for the full task (levels L1-L3), the same generator for practice and evaluation.

  L1: bottom row only (3 green slots), no obstacles.
  L2: full wall (9 slots), no obstacles.
  L3: full wall, obstacle structures (published shape set) incl. a trap with an unreachable cube.
The wall (stacking-area) pose is randomised per scene (ranges.yaml `stack_area.random`) and is
not given to the policy. Deterministic per (seed, level). Evaluation seeds live in private/;
practice seeds are any others.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from raise26_challenge import layouts as L
from raise26_challenge import obstacles as O
from raise26_challenge import scene as S

LEVEL_ROWS = {1: 1, 2: 3, 3: 3}          # wall rows that count
LEVEL_OBSTACLES = {1: False, 2: False, 3: True}


@dataclass
class EpisodeScene:
    seed: int
    level: int
    stack_pos: np.ndarray                 # stacking-area body position (x, y, z)
    stack_yaw: float
    cubes: dict[str, tuple[np.ndarray, float]]   # cube name -> (xyz, yaw)
    structures: list = field(default_factory=list)
    unreachable: list[str] = field(default_factory=list)

    @property
    def slots(self) -> tuple[str, ...]:
        """Slots that count at this level (build order)."""
        return tuple(s for s in S.SLOT_NAMES if int(s[6]) < LEVEL_ROWS[self.level])


def _keepout(yaw: float, base: list[float]) -> list[float]:
    """Axis-aligned half-extents of the keep-out box rotated by yaw."""
    c, s = abs(np.cos(yaw)), abs(np.sin(yaw))
    return [c * base[0] + s * base[1], s * base[0] + c * base[1]]


def sample(seed: int, level: int, ranges: dict = L.RANGES, attempts: int = 50) -> EpisodeScene:
    """Deterministic per (seed, level). If the obstacles or cubes do not fit around the drawn wall
    pose, the wall pose is redrawn (next attempt of the same seed)."""
    if level not in LEVEL_ROWS:
        raise ValueError(f"level must be 1, 2 or 3, got {level}")
    for attempt in range(attempts):
        try:
            return _sample_once(seed, level, ranges, attempt)
        except RuntimeError:
            continue
    raise RuntimeError(f"scene seed {seed} level {level}: no valid layout in {attempts} attempts")


def _sample_once(seed: int, level: int, ranges: dict, attempt: int) -> EpisodeScene:
    rng = np.random.default_rng([seed, level, 2026, attempt])
    r = ranges["stack_area"]["random"]
    side = 1.0 if rng.random() < 0.5 else -1.0
    xy = np.array([rng.uniform(*r["x"]), side * rng.uniform(*r["abs_y"])])
    yaw = float(rng.uniform(*r["yaw"]))
    pos = np.array([xy[0], xy[1], ranges["stack_area"]["platform_height"]])
    keep = _keepout(yaw, ranges["cubes"]["stack_area_keepout"])
    cube_seed = int(rng.integers(0, 2**31 - 1))
    if LEVEL_OBSTACLES[level]:
        lay = O.sample_scene(cube_seed, stack_xy=xy, stack_yaw=yaw, keepout=keep, attempts=40,
                             min_crossings=O.MIN_CROSSINGS)
        return EpisodeScene(seed, level, pos, yaw, lay.cubes.cubes, lay.structures, lay.unreachable)
    lay = L.sample_cubes(cube_seed, ranges, stack_xy=xy, keepout=keep)
    return EpisodeScene(seed, level, pos, yaw, lay.cubes)


def build(scene: EpisodeScene, xml=S.TRICOLOUR_XML, edit=None) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Compiled model (wall moved, obstacles added) and data in the perceive pose with the cubes
    placed. edit(spec), if given, changes the spec just before compiling."""
    spec = mujoco.MjSpec.from_file(str(xml))
    body = spec.body("stack_area")
    body.pos = scene.stack_pos
    body.quat = S.yaw_quat(scene.stack_yaw)
    O.add_structures(spec, scene.structures)
    if edit is not None:
        edit(spec)
    m = spec.compile()
    d = mujoco.MjData(m)
    S.reset_home(m, d, "perceive")
    for name, (p, yaw) in scene.cubes.items():
        S.set_cube_pose(m, d, name, p, yaw)
    mujoco.mj_forward(m, d)
    return m, d
