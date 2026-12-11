"""Random scene layouts: cube placement (obstacles to be added).

Deterministic: the same seed always gives the same layout. Ranges come from ranges.yaml.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import yaml

from raise26_challenge import scene as S

RANGES = yaml.safe_load((Path(__file__).parent / "ranges.yaml").read_text())


@dataclass
class Layout:
    seed: int
    cubes: dict[str, tuple[np.ndarray, float]]  # cube name -> (xyz, yaw)


def _in_keepout(xy, centre, half) -> bool:
    return abs(xy[0] - centre[0]) <= half[0] and abs(xy[1] - centre[1]) <= half[1]


def sample_cubes(seed: int, ranges: dict = RANGES, max_tries: int = 10000, avoid=None,
                 fixed: dict | None = None, stack_xy=None, keepout=None) -> Layout:
    """Sample cube poses. `avoid(xy) -> bool` rejects extra regions (e.g. near obstacles);
    `fixed` pre-places some cubes (name -> (xyz, yaw)), which the others keep their distance from.
    With neither given, the result is identical to earlier versions for the same seed.
    `stack_xy` / `keepout` override the stacking-area position and keep-out half-extents (moved
    or rotated wall)."""
    r = ranges["cubes"]
    rng = np.random.default_rng(seed)
    stack_xy = np.array(ranges["stack_area"]["pos"] if stack_xy is None else stack_xy, float)
    keepout = r["stack_area_keepout"] if keepout is None else keepout
    placed: dict[str, tuple[np.ndarray, float]] = dict(fixed or {})
    tries = 0
    for name in S.CUBE_NAMES:
        if name in placed:
            continue
        while True:
            tries += 1
            if tries > max_tries:
                raise RuntimeError(f"layout seed {seed}: could not place all cubes")
            xy = np.array([rng.uniform(*r["region_x"]), rng.uniform(*r["region_y"])])
            rad = np.linalg.norm(xy)
            if not (r["reach_radius"][0] <= rad <= r["reach_radius"][1]):
                continue
            if _in_keepout(xy, stack_xy, keepout):
                continue
            if avoid is not None and avoid(xy):
                continue
            if any(np.linalg.norm(xy - p[:2]) < r["min_center_distance"] for p, _ in placed.values()):
                continue
            placed[name] = (np.array([xy[0], xy[1], S.CUBE_HALF]), float(rng.uniform(*r["yaw"])))
            break
    return Layout(seed, {n: placed[n] for n in S.CUBE_NAMES})


def apply(model: mujoco.MjModel, data: mujoco.MjData, layout: Layout) -> None:
    for name, (pos, yaw) in layout.cubes.items():
        S.set_cube_pose(model, data, name, pos, yaw)
    mujoco.mj_forward(model, data)
