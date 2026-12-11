"""Scoring metrics shared by the local and the official scorer.

Organiser decisions (2026-12-02), see docs/STATUS.md:
  per-episode weights: placement 30, compactness 20, time 15, efficiency 15, smoothness 20;
  safety penalties are subtracted.
  compactness = bounding-box ratio (definition below).

Values marked PROPOSAL still need organiser approval and must not change after 19 Dec.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WEIGHTS = {"placement": 30, "compactness": 20, "time": 15, "efficiency": 15, "smoothness": 20}
# Level weights in the ranking (organiser, 2 Dec; applied per scene since 10 Dec): each level's
# scenes together count this share, whatever the number of scenes per level.
LEVEL_WEIGHTS = {1: 0.20, 2: 0.30, 3: 0.50}

CUBE_HALF = 0.02
N_SLOTS = 9
# Placement tolerances (PROPOSAL): a slot counts as filled if a cube of the right colour has its
# centre within POS_TOL of the slot centre and its yaw within YAW_TOL (mod 90 deg) of the slot yaw.
POS_TOL = 0.010
YAW_TOL = np.deg2rad(10.0)

_CORNER_SIGNS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def yaw_of(q: np.ndarray) -> float:
    m = quat_to_mat(q)
    return float(np.arctan2(m[1, 0], m[0, 0]))


def yaw_err_mod90(a: float, b: float) -> float:
    """Smallest yaw difference between two cube orientations (cubes are 90-deg symmetric)."""
    d = (a - b + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return abs(float(d))


def cube_corners(pos: np.ndarray, quat: np.ndarray, half: float = CUBE_HALF) -> np.ndarray:
    """(8, 3) world corners of a cube."""
    return np.asarray(pos, float) + (half * _CORNER_SIGNS) @ quat_to_mat(quat).T


@dataclass
class Placement:
    filled: dict[str, int]   # slot name -> index of the cube that fills it
    fraction: float          # filled slots / 9


def match_slots(slots: dict[str, tuple[str, np.ndarray]], slot_yaw: float,
                cubes: list[tuple[str, np.ndarray, np.ndarray]]) -> Placement:
    """Assign cubes to slots.

    slots: slot name -> (colour, centre xyz).  cubes: list of (colour, pos, quat).
    Each slot takes the nearest unused right-colour cube inside the tolerances.
    """
    used, filled = set(), {}
    for name, (colour, centre) in slots.items():
        best, best_d = None, np.inf
        for i, (c, p, q) in enumerate(cubes):
            if i in used or c != colour:
                continue
            d = float(np.linalg.norm(np.asarray(p) - centre))
            if d <= POS_TOL and yaw_err_mod90(yaw_of(q), slot_yaw) <= YAW_TOL and d < best_d:
                best, best_d = i, d
        if best is not None:
            used.add(best)
            filled[name] = best
    return Placement(filled, len(filled) / N_SLOTS)


def compactness(placed: list[tuple[np.ndarray, np.ndarray]], ideal_centres: list[np.ndarray],
                frame_origin: np.ndarray, frame_yaw: float) -> float:
    """Bounding-box compactness of the wall, in [0, 1].

    The box is aligned with the stacking-area frame (x, y) and vertical z, and encloses all
    corners of the correctly placed cubes, so gaps, overhang between rows and tilt all enlarge it.
      ratio = V_ideal / V_actual
    where V_ideal is the same box around the ideal touching cubes in the filled slots.
    The score is ratio * (filled / 9), so a partial wall cannot score a perfect compactness.

    placed: (pos, quat) of each correctly placed cube; ideal_centres: centres of the filled slots.
    """
    n = len(placed)
    if n == 0:
        return 0.0
    assert n == len(ideal_centres)
    c, s = np.cos(frame_yaw), np.sin(frame_yaw)
    world_to_frame = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])

    def box_volume(corners: np.ndarray) -> float:
        local = (corners - frame_origin) @ world_to_frame.T
        ext = local.max(0) - local.min(0)
        return float(np.prod(ext))

    actual = np.concatenate([cube_corners(p, q) for p, q in placed])
    ideal_q = np.array([np.cos(frame_yaw / 2), 0.0, 0.0, np.sin(frame_yaw / 2)])
    ideal = np.concatenate([cube_corners(p, ideal_q) for p in ideal_centres])
    ratio = min(1.0, box_volume(ideal) / box_volume(actual))
    return ratio * n / N_SLOTS
