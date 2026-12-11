"""Reach map: where the Panda can put its gripper pointing straight down, graded by how
comfortably (organiser request 9 Dec; ships with the kit).

A grid over the table (GRID_*, 2 cm) holds, for each cell and each of YAWS (hand yaws spanning
90 deg, the cube's symmetry), whether the IK reaches it (position < 1 mm, rotation < 0.01),
the joint-limit margin of the solution (smallest distance to a limit as a share of that
joint's range) and its manipulability (sqrt det J J^T, 6x7 Jacobian of the gripper site).

Grades (thresholds are kit conventions, not scoring rules):
  0 unreachable
  1 extreme   reachable, but near a joint limit or a singular pose
  2 moderate  margin >= MODERATE[0], manipulability >= MODERATE[1] x the grid maximum
  3 safe      margin >= SAFE[0],     manipulability >= SAFE[1] x the grid maximum
Per cell, `grade(..., yaw=None)` is the worst grade over the yaws (holds whatever the cube's
yaw); `best=True` gives the best.

Obstacles are not part of the map: a cell can be kinematically safe yet enclosed by walls
(the L3 trap). `scene_report` grades what one episode needs: each cube's grasp, each slot's
place and pre-place point, both at the transit height.

Build (one-off, ~10 min with 30 processes):  python -m raise26_challenge.reach_map --build
Query:  rm = ReachMap.load(); rm.grade([x, y, z])  ;  scene_report(ES.sample(seed, level))
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from raise26_challenge import kinematics as K
from raise26_challenge import spec

GRID_X = np.round(np.arange(0.00, 0.901, 0.02), 3)
GRID_Y = np.round(np.arange(-0.60, 0.601, 0.02), 3)
GRID_Z = np.round(np.arange(0.02, 0.561, 0.02), 3)
YAWS = np.deg2rad([-45.0, -15.0, 15.0, 45.0])      # relative to the home grasp yaw
MODERATE = (0.05, 0.25)
SAFE = (0.15, 0.40)
NAMES = ("unreachable", "extreme", "moderate", "safe")
PATH = Path(__file__).with_name("data") / "reach_map.npz"
REACH_SKIP = 0.95        # m, shoulder-to-wrist distance beyond which no IK is tried
SAFE_Z = 0.36            # transit height (motion_planner.SAFE_Z)
PRE_PLACE = 0.06         # above the slot (motion_planner.PRE_PLACE)


def _jacobian(q, h=1e-6):
    p0, R0 = K.fk(q)
    J = np.empty((6, 7))
    for j in range(7):
        dq = q.copy(); dq[j] += h
        p, R = K.fk(dq)
        J[:3, j] = (p - p0) / h
        dR = R @ R0.T
        J[3:, j] = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / (2 * h)
    return J


def solve_cell(pos, yaw, seeds):
    """(reached, margin, manipulability, q) for the gripper at pos, pointing down, hand yaw
    `yaw` relative to home; the first seed that reaches wins."""
    best = (False, 0.0, 0.0, None)
    # hand down: the wrist centre is ~0.21 m above the site; the shoulder (joint 2) is 0.333 m up
    # and reaches at most ~0.86 m (Panda datasheet 855 mm): skip cells clearly beyond that
    if np.linalg.norm(np.asarray(pos, float) + [0.0, 0.0, 0.21] - [0.0, 0.0, 0.333]) > REACH_SKIP:
        return best
    rot = K._rz(yaw) @ K.grasp_rotation(0.0)
    turned = K.HOME_Q.copy()
    turned[0] = np.arctan2(pos[1], pos[0])               # base joint toward the target
    turned[6] = np.clip(turned[6] + turned[0] + yaw, spec.JOINT_LOW[6], spec.JOINT_HIGH[6])
    folded = turned.copy(); folded[1], folded[3], folded[5] = -0.3, -2.6, 2.4   # near the base
    for s in (*seeds, turned, folded):
        if s is None:
            continue
        q, ep, er = K.ik(pos, rot, s, iters=150)
        if ep < 1e-3 and er < 1e-2:
            rng = spec.JOINT_HIGH - spec.JOINT_LOW
            margin = float(np.min(np.minimum(q - spec.JOINT_LOW, spec.JOINT_HIGH - q) / rng))
            J = _jacobian(q)
            w = float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0)))
            if not best[0] or margin > best[1]:
                best = (True, margin, w, q)
            if margin >= SAFE[0]:
                break
    return best


def _build_slice(ix):
    """All cells with x = GRID_X[ix]; each cell seeded by its neighbour's solution."""
    ny, nz, nyaw = len(GRID_Y), len(GRID_Z), len(YAWS)
    reach = np.zeros((ny, nz, nyaw), bool)
    margin = np.zeros((ny, nz, nyaw), np.float32)
    manip = np.zeros((ny, nz, nyaw), np.float32)
    for k, yaw in enumerate(YAWS):
        prev_col = [None] * nz
        for iy, y in enumerate(GRID_Y):
            prev = None
            for iz, z in enumerate(GRID_Z):
                ok, m, w, q = solve_cell(np.array([GRID_X[ix], y, z]), yaw,
                                         (prev, prev_col[iz], K.HOME_Q))
                reach[iy, iz, k], margin[iy, iz, k], manip[iy, iz, k] = ok, m, w
                if ok:
                    prev = q
                prev_col[iz] = q if ok else None
    return reach, margin, manip


def build(jobs: int = 30, out: Path = PATH):
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(jobs) as pool:
        parts = pool.map(_build_slice, range(len(GRID_X)), chunksize=1)
    reach, margin, manip = (np.stack([p[i] for p in parts]) for i in range(3))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, x=GRID_X, y=GRID_Y, z=GRID_Z, yaws=YAWS, reach=reach,
                        margin=margin, manip=manip)
    return out


class ReachMap:
    def __init__(self, x, y, z, yaws, reach, margin, manip):
        self.x, self.y, self.z, self.yaws = x, y, z, yaws
        self.reach, self.margin, self.manip = reach, margin, manip
        wmax = float(manip[reach].max()) if reach.any() else 1.0
        g = reach.astype(np.int8)
        g[reach & (margin >= MODERATE[0]) & (manip >= MODERATE[1] * wmax)] = 2
        g[reach & (margin >= SAFE[0]) & (manip >= SAFE[1] * wmax)] = 3
        self.grades = g                                  # (nx, ny, nz, nyaw)

    @classmethod
    def load(cls, path: Path = PATH) -> "ReachMap":
        f = np.load(path)
        return cls(*(f[k] for k in ("x", "y", "z", "yaws", "reach", "margin", "manip")))

    def _index(self, p):
        p = np.asarray(p, float)
        out = []
        for v, ax in zip(p, (self.x, self.y, self.z)):
            if v < ax[0] - 0.01 or v > ax[-1] + 0.01:
                return None
            out.append(int(np.clip(np.round((v - ax[0]) / (ax[1] - ax[0])), 0, len(ax) - 1)))
        return tuple(out)

    def grade(self, p, yaw: float | None = None, best: bool = False) -> int:
        """Grade (0-3) of the nearest cell. yaw (rad, relative to the home grasp yaw, wrapped to
        +-45 deg) picks the nearest sampled yaw; None: worst over yaws (best=True: best)."""
        i = self._index(p)
        if i is None:
            return 0
        g = self.grades[i]
        if yaw is not None:
            yw = (yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
            return int(g[int(np.argmin(np.abs(self.yaws - yw)))])
        return int(g.max() if best else g.min())


def _rel_yaw(cube_yaw):
    """Hand yaw of the usual grasp of a cube, relative to the home grasp yaw (+-45 deg)."""
    r0, r = K.grasp_rotation(0.0), K.grasp_rotation(cube_yaw)
    rel = r0.T @ r
    return float(np.arctan2(rel[1, 0], rel[0, 0]))


def scene_report(scene, rm: ReachMap | None = None) -> dict:
    """Grades for one episode scene: per cube the worse of its grasp and the transit point
    above it; per slot of the level the worse of the place, pre-place and transit points; and a
    verdict: 'full' if every level slot and enough cubes of each colour are >= moderate,
    'partial' if some slots are, 'none' otherwise. Obstacles are not considered."""
    import mujoco
    from raise26_challenge import episode_scene as ES
    from raise26_challenge import scene as S
    rm = rm or ReachMap.load()
    m, d = ES.build(scene)
    mujoco.mj_kinematics(m, d)
    cubes = {}
    for name, (pos, yaw) in scene.cubes.items():
        g = min(rm.grade(pos, _rel_yaw(yaw)), rm.grade([pos[0], pos[1], SAFE_Z]))
        cubes[name] = g
    slots = {}
    rows = ES.LEVEL_ROWS[scene.level]
    all_slots = S.slot_positions(m, d)
    for name in scene.slots:
        pos = all_slots[name]
        g = min(rm.grade(pos), rm.grade(np.asarray(pos) + [0, 0, PRE_PLACE]),
                rm.grade([pos[0], pos[1], SAFE_Z]))
        slots[name] = g
    colour_of_row = {0: "green", 1: "white", 2: "saffron"}
    ok_slots = 0
    for r in range(rows):
        good_cubes = sum(1 for n, g in cubes.items() if colour_of_row[r] in n and g >= 2)
        row_slots = [g for n, g in slots.items() if n.startswith(f"slot_r{r}_")]
        ok_slots += min(good_cubes, sum(1 for g in row_slots if g >= 2))
    verdict = "full" if ok_slots == len(slots) else ("partial" if ok_slots else "none")
    return dict(cubes=cubes, slots=slots, feasible_slots=ok_slots, n_slots=len(slots),
                verdict=verdict)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--jobs", type=int, default=30)
    ap.add_argument("--out", type=Path, default=PATH)
    args = ap.parse_args()
    if args.build:
        print("written", build(args.jobs, args.out))


if __name__ == "__main__":
    main()
