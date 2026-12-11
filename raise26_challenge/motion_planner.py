"""Motion planner (kit module, replaceable): gripper waypoints from a cube to its slot.

Lift to SAFE_Z, travel in the table plane, descend over the target. With obstacle footprints
(convex quads in the table plane, from perception), the travel leg is a grid A* path around the
footprints inflated by a clearance, simplified to its corner points. `plan_transfer` (L2/L3):
a smooth path over the obstacle height profile on the straight line, or around the blocks too
tall to pass over (see below). Works only on its inputs (no simulator access;
tests/test_kit_boundary.py).
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass

import cv2
import numpy as np

SAFE_Z = 0.36          # transfer height of the gripper site (matches env_train.SAFE_Z)
GRID = 0.02            # A* cell size (m)
CLEARANCE = 0.08       # footprint inflation: half the open hand plus margin (m)
BOUNDS = ((-0.12, 0.93), (-0.58, 0.58))   # table top (x, y)
BASE_KEEPOUT = 0.20    # no travel closer than this to the robot base axis (m)


def _quad_dist(p: np.ndarray, quad: np.ndarray) -> float:
    """Distance from a point to a convex quad (0 inside; either winding)."""
    d, crosses = np.inf, []
    for i in range(len(quad)):
        a, b = quad[i], quad[(i + 1) % len(quad)]
        e, w = b - a, p - a
        crosses.append(e[0] * w[1] - e[1] * w[0])
        t = np.clip(np.dot(w, e) / max(np.dot(e, e), 1e-12), 0.0, 1.0)
        d = min(d, float(np.linalg.norm(w - t * e)))
    if all(c >= 0 for c in crosses) or all(c <= 0 for c in crosses):
        return 0.0
    return d


def blocked(p, footprints, clearance: float = CLEARANCE) -> bool:
    """footprints: convex quads, or PointObstacles."""
    p = np.asarray(p, float)[:2]
    if np.linalg.norm(p) < BASE_KEEPOUT:
        return True
    if isinstance(footprints, PointObstacles):
        return footprints.dist(p) < clearance
    return any(_quad_dist(p, np.asarray(q, float)) < clearance for q in footprints)


def _segment_clear(a, b, footprints, clearance) -> bool:
    n = max(2, int(np.linalg.norm(b - a) / (GRID / 2)) + 1)
    return not any(blocked(a + (b - a) * t, footprints, clearance) for t in np.linspace(0, 1, n))


def _astar(a, b, footprints, clearance):
    (x0, x1), (y0, y1) = BOUNDS
    nx, ny = int((x1 - x0) / GRID) + 1, int((y1 - y0) / GRID) + 1
    cell = lambda p: (int(round((p[0] - x0) / GRID)), int(round((p[1] - y0) / GRID)))
    pt = lambda c: np.array([x0 + c[0] * GRID, y0 + c[1] * GRID])
    start, goal = cell(a), cell(b)
    free = {}

    def ok(c):
        if c in (start, goal):
            return True
        if c not in free:
            free[c] = 0 <= c[0] < nx and 0 <= c[1] < ny and not blocked(pt(c), footprints, clearance)
        return free[c]

    steps = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
    openq = [(0.0, 0.0, start)]
    came, cost = {start: None}, {start: 0.0}
    while openq:
        _, g, c = heapq.heappop(openq)
        if c == goal:
            path = []
            while c is not None:
                path.append(pt(c))
                c = came[c]
            return path[::-1]
        if g > cost[c]:
            continue
        for dx, dy in steps:
            nb = (c[0] + dx, c[1] + dy)
            if not ok(nb):
                continue
            ng = g + np.hypot(dx, dy)
            if ng < cost.get(nb, np.inf):
                cost[nb], came[nb] = ng, c
                heapq.heappush(openq, (ng + np.hypot(goal[0] - nb[0], goal[1] - nb[1]), ng, nb))
    return None


def _simplify(path, footprints, clearance):
    """Keep only the points needed for straight, clear legs (string pulling)."""
    out, i = [path[0]], 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not _segment_clear(path[i], path[j], footprints, clearance):
            j -= 1
        out.append(path[j])
        i = j
    return out


def route(start_xy, goal_xy, footprints=(), clearance: float = CLEARANCE, z: float = SAFE_Z) -> np.ndarray:
    """Waypoints (N, 3) at height z from above start_xy to above goal_xy, around footprints.
    The first and last waypoints are always above the start and the goal. Raises ValueError if
    no path exists."""
    a, b = np.asarray(start_xy, float)[:2], np.asarray(goal_xy, float)[:2]
    if not footprints or _segment_clear(a, b, footprints, clearance):
        pts = [a, b]
    else:
        path = _astar(a, b, footprints, clearance)
        if path is None:
            raise ValueError("no clear path between start and goal")
        path[0], path[-1] = a, b
        pts = _simplify(path, footprints, clearance)
    return np.array([[p[0], p[1], z] for p in pts])


# ------------------------------------------------------------------------------------------
# Transfer paths over / around obstacles (L2/L3). Fixed strategies, tried in order:
#   1. "over":   the straight source -> destination line in the table plane; the obstacle height
#                profile along it (within CLEAR_XY of the hand); a smooth arch above that profile
#                plus HANG + MARGIN_Z, from a vertical lift at the cube to PRE_PLACE above the slot.
#   2. "around": if the arch would need more than Z_MAX, A* around the blocks that are too tall
#                (TALL_CLEAR_XY from them: room for the wrist and forearm), corners rounded, then
#                the same arch over the remaining blocks along that path.
# The gripper points straight down throughout; its yaw turns once, by the least angle that
# keeps the fingers square to the cube and closing along the stacking-area x axis at the slot.

CLEAR_XY = 0.07        # m, horizontal clearance from the hand / held cube to an obstacle
# m, horizontal clearance of the "around" route from walls too tall to pass over: the wrist and
# forearm stand out ~0.11 m beside the gripper site (link 6) plus their ~0.06 m radius; with
# CLEAR_XY, following the path exactly still hit tall walls in 53% of training carries (8 Dec)
TALL_CLEAR_XY = 0.18
HANG = 0.03            # m, lowest point of the held cube (and fingertips) below the gripper site
MARGIN_Z = 0.04        # m, vertical safety margin above an obstacle top
LIFT = 0.06            # m, vertical lift above the grasp before moving sideways
PRE_PLACE = 0.06       # m, above the slot where the transfer ends (env_train.PRE_PLACE)
Z_MAX = 0.55           # m, highest gripper-site height the planner uses
DS = 0.01              # m, path sample spacing
BLEND = 0.06           # m, half-width of the rounded arch corners


@dataclass
class Block:
    """One obstacle part: footprint corners (4, 2) and the top height above each corner (planar
    top: flat for boxes, sloping for prisms). Parts whose underside is above the table (window
    lintels) are treated as solid down to the table."""
    quad: np.ndarray
    top: np.ndarray

    def samples(self, step: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
        """Points covering the footprint (M, 2) and the top height at each (M,)."""
        q, t = np.asarray(self.quad, float), np.asarray(self.top, float)
        nu = max(2, int(np.ceil(np.linalg.norm(q[1] - q[0]) / step)) + 1)
        nv = max(2, int(np.ceil(np.linalg.norm(q[3] - q[0]) / step)) + 1)
        u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing="ij")
        u, v = u.ravel()[:, None], v.ravel()[:, None]
        w = np.hstack([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v])     # bilinear
        return w @ q, w @ t


OBST_RES = 0.005       # m, raster of the obstacle distance field


class PointObstacles:
    """Obstacle samples: footprint points (M, 2) and the top height at each (M,), e.g. the cells of
    a perceived height map (perception.HeightMap.points()) or Block.samples(). Distance queries
    use a distance field on a OBST_RES raster of the table."""

    def __init__(self, xy=None, tops=None):
        self.xy = np.zeros((0, 2)) if xy is None else np.asarray(xy, float).reshape(-1, 2)
        self.tops = np.zeros(0) if tops is None else np.asarray(tops, float).reshape(-1)
        (x0, x1), (y0, y1) = BOUNDS
        self._origin = np.array([x0, y0])
        shape = (int(np.ceil((x1 - x0) / OBST_RES)) + 1, int(np.ceil((y1 - y0) / OBST_RES)) + 1)
        self._dist = None
        if len(self.xy):
            ij = np.round((self.xy - self._origin) / OBST_RES).astype(int)
            ok = np.all((ij >= 0) & (ij < np.array(shape)), axis=1)
            if ok.any():
                free = np.ones(shape, np.uint8)
                free[ij[ok, 0], ij[ok, 1]] = 0
                self._dist = cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * OBST_RES

    def __len__(self) -> int:
        return len(self.xy)

    def subset(self, mask) -> "PointObstacles":
        return PointObstacles(self.xy[mask], self.tops[mask])

    def dist(self, p) -> float:
        """Distance (m) from a table point to the nearest sample (inf if there are none)."""
        if self._dist is None:
            return float("inf")
        ij = np.round((np.asarray(p, float)[:2] - self._origin) / OBST_RES).astype(int)
        ij = np.clip(ij, 0, np.array(self._dist.shape) - 1)
        return float(self._dist[ij[0], ij[1]])


def as_obstacles(obstacles) -> PointObstacles:
    """PointObstacles from Blocks, a height map (anything with .points()), an (xy, tops) pair or
    PointObstacles."""
    if isinstance(obstacles, PointObstacles):
        return obstacles
    if hasattr(obstacles, "points"):
        return PointObstacles(*obstacles.points())
    if isinstance(obstacles, tuple) and len(obstacles) == 2 and not isinstance(obstacles[0], Block):
        return PointObstacles(*obstacles)
    blocks = list(obstacles)
    if not blocks:
        return PointObstacles()
    pts, tops = zip(*(b.samples() for b in blocks))
    return PointObstacles(np.vstack(pts), np.concatenate(tops))


@dataclass
class TransferPath:
    points: np.ndarray     # (N, 3) gripper-site positions, grasp lift point first, pre-place last
    yaw: np.ndarray        # (N,) hand yaw (rad), gripper pointing down
    kind: str              # "over" or "around"
    clearance: np.ndarray  # (N,) site height minus the required height (>= 0 along the arch)


def _height_profile(xy: np.ndarray, obs: PointObstacles, clear_xy: float) -> np.ndarray:
    """Highest obstacle top within clear_xy of each point (N,); 0 where none."""
    out = np.zeros(len(xy))
    if not len(obs):
        return out
    lo, hi = xy.min(axis=0) - clear_xy, xy.max(axis=0) + clear_xy
    near = np.all((obs.xy >= lo) & (obs.xy <= hi), axis=1)
    pts, tops = obs.xy[near], obs.tops[near]
    for i in range(0, len(xy), 64):
        d2 = ((xy[i:i + 64, None, :] - pts[None, :, :]) ** 2).sum(axis=2)
        out[i:i + 64] = np.where(d2 < clear_xy ** 2, tops[None, :], 0.0).max(axis=1, initial=0.0)
    return out


def _upper_hull(s: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Upper concave hull of the points (s, z) (s increasing), evaluated at s."""
    hull = []
    for p in zip(s, z):
        while len(hull) >= 2:
            (s1, z1), (s2, z2) = hull[-2], hull[-1]
            if (z2 - z1) * (p[0] - s1) <= (p[1] - z1) * (s2 - s1):    # middle point not above
                hull.pop()
            else:
                break
        hull.append(p)
    hs, hz = np.array(hull).T
    return np.interp(s, hs, hz)


def _smooth(z: np.ndarray, width: int) -> np.ndarray:
    """Moving average (rounds the hull's corners); odd reflection at the ends keeps the end
    values and slopes."""
    width = min(width, len(z) - 1)
    if width < 2:
        return z
    pad = np.concatenate([2 * z[0] - z[width:0:-1], z, 2 * z[-1] - z[-2:-width - 2:-1]])
    k = np.ones(2 * width + 1) / (2 * width + 1)
    return np.convolve(pad, k, mode="valid")


def _arch(s: np.ndarray, z_req: np.ndarray, z0: float, z1: float) -> np.ndarray:
    """Smooth height profile z(s) >= z_req with z(0) = z0 and z(end) = z1."""
    req = z_req.copy()
    req[0], req[-1] = z0, z1
    w = int(round(BLEND / DS))
    lift = np.zeros_like(req)
    for _ in range(20):
        z = _smooth(_upper_hull(s, req + lift), w)
        z[0], z[-1] = z0, z1
        short = z_req - z
        short[[0, -1]] = 0.0
        if short.max() <= 1e-4:
            return z
        lift = lift + np.clip(short, 0, None) + 1e-3
    return np.maximum(z, z_req)


def _polyline(pts: np.ndarray, ds: float) -> tuple[np.ndarray, np.ndarray]:
    """Points every ~ds along a polyline (M, 2) and their arc length."""
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s_pts = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(2, int(np.ceil(s_pts[-1] / ds)) + 1)
    s = np.linspace(0.0, s_pts[-1], n)
    return np.stack([np.interp(s, s_pts, pts[:, 0]), np.interp(s, s_pts, pts[:, 1])], 1), s


def _round_corners(pts: np.ndarray, footprints, clearance: float, iters: int = 3) -> np.ndarray:
    """Chaikin corner cutting, kept only while every leg stays clear."""
    for _ in range(iters):
        if len(pts) < 3:
            break
        new = [pts[0]]
        for a, b in zip(pts[:-1], pts[1:]):
            new += [0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b]
        new = np.array(new[:1] + new[2:-1] + [pts[-1]])
        if not all(_segment_clear(a, b, footprints, clearance) for a, b in zip(new[:-1], new[1:])):
            break
        pts = new
    return pts


def least_turn_yaws(cube_yaw: float, place_axis_yaw: float, ref_yaw: float = 0.0) -> tuple[float, float]:
    """Hand yaws (grasp, place) with the smallest turn between them: the grasp is square to the
    cube (cube_yaw + k 90 deg), the place has the fingers closing along the stacking-area axis
    (place_axis_yaw + j 180 deg). Ties go to the grasp nearest ref_yaw."""
    best = None
    for k in range(-4, 5):
        g = cube_yaw + k * np.pi / 2
        for j in range(-2, 3):
            p = place_axis_yaw + j * np.pi
            cost = abs(p - g) + 1e-3 * abs(g - ref_yaw)
            if best is None or cost < best[0]:
                best = (cost, g, p)
    return best[1], best[2]


def plan_transfer(start, goal, blocks=(), grasp_yaw: float = 0.0, place_yaw: float = 0.0,
                  z_max: float = Z_MAX) -> TransferPath:
    """Gripper-site path for carrying a cube from start (its centre, grasp height) to PRE_PLACE
    above goal (the slot centre), over or around the obstacles. `blocks`: Blocks, a perceived
    height map or obstacle samples (see as_obstacles). Raises ValueError if neither works."""
    a, b = np.asarray(start, float), np.asarray(goal, float)
    z0, z1 = a[2] + LIFT, b[2] + PRE_PLACE
    blocks = as_obstacles(blocks)

    def along(xy_pts, use_blocks):
        xy, s = _polyline(xy_pts, DS)
        req = _height_profile(xy, use_blocks, CLEAR_XY)
        req = np.where(req > 0, req + HANG + MARGIN_Z, 0.0)
        return xy, s, req

    xy, s, req = along(np.array([a[:2], b[:2]]), blocks)
    kind = "over"
    if req.max() > z_max:
        tall = blocks.tops + HANG + MARGIN_Z > z_max
        foot, low = blocks.subset(tall), blocks.subset(~tall)
        path = _astar(a[:2], b[:2], foot, TALL_CLEAR_XY)
        if path is None:
            raise ValueError("no transfer path: blocked over and around")
        path[0], path[-1] = a[:2], b[:2]
        pts = _round_corners(np.array(_simplify(path, foot, TALL_CLEAR_XY)), foot, TALL_CLEAR_XY)
        xy, s, req = along(pts, low)
        kind = "around"
    # obstacles within CLEAR_XY of the cube or the slot: rise / descend vertically until clear
    z0 = max(z0, req[s <= CLEAR_XY].max(initial=0.0))
    z_end = max(z1, req[s >= s[-1] - CLEAR_XY].max(initial=0.0))
    z = _arch(s, req, z0, z_end)
    if z.max() > z_max + 1e-6:
        raise ValueError(f"transfer path needs {z.max():.2f} m > z_max")
    # vertical lift at the start (grasp point first), vertical descent to PRE_PLACE at the end;
    # yaw turns along the arch
    lift = np.linspace(a[2], z0, max(2, int(np.ceil((z0 - a[2]) / DS)) + 1))[:-1]
    drop = np.linspace(z_end, z1, max(2, int(np.ceil((z_end - z1) / DS)) + 1))[1:] if z_end > z1 + 1e-9 else np.zeros(0)
    pts = np.vstack([np.column_stack([np.full(len(lift), a[0]), np.full(len(lift), a[1]), lift]),
                     np.column_stack([xy, z]),
                     np.column_stack([np.full(len(drop), xy[-1, 0]), np.full(len(drop), xy[-1, 1]), drop])])
    f = np.concatenate([np.zeros(len(lift)), s / max(s[-1], 1e-9), np.ones(len(drop))])
    yaw = grasp_yaw + (place_yaw - grasp_yaw) * (3 * f ** 2 - 2 * f ** 3)    # smooth start / stop
    clear = np.concatenate([np.full(len(lift), np.inf), z - req, np.full(len(drop), np.inf)])
    return TransferPath(pts, yaw, kind, clear)
