"""Obstacle walls (PROPOSAL, organiser design 2026-12-02; shapes and ranges not yet published).

Obstacles are static walls on the table built from a small shape set:
  window   straight wall with a rectangular hole
  L, T, U  maze pieces (corners, junctions, open pens), arms may have holes
  slant    wall with a sloping top
  vtop     wall with a V-shaped top (low in the middle)
  tall     tall wall (0.40-0.50 m, above the reference's 0.36 m transfer height) with a window,
           on the work-area perimeter (far side, side edges)
  tall_across  the same wall anywhere on the table, so it can stand across transfer paths (the
           L3 motion planner routes around it; user decision 8 Dec)
  trap     narrow closed pen around a cube: the cube is visible but the open gripper cannot
           reach it (deliberately unreachable; a good policy gives up on it quickly)

Each part is a box or a convex prism (mesh) in the structure's frame; structures are placed with
(x, y, yaw) on the table. Layouts are deterministic per seed. Obstacles collide with cubes
(contype 4 / conaffinity 2); arm-obstacle contact is a safety check, not physics.

Walls are kept away from the cubes' grasp corridors (CUBE_CLEARANCE). L3 scenes (user decision
8 Dec) need at least MIN_CROSSINGS reachable cubes whose straight transfer line to the stacking
area crosses a wall of at least CROSS_MIN_H, and every cube behind a tall wall must have a planned
transfer (motion_planner.plan_transfer); inner walls go up to MAX_HEIGHT (was 0.20 m).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from raise26_challenge import layouts as L
from raise26_challenge import scene as S

THICK = 0.016            # wall thickness
MAX_HEIGHT = 0.30        # inner walls (0.20 m until 8 Dec)
TALL_HEIGHT = (0.40, 0.50)
MIN_CROSSINGS = 3        # L3: reachable cubes whose straight transfer crosses a wall (user, 8 Dec)
CROSS_MIN_H = 0.05       # m, lowest wall top that counts as a crossing
CROSS_SKIP = 0.06        # m, line length ignored next to the cube (its own lift column)
CROSS_CUBE_DIST = 0.45   # m, crossing cubes at least this far from the stacking area centre
CROSS_NEAR = 0.015       # m, wall samples this close to the line count as under it
MAX_TALL_CROSSINGS = 3   # L3: at most this many transfers behind a tall wall (the rest cross low walls)
MIN_LOW_CROSSINGS = 1    # L3: at least this many transfers over a low wall
CROSS_PLATFORM_MARGIN = 0.15   # m, L3 walls (not the trap) from the platform, so one wall next to it
                               # does not stand across every transfer
N_OBSTACLE_MATERIALS = 8   # obstacle_0..7 in tricolour.xml (scripts/make_obstacle_textures.py)
CUBE_CLEARANCE = 0.13    # obstacle footprint to reachable-cube centre (open hand + fingers)
STRUCT_GAP = 0.07        # between structures
BASE_KEEPOUT = 0.32      # around the robot base (x, y) = (0, 0)
PLATFORM_MARGIN = 0.05   # beyond the platform footprint
TABLE_X, TABLE_Y = (-0.12, 0.93), (-0.58, 0.58)
TRAP_INNER = 0.045       # half inner width of the trap pen: cube half 0.02 leaves 25 mm per side


@dataclass
class Part:
    kind: str                     # "box" or "prism"
    pos: np.ndarray               # local centre (box) / local origin (prism)
    size: np.ndarray | None = None  # box half-sizes
    yaw: float = 0.0              # local yaw (box)
    verts: np.ndarray | None = None  # prism vertices, local


@dataclass
class Structure:
    kind: str
    x: float
    y: float
    yaw: float
    parts: list[Part] = field(default_factory=list)

    def world_parts(self):
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        o = np.array([self.x, self.y, 0.0])
        for p in self.parts:
            if p.kind == "box":
                yield Part("box", o + R @ p.pos, p.size, self.yaw + p.yaw)
            else:
                yield Part("prism", o.copy(), None, self.yaw, p.verts @ R.T)

    def blocks(self) -> list:
        """Each part as a motion-planner Block: footprint corners and the top height above each
        (what obstacle perception is to deliver; ground truth here, for tests and the reference)."""
        from raise26_challenge.motion_planner import Block
        out = []
        for p, quad in zip(self.world_parts(), self.footprint()):
            if p.kind == "box":
                out.append(Block(quad, np.full(4, p.pos[2] + p.size[2])))
            else:
                out.append(Block(quad, p.pos[2] + p.verts[4:8, 2]))
        return out

    def footprint(self) -> list[np.ndarray]:
        """2-D corner arrays (4, 2) of each part's footprint, world frame."""
        out = []
        for p in self.world_parts():
            if p.kind == "box":
                c, s = np.cos(p.yaw), np.sin(p.yaw)
                hx, hy = p.size[:2]
                loc = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]])
                out.append(p.pos[:2] + loc @ np.array([[c, s], [-s, c]]))
            else:
                v = p.pos[:2] + p.verts[:, :2]
                out.append(v[[0, 1, 2, 3]])
        return out


# ------------------------------------------------------------------ part builders
def _box(cx, cy, cz, hx, hy, hz, yaw=0.0):
    return Part("box", np.array([cx, cy, cz]), np.array([hx, hy, hz]), yaw)


def _wall(x0, x1, h, y=0.0, window=None):
    """Wall along local x from x0 to x1 at local y, height h; optional window (cx, w, z0, z1)."""
    t = THICK / 2
    if window is None:
        return [_box((x0 + x1) / 2, y, h / 2, (x1 - x0) / 2, t, h / 2)]
    cx, w, z0, z1 = window
    a, b = cx - w / 2, cx + w / 2
    parts = [_box((x0 + a) / 2, y, h / 2, (a - x0) / 2, t, h / 2),
             _box((b + x1) / 2, y, h / 2, (x1 - b) / 2, t, h / 2),
             _box(cx, y, (z1 + h) / 2, w / 2, t, (h - z1) / 2)]
    if z0 > 0.004:
        parts.append(_box(cx, y, z0 / 2, w / 2, t, z0 / 2))
    return parts


def _prism(x0, x1, h0, h1, y=0.0):
    """Wall segment from x0 (height h0) to x1 (height h1): a convex prism with a sloping top.
    Vertex order: 4 bottom corners first (footprint), then the top."""
    t = THICK / 2
    v = np.array([[x0, y - t, 0], [x1, y - t, 0], [x1, y + t, 0], [x0, y + t, 0],
                  [x0, y - t, h0], [x1, y - t, h1], [x1, y + t, h1], [x0, y + t, h0]])
    return Part("prism", np.zeros(3), verts=v)


def _rot(parts, yaw, dx=0.0, dy=0.0):
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    out = []
    for p in parts:
        if p.kind == "box":
            out.append(Part("box", R @ p.pos + [dx, dy, 0], p.size, p.yaw + yaw))
        else:
            out.append(Part("prism", p.pos, verts=p.verts @ R.T + [dx, dy, 0]))
    return out


def _window(rng, length, h):
    w = rng.uniform(0.06, 0.09)
    z0 = rng.uniform(0.02, 0.05)
    z1 = min(h - 0.03, z0 + rng.uniform(0.05, 0.08))
    cx = rng.uniform(-length / 2 + w / 2 + 0.03, length / 2 - w / 2 - 0.03)
    return (cx, w, z0, z1)


def make_structure(kind: str, rng: np.random.Generator) -> list[Part]:
    h = rng.uniform(0.10, MAX_HEIGHT)
    if kind == "window":
        n = rng.uniform(0.20, 0.30)
        return _wall(-n / 2, n / 2, h, window=_window(rng, n, h))
    if kind == "L":
        a, b = rng.uniform(0.14, 0.22, 2)
        win = _window(rng, a, h) if rng.random() < 0.6 else None
        return (_wall(0, a, h, window=None if win is None else (win[0] + a / 2, *win[1:]))
                + _rot(_wall(THICK / 2, b, h), np.pi / 2, dx=THICK / 2))
    if kind == "T":
        a, b = rng.uniform(0.20, 0.28), rng.uniform(0.10, 0.16)
        win = _window(rng, a, h) if rng.random() < 0.6 else None
        return _wall(-a / 2, a / 2, h, window=win) + _rot(_wall(THICK / 2, b, h), -np.pi / 2)
    if kind == "U":
        w, d = rng.uniform(0.16, 0.22), rng.uniform(0.10, 0.16)
        win = _window(rng, w, h) if rng.random() < 0.6 else None
        return (_wall(-w / 2, w / 2, h, window=win)
                + _rot(_wall(THICK / 2, d, h), np.pi / 2, dx=-w / 2 + THICK / 2)
                + _rot(_wall(THICK / 2, d, h), np.pi / 2, dx=w / 2 - THICK / 2))
    if kind == "slant":
        n = rng.uniform(0.18, 0.28)
        lo = rng.uniform(0.04, 0.08)
        return [_prism(-n / 2, n / 2, lo, h)]
    if kind == "vtop":
        n = rng.uniform(0.20, 0.30)
        mid = rng.uniform(0.04, 0.08)
        return [_prism(-n / 2, 0.0, h, mid), _prism(0.0, n / 2, mid, h)]
    if kind in ("tall", "tall_across"):
        n = rng.uniform(0.30, 0.42)
        ht = rng.uniform(*TALL_HEIGHT)
        w, z0 = rng.uniform(0.08, 0.12), rng.uniform(0.12, 0.20)
        return _wall(-n / 2, n / 2, ht, window=(rng.uniform(-n / 4, n / 4), w, z0, z0 + rng.uniform(0.08, 0.12)))
    if kind == "trap":
        hh = rng.uniform(0.08, 0.11)
        r = TRAP_INNER + THICK / 2
        return (_wall(-r - THICK / 2, r + THICK / 2, hh, y=-r) + _wall(-r - THICK / 2, r + THICK / 2, hh, y=r)
                + _rot(_wall(-r + THICK / 2, r - THICK / 2, hh), np.pi / 2, dx=-r)
                + _rot(_wall(-r + THICK / 2, r - THICK / 2, hh), np.pi / 2, dx=r))
    raise ValueError(kind)


# ------------------------------------------------------------------ geometry helpers
def _cross2(a, b) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _rect_dist(pt: np.ndarray, corners: np.ndarray) -> float:
    """Distance from a 2-D point to a convex quad (0 inside), either vertex orientation."""
    d, signs = np.inf, []
    for i in range(4):
        a, b = corners[i], corners[(i + 1) % 4]
        e = b - a
        t = np.clip(np.dot(pt - a, e) / np.dot(e, e), 0, 1)
        d = min(d, float(np.linalg.norm(pt - (a + t * e))))
        signs.append(_cross2(e, pt - a))
    inside = all(x >= 0 for x in signs) or all(x <= 0 for x in signs)
    return 0.0 if inside else d


def _quads_dist(qa: np.ndarray, qb: np.ndarray) -> float:
    d = min(min(_rect_dist(p, qb) for p in qa), min(_rect_dist(p, qa) for p in qb))
    return d


def _quads(structures) -> np.ndarray:
    q = [q for st in structures for q in st.footprint()]
    return np.array(q) if q else np.zeros((0, 4, 2))


def points_quads_dist(pt: np.ndarray, quads: np.ndarray) -> float:
    """Distance from a 2-D point to the nearest of (N, 4, 2) convex quads (0 inside one)."""
    if len(quads) == 0:
        return np.inf
    a = quads
    b = np.roll(quads, -1, axis=1)
    e = b - a
    w = pt - a
    t = np.clip((w * e).sum(-1) / (e * e).sum(-1), 0, 1)
    d = np.linalg.norm(w - t[..., None] * e, axis=-1).min(1)
    cr = e[..., 0] * w[..., 1] - e[..., 1] * w[..., 0]
    inside = (cr >= 0).all(1) | (cr <= 0).all(1)
    return float(np.where(inside, 0.0, d).min())


def footprint_dist(xy, structures) -> float:
    return points_quads_dist(np.asarray(xy, float), _quads(structures))


# ------------------------------------------------------------------ layout sampling
@dataclass
class SceneLayout:
    seed: int
    structures: list[Structure]
    cubes: L.Layout
    unreachable: list[str]          # cubes the gripper cannot reach (inside a trap)


def _valid_placement(st: Structure, others: list[Structure], stack_xy, stack_half, stack_yaw=0.0,
                     margin: float = PLATFORM_MARGIN) -> bool:
    for q in st.footprint():
        if (q[:, 0] < TABLE_X[0]).any() or (q[:, 0] > TABLE_X[1]).any() or \
           (q[:, 1] < TABLE_Y[0]).any() or (q[:, 1] > TABLE_Y[1]).any():
            return False
        if (np.linalg.norm(q, axis=1) < BASE_KEEPOUT).any() or _rect_dist(np.zeros(2), q) < BASE_KEEPOUT:
            return False
        c, s_ = np.cos(stack_yaw), np.sin(stack_yaw)
        loc = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * np.asarray(stack_half)
        sq = np.asarray(stack_xy)[:2] + loc @ np.array([[c, s_], [-s_, c]])
        if _quads_dist(q, sq) < margin:
            return False
        for o in others:
            if any(_quads_dist(q, oq) < STRUCT_GAP for oq in o.footprint()):
                return False
    return True


def _tall_pose(rng):
    """Perimeter band: far side (wall along y) or a side edge (wall along x)."""
    band = rng.integers(0, 3)
    if band == 0:
        return rng.uniform(0.84, 0.88), rng.uniform(-0.30, 0.30), np.pi / 2 + rng.normal(0, 0.05)
    side = 1 if band == 1 else -1
    return rng.uniform(0.30, 0.70), side * rng.uniform(0.51, 0.55), rng.normal(0, 0.05)


def crossings(structures, cubes: dict, unreachable, stack_xy) -> dict[str, float]:
    """Reachable cube -> highest wall top under its straight transfer line (cube to the stacking
    area centre, in the table plane, the first CROSS_SKIP m next to the cube left out)."""
    from raise26_challenge import motion_planner as MP
    blocks = MP.as_obstacles([b for st in structures for b in st.blocks()])
    out = {}
    for name, (p, _) in cubes.items():
        if name in unreachable:
            continue
        a, b = np.asarray(p[:2], float), np.asarray(stack_xy, float)[:2]
        s = np.linspace(0.0, 1.0, 120)[:, None]
        line = a * (1 - s) + b * s
        line = line[np.linalg.norm(line - a, axis=1) > CROSS_SKIP]
        out[name] = float(MP._height_profile(line, blocks, CROSS_NEAR).max(initial=0.0))
    return out


def _crossing_ok(structures, cubes: dict, unreachable, stack_xy, min_crossings: int) -> bool:
    if min_crossings <= 0:
        return True
    from raise26_challenge import motion_planner as MP
    cross = crossings(structures, cubes, unreachable, stack_xy)
    if sum(h >= CROSS_MIN_H for h in cross.values()) < min_crossings:
        return False
    if sum(h > MAX_HEIGHT + 1e-6 for h in cross.values()) > MAX_TALL_CROSSINGS:
        return False
    if sum(CROSS_MIN_H <= h <= MAX_HEIGHT + 1e-6 for h in cross.values()) < MIN_LOW_CROSSINGS:
        return False
    # behind a tall wall: the planner must find a way around it (to the stacking area centre at
    # the top-row height, the hardest goal)
    blocks = [b for st in structures for b in st.blocks()]
    goal = np.array([*np.asarray(stack_xy, float)[:2], 0.30])
    for name, h in cross.items():
        if h > MAX_HEIGHT + 1e-6:
            try:
                MP.plan_transfer(np.asarray(cubes[name][0], float), goal, blocks)
            except ValueError:
                return False
    return True


def sample_scene(seed: int, kinds=("tall", "tall_across", "window", "U", "slant", "vtop", "T"),
                 trap_cube: str | None = "cube_saffron_2",
                 max_tries: int = 4000, attempts: int = 30, stack_xy=None, stack_yaw: float = 0.0,
                 keepout=None, min_crossings: int = 0) -> SceneLayout:
    """Deterministic per seed. `stack_xy`, `stack_yaw`, `keepout`: a moved/rotated stacking area
    (default: the fixed v1 pose). If a layout does not fit, it is redrawn (same rng stream), up to
    `attempts` times.

    min_crossings = 0: obstacles first (random poses; `tall` on the perimeter), then the cubes in
    the free space (CUBE_CLEARANCE from every wall). min_crossings > 0 (L3): the trap; then
    min_crossings times a cube at least CROSS_CUBE_DIST from the stacking area whose straight
    transfer line crosses a placed low wall, or else with a new wall across it (25-50 % of the way
    from the cube, roughly square to it; `tall_across` first);
    then the other kinds at random poses (each left out if it does not fit in 400 tries); then the
    other cubes. The layout must pass _crossing_ok: >= min_crossings crossings, <= MAX_TALL_CROSSINGS
    behind a tall wall, >= MIN_LOW_CROSSINGS over a low wall, a planned path around every tall wall.
    """
    rng = np.random.default_rng(1_000_003 + seed)
    stack_xy = np.array(L.RANGES["stack_area"]["pos"] if stack_xy is None else stack_xy, float)
    from raise26_challenge.perception import PLATFORM_BASE_HALF
    unreachable = [trap_cube] if trap_cube else []

    def place(kind, structures, pose_fn, cubes=None, tries=max_tries):
        margin = CROSS_PLATFORM_MARGIN if (min_crossings > 0 and kind != "trap") else PLATFORM_MARGIN
        parts = make_structure(kind, rng)
        keep = None if cubes is None else np.array([p[:2] for n, (p, _) in cubes.items() if n not in unreachable])
        for _ in range(tries):
            pose = pose_fn()
            if pose is None:
                continue
            st = Structure(kind, *pose, parts)
            if keep is not None and min(points_quads_dist(c, _quads([st])) for c in keep) < CUBE_CLEARANCE:
                continue
            if not _valid_placement(st, structures, stack_xy, PLATFORM_BASE_HALF, stack_yaw, margin):
                continue
            return st
        return None

    def random_pose(kind):
        def f():
            x, y = rng.uniform(0.15, 0.85), rng.uniform(-0.52, 0.52)
            yaw = float(rng.uniform(0, np.pi))
            if kind == "tall":
                x, y, yaw = _tall_pose(rng)
            if kind == "trap" and not (0.40 <= np.hypot(x, y) <= 0.70):
                return None
            return x, y, yaw
        return f

    for attempt in range(attempts):
        structures: list[Structure] = []
        fixed = {}
        if min_crossings <= 0:
            ok = True
            for kind in list(kinds) + (["trap"] if trap_cube else []):
                st = place(kind, structures, random_pose(kind))
                if st is None:
                    ok = False
                    break
                structures.append(st)
                if kind == "trap":
                    fixed[trap_cube] = (np.array([st.x, st.y, S.CUBE_HALF]), float(rng.uniform(0, np.pi / 2)))
            if not ok:
                continue
            try:
                quads = _quads(structures)
                cubes = L.sample_cubes(seed + 7919 * attempt, max_tries=20000, fixed=fixed,
                                       avoid=lambda xy: points_quads_dist(np.asarray(xy, float), quads) < CUBE_CLEARANCE,
                                       stack_xy=stack_xy, keepout=keepout)
            except RuntimeError:
                continue
            return SceneLayout(seed, structures, cubes, unreachable)

        # L3: the trap; then min_crossings times a cube at least CROSS_CUBE_DIST from the
        # stacking area and a wall across its straight transfer line (tall_across first); then the
        # other kinds at random poses (each left out if it does not fit); then the other cubes
        if trap_cube:
            st = place("trap", structures, random_pose("trap"))
            if st is None:
                continue
            structures.append(st)
            fixed[trap_cube] = (np.array([st.x, st.y, S.CUBE_HALF]), float(rng.uniform(0, np.pi / 2)))
        rc = L.RANGES["cubes"]
        keep = keepout if keepout is not None else rc["stack_area_keepout"]

        def free(xy):
            quads = _quads(structures)
            return (rc["region_x"][0] <= xy[0] <= rc["region_x"][1]
                    and rc["region_y"][0] <= xy[1] <= rc["region_y"][1]
                    and rc["reach_radius"][0] <= np.linalg.norm(xy) <= rc["reach_radius"][1]
                    and np.linalg.norm(xy - stack_xy[:2]) >= CROSS_CUBE_DIST
                    and not L._in_keepout(xy, stack_xy, keep)
                    and points_quads_dist(xy, quads) >= CUBE_CLEARANCE
                    and all(np.linalg.norm(xy - q[:2]) >= rc["min_center_distance"] for q, _ in fixed.values()))
        names = [n for n in S.CUBE_NAMES if n not in unreachable]
        names = [names[i] for i in rng.permutation(len(names))[:min_crossings]]
        across = ["tall_across"] + [k for k in kinds if k not in ("tall", "tall_across")][:max(0, min_crossings - 1)]
        ok = True
        todo = list(across)
        for name in names:
            done = False
            # a spot whose straight line already crosses a placed low wall needs no new wall
            for _ in range(150):
                xy = np.array([rng.uniform(*rc["region_x"]), rng.uniform(*rc["region_y"])])
                if len(todo) < len(across) and free(xy) and CROSS_MIN_H <= crossings(
                        [st for st in structures if st.kind not in ("trap", "tall", "tall_across")],
                        {name: (np.array([xy[0], xy[1], S.CUBE_HALF]), 0.0)}, [], stack_xy)[name]:
                    fixed[name] = (np.array([xy[0], xy[1], S.CUBE_HALF]), float(rng.uniform(*rc["yaw"])))
                    done = True
                    break
            while not done and todo:
                kind = todo.pop(0)
                for _ in range(100):
                    xy = np.array([rng.uniform(*rc["region_x"]), rng.uniform(*rc["region_y"])])
                    if not free(xy):
                        continue
                    d = stack_xy[:2] - xy
                    u = d / np.linalg.norm(d)

                    def across_pose(xy=xy, d=d, u=u):
                        c = xy + rng.uniform(0.25, 0.50) * d + rng.normal(0, 0.03) * np.array([-u[1], u[0]])
                        return float(c[0]), float(c[1]), float(np.arctan2(u[1], u[0]) + np.pi / 2 + rng.uniform(-0.5, 0.5))
                    trial = dict(fixed)
                    trial[name] = (np.array([xy[0], xy[1], S.CUBE_HALF]), 0.0)
                    st = place(kind, structures, across_pose, trial, tries=40)
                    if st is not None:
                        structures.append(st)
                        fixed[name] = (np.array([xy[0], xy[1], S.CUBE_HALF]), float(rng.uniform(*rc["yaw"])))
                        done = True
                        break
            if not done:
                ok = False
                break
        across = [k for k in across if k not in todo]       # placed; the others join the clutter
        if not ok:
            continue
        for kind in kinds:              # the rest: clutter, left out when it does not fit
            if kind in across:
                continue
            st = place(kind, structures, random_pose(kind), fixed, tries=400)
            if st is not None:
                structures.append(st)
        quads = _quads(structures)
        try:
            cubes = L.sample_cubes(seed + 7919 * attempt, max_tries=20000, fixed=fixed,
                                   avoid=lambda xy: points_quads_dist(np.asarray(xy, float), quads) < CUBE_CLEARANCE,
                                   stack_xy=stack_xy, keepout=keepout)
        except RuntimeError:
            continue
        if not _crossing_ok(structures, cubes.cubes, unreachable, stack_xy, min_crossings):
            continue
        return SceneLayout(seed, structures, cubes, unreachable)
    raise RuntimeError(f"obstacle layout seed {seed}: no valid layout in {attempts} attempts")


# ------------------------------------------------------------------ model building
def build_model(layout: SceneLayout, xml=S.TRICOLOUR_XML) -> mujoco.MjModel:
    """Compile the tricolour scene with this layout's obstacles as static world geoms."""
    spec = mujoco.MjSpec.from_file(str(xml))
    add_structures(spec, layout.structures)
    return spec.compile()


def add_structures(spec: mujoco.MjSpec, structures) -> None:
    """Add obstacle structures to a scene spec as static world geoms."""
    wb = spec.worldbody
    k = 0
    for i, st in enumerate(structures):
        for j, p in enumerate(st.world_parts()):
            g = wb.add_geom()
            g.name = f"obst_{i}_{st.kind}_{j}"
            g.contype, g.conaffinity, g.condim = 4, 2, 3
            g.material = f"obstacle_{k % N_OBSTACLE_MATERIALS}"     # textures differ part to part
            k += 1
            if p.kind == "box":
                g.type = mujoco.mjtGeom.mjGEOM_BOX
                g.size = p.size
                g.pos = p.pos
                g.quat = S.yaw_quat(p.yaw)
            else:
                mesh = spec.add_mesh()
                mesh.name = f"obst_mesh_{i}_{j}"
                mesh.uservert = p.verts.flatten().tolist()
                g.type = mujoco.mjtGeom.mjGEOM_MESH
                g.meshname = mesh.name
                g.pos = p.pos


def obstacle_geoms(model: mujoco.MjModel) -> list[int]:
    return [i for i in range(model.ngeom) if (model.geom(i).name or "").startswith("obst_")]
