"""Demo video of the robot's reach envelope (workshop): three tiles with one orbiting camera,
each showing one grade band of the reach map as a semi-transparent cloud:

    safe (green) | moderate (orange) | extreme (red)

Bands, not nested sets: 'safe' = cells graded safe, 'moderate' = graded moderate, 'extreme' =
reachable but graded extreme (worst grade over the hand yaws, i.e. whatever the cube's yaw).
Only each band's surface cells are drawn (shells).

Two demo obstacles (one each side) are placed automatically from the map: each stands on the
table, cuts into the safe band, grazes the moderate band and stays >= 3 cm clear of the extreme.
Each tile's caption states the measured relation of each obstacle to its band.

usage: MUJOCO_GL=egl python scripts/render_reach_envelope.py --out runs/<dir>/reach_envelope.mp4
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy import ndimage

from raise26_challenge import episode_scene as ES
from raise26_challenge import kinematics as K
from raise26_challenge import reach_map as RM

BANDS = (("safe", 3, (0.10, 0.80, 0.25)), ("moderate", 2, (1.00, 0.55, 0.05)),
         ("extreme", 1, (0.90, 0.10, 0.10)))
CELL = 0.02
OBST_NAMES = ("blue box", "purple box")
OBST_RGBA = ((0.15, 0.30, 0.95, 0.95), (0.60, 0.20, 0.75, 0.95), (0.45, 0.45, 0.45, 0.95))


def bands(rm: RM.ReachMap):
    g = rm.grades.min(axis=-1)                       # worst over yaws
    return {name: g == k for name, k, _ in BANDS}, g


def surface(mask):
    """Cells of mask with a neighbour outside it (the band's shell)."""
    return mask & ~ndimage.binary_erosion(mask, border_value=0)


class Grid:
    """Box queries on the map grid: cells inside a box, distances to each band (precomputed)."""

    def __init__(self, rm, masks):
        self.rm, self.masks = rm, masks
        self.dist = {k: (ndimage.distance_transform_edt(~m) * CELL if m.any() else np.full(m.shape, np.inf))
                     for k, m in masks.items()}

    def _slices(self, c, hs):
        out = []
        for ax, cc, hh in zip((self.rm.x, self.rm.y, self.rm.z), c, hs):
            lo, hi = np.searchsorted(ax, cc - hh - 1e-9), np.searchsorted(ax, cc + hh + 1e-9, "right")
            out.append(slice(lo, hi))
        return tuple(out)

    def relation(self, c, hs, band):
        """(cells of the band inside the box, distance from the box to the band in m)."""
        sl = self._slices(c, hs)
        n = int(self.masks[band][sl].sum())
        if n:
            return n, 0.0
        grown = self.dist[band][self._slices(c, np.asarray(hs) + CELL)]
        return 0, float(max(0.0, grown.min() - CELL)) if grown.size else np.inf


def place_obstacles(grid, n=2):
    """Boxes standing on the table that cut into the safe band, touch the moderate band (<= 1 cm,
    at most 3 moderate cells inside) and stay >= 3 cm clear of the extreme band; the n with the
    most safe cells inside, on different sides of the robot (y > 0, y < 0)."""
    rel = grid.relation
    found = []
    for hx, hy in ((0.04, 0.10), (0.10, 0.04), (0.05, 0.05), (0.04, 0.16), (0.16, 0.04)):
        for h in (0.08, 0.12, 0.16, 0.20, 0.24, 0.28):
            for x in np.arange(0.20, 0.87, 0.02):
                for y in np.arange(-0.52, 0.53, 0.02):
                    if np.hypot(x, y) < 0.25:
                        continue
                    cb = (np.array([x, y, h / 2]), np.array([hx, hy, h / 2]))
                    ns, _ = rel(*cb, "safe")
                    if not ns:
                        continue
                    ne, de = rel(*cb, "extreme")
                    if ne or de < 0.03:
                        continue
                    nm, dm = rel(*cb, "moderate")
                    if nm <= 3 and dm <= 0.01:
                        found.append((ns, cb))
    chosen = []
    for side in (1, -1):
        c = [t for t in found if np.sign(t[1][0][1]) == side]
        if c:
            chosen.append(max(c, key=lambda t: t[0])[1])
    return chosen[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--tile", type=int, nargs=2, default=(560, 480))
    args = ap.parse_args()

    rm = RM.ReachMap.load()
    masks, _ = bands(rm)
    grid = Grid(rm, masks)
    obst = place_obstacles(grid)
    names = OBST_NAMES
    rels = {}
    for bname, _, _ in BANDS:
        rels[bname] = []
        for n, ob in zip(names, obst):
            if ob is None:
                continue
            k, dd = grid.relation(ob[0], ob[1], bname)
            rels[bname].append(f"{n}: {'inside (%d cells)' % k if k else 'touches' if dd <= 0.01 else 'clear %.0f cm' % (dd * 100)}")
    print("obstacles", [(n, np.round(o[0], 3).tolist(), np.round(o[1] * 2, 3).tolist()) for n, o in zip(names, obst) if o is not None])
    print("relations", rels)

    m, d = ES.build(ES.sample(100, 1))
    d.qpos[:7] = K.HOME_Q
    d.qpos[7:9] = 0.04
    mujoco.mj_forward(m, d)
    w, h = args.tile
    r = mujoco.Renderer(m, h, w, max_geom=30000)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = (0.35, 0.0, 0.20)
    cam.distance, cam.elevation = 2.1, -28.0
    rig = {g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.endswith("_mount")
           or (m.geom(g).name or "").endswith(("_post", "_bracket"))}     # camera rig: hidden
    shells = {}
    for bname, _, rgb in BANDS:
        idx = np.argwhere(surface(masks[bname]))
        shells[bname] = (np.stack([rm.x[idx[:, 0]], rm.y[idx[:, 1]], rm.z[idx[:, 2]]], 1), rgb)
        print(bname, "cells", int(masks[bname].sum()), "shell", len(idx))

    def add(scn, size, pos, rgba):
        if scn.ngeom >= scn.maxgeom:
            return
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_BOX, np.asarray(size, float),
                            np.asarray(pos, float), np.eye(3).ravel(), np.asarray(rgba, np.float32))
        scn.ngeom += 1

    frames = []
    n = int(args.seconds * args.fps)
    for f in range(n):
        cam.azimuth = 150.0 + 360.0 * f / n
        tiles = []
        for bname, _, rgb in BANDS:
            r.update_scene(d, camera=cam)
            scn = r.scene
            for k in range(scn.ngeom):
                g = scn.geoms[k]
                if g.objtype == int(mujoco.mjtObj.mjOBJ_GEOM) and g.objid in rig:
                    g.rgba[3] = 0.0
            pts, rgb = shells[bname]
            for p in pts:
                add(scn, (CELL * 0.45,) * 3, p, (*rgb, 0.18))
            for rgba, ob in zip(OBST_RGBA, obst):
                if ob is not None:
                    add(scn, ob[1], ob[0], rgba)
            img = np.ascontiguousarray(r.render())
            cv2.rectangle(img, (0, 0), (w, 34), (0, 0, 0), -1)
            col = tuple(int(255 * c) for c in rgb)
            cv2.putText(img, f"{bname} envelope", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)
            for i, line in enumerate(rels[bname]):
                cv2.putText(img, line, (10, h - 12 - 24 * (len(rels[bname]) - 1 - i)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            tiles.append(img)
        frames.append(np.hstack(tiles))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    import mediapy
    mediapy.write_video(str(args.out), frames, fps=args.fps)
    print("written", args.out, len(frames), "frames")


if __name__ == "__main__":
    main()
