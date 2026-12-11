"""Bird's-eye perception (kit module, replaceable): RGB image -> cubes and stacking-area pose.

Uses only published information: the camera parameters in `cameras.yaml` and the published scene
geometry below (cube size, platform size and height, slot offsets).

Method
  * Each cube's top face is its brightest part (spotlights from above + the cube's own glow), so
    per-colour HSV thresholds pick out top faces only; side faces are darker and excluded.
  * Top-face pixels are back-projected onto the horizontal plane at the top-face height, which
    removes perspective: the blob becomes a 40 mm square in metres. Its centroid is the cube
    centre (x, y) and the minimum-area rectangle gives the yaw (mod 90 deg).
  * Cubes standing on the platform are recognised by position and re-projected at their row's
    height (row from colour: green 0, white 1, saffron 2).
  * The stacking area is the wooden platform: its outline from above is the base rectangle on the
    table (z = 0), which gives the centre and yaw. Slot positions follow from the published
    offsets.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

CAMERAS_YAML = Path(__file__).parent / "cameras.yaml"

# ---- published geometry (tests check these against the scene XML) -------------------------
CUBE = 0.04
COLOURS = ("green", "white", "saffron")              # wall rows 0, 1, 2
PLATFORM_HEIGHT = 0.1524
PLATFORM_TOP_HALF = (0.03, 0.075)                     # stack-frame x, y
PLATFORM_BASE_HALF = (0.1180, 0.1630)
SLOT_Y = (-0.040, 0.0, 0.040)                        # column offsets along stack-frame y
SLOT_X = 0.0

# ---- colour thresholds on OpenCV HSV (H 0-180, S and V 0-255), top faces only ---------------
# Bird's-eye reference colours (published lighting): saffron (255,164,58), green (25,145,12),
# white 248-255, table (181,183,186), wood (94,65,38).
HSV_RANGES = {
    "saffron": ((5, 110, 200), (28, 255, 255)),
    "green": ((35, 110, 105), (85, 255, 255)),
    "white": ((0, 0, 228), (180, 40, 255)),   # V lower bound is replaced per image, see below
}
# White cubes vs the light aluminium table: the white threshold adapts to the table brightness
# measured in each image (halfway between the table and full white, at least WHITE_MIN_V), so it
# holds across the lighting range. A shape check then rejects brushed-metal streaks.
WHITE_MIN_V = 190
MAX_ASPECT = 1.35                    # metric top-face rectangle, long / short side
WOOD_RANGE = ((4, 60, 35), (26, 230, 185))
MIN_FILL, MAX_FILL = 0.55, 1.6       # blob area / expected top-face area (metric)


@dataclass
class Camera:
    """A camera as the kit's geometry uses it: an ideal pinhole (K, no distortion).

    The feeds are lens-distorted (published `K` and `dist`, cameras.yaml). `load` keeps those as
    K_raw / dist and sets K to the kit's rectified pinhole camera (same vertical focal length,
    principal point at the image centre); `undistort(img)` turns a feed into that pinhole image.
    Every other method works on rectified (undistorted) images and pixels."""
    K: np.ndarray
    R: np.ndarray            # world-from-camera rotation, OpenCV convention
    t: np.ndarray            # camera position in the world
    width: int
    height: int
    K_raw: np.ndarray | None = None      # the real camera's matrix (published)
    dist: np.ndarray | None = None       # its distortion coefficients k1 k2 p1 p2 k3 (published)

    @classmethod
    def load(cls, name: str = "birdseye", path: Path = CAMERAS_YAML) -> "Camera":
        y = yaml.safe_load(Path(path).read_text())
        c = y["cameras"][name]
        w, h = y["image"]["width"], y["image"]["height"]
        K_raw = np.array(c["K"], float)
        dist = np.array(c.get("dist", [0.0] * 5), float)
        f = K_raw[1, 1]
        K = np.array([[f, 0.0, w / 2], [0.0, f, h / 2], [0.0, 0.0, 1.0]])
        return cls(K, np.array(c["R_world_from_cam_opencv"], float), np.array(c["position"], float),
                   w, h, K_raw, dist)

    def undistort(self, img: np.ndarray) -> np.ndarray:
        """Feed (lens-distorted) -> rectified pinhole image with matrix K (published K_raw, dist)."""
        if self.K_raw is None or not np.any(self.dist):
            return img
        if getattr(self, "_maps", None) is None:
            self._maps = cv2.initUndistortRectifyMap(self.K_raw, self.dist, None, self.K,
                                                     (self.width, self.height), cv2.CV_16SC2)
        return cv2.remap(img, self._maps[0], self._maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def project(self, pw: np.ndarray) -> np.ndarray:
        """(N, 3) world points -> (N, 2) pixel coordinates (u right, v down)."""
        pc = (np.atleast_2d(pw) - self.t) @ self.R
        uv = pc @ self.K.T
        return uv[:, :2] / uv[:, 2:3]

    def backproject(self, uv: np.ndarray, z: float) -> np.ndarray:
        """(N, 2) pixels -> (N, 3) world points on the horizontal plane at height z."""
        uv = np.atleast_2d(np.asarray(uv, float))
        rays = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(self.K).T @ self.R.T
        s = (z - self.t[2]) / rays[:, 2]
        return self.t + rays * s[:, None]


@dataclass
class CubeDetection:
    colour: str
    pos: np.ndarray          # cube centre (x, y, z), world frame
    yaw: float               # rad, in [0, pi/2)
    on_platform: bool        # standing in the wall on the stacking platform
    fill: float              # metric blob area / expected top-face area (1 = fully visible)


@dataclass
class StackArea:
    pos: np.ndarray          # platform top centre (x, y, z)
    yaw: float               # rad, stack-frame x axis
    size: tuple[float, float]  # measured base half-extents (x, y)

    def slots(self) -> dict[str, np.ndarray]:
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        out = {}
        for r in range(3):
            for col, dy in enumerate(SLOT_Y):
                local = np.array([SLOT_X, dy])
                xy = self.pos[:2] + np.array([c * local[0] - s * local[1], s * local[0] + c * local[1]])
                out[f"slot_r{r}_c{col}"] = np.array([xy[0], xy[1], self.pos[2] + CUBE / 2 + CUBE * r])
        return out


@dataclass
class Perception:
    cubes: list[CubeDetection]
    stack: StackArea | None


def table_brightness(hsv: np.ndarray) -> float:
    """Typical V of the (unsaturated, lit) table in this image."""
    v, s = hsv[..., 2], hsv[..., 1]
    sel = v[(s < 40) & (v > 100)]
    return float(np.percentile(sel, 60)) if sel.size else 180.0


def colour_masks(rgb: np.ndarray) -> dict[str, np.ndarray]:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    out = {}
    for c, (lo, hi) in HSV_RANGES.items():
        lo = list(lo)
        if c == "white":
            t = table_brightness(hsv)
            lo[2] = int(max(WHITE_MIN_V, t + 0.5 * (255 - t)))
        out[c] = cv2.inRange(hsv, np.array(lo), np.array(hi))
    return out


def _contour_points(mask: np.ndarray) -> list[np.ndarray]:
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return [c[:, 0, :].astype(float) for c in cnts]


def _metric_pixels(cam: Camera, pts_px: np.ndarray, mask: np.ndarray, z: float):
    """Pixels of one blob back-projected to the plane at height z: (N, 2) points, (N,) areas."""
    x0, y0, w, h = cv2.boundingRect(pts_px.astype(np.int32))
    sub = np.zeros((h, w), np.uint8)
    cv2.drawContours(sub, [pts_px.astype(np.int32) - [x0, y0]], -1, 255, -1)
    sub &= mask[y0:y0 + h, x0:x0 + w]
    vs, us = np.nonzero(sub)
    px = np.c_[us + x0 + 0.5, vs + y0 + 0.5]       # pixel centres
    world = cam.backproject(px, z)
    du = cam.backproject(px + [1.0, 0.0], z) - world
    dv = cam.backproject(px + [0.0, 1.0], z) - world
    area = np.abs(du[:, 0] * dv[:, 1] - du[:, 1] * dv[:, 0])
    return world[:, :2], area


def _summarise(xy: np.ndarray, area: np.ndarray):
    """Centroid, yaw (mod 90 deg) and metric area of one cube's top-face pixels."""
    centre = (xy * area[:, None]).sum(0) / area.sum()
    (_, _), (w, h), _ = cv2.minAreaRect(xy.astype(np.float32))
    aspect = max(w, h) / max(min(w, h), 1e-6)
    # yaw from the 4-fold symmetric moment sum a (x + iy)^4: for a square at yaw psi it equals
    # -|M| exp(4 i psi), so psi = (arg M - pi) / 4 (mod 90 deg). Uses every pixel, so it is far
    # finer than a rectangle fit on a ~20 px blob.
    z = (xy[:, 0] - centre[0]) + 1j * (xy[:, 1] - centre[1])
    m4 = np.sum(area * z ** 4)
    yaw = (np.angle(m4) - np.pi) / 4 % (np.pi / 2)
    return centre, float(yaw), float(area.sum()), float(aspect)


def _split(xy: np.ndarray, area: np.ndarray, k: int):
    """Split a blob of k touching cubes into k pixel groups (k-means on metric coordinates)."""
    if k <= 1:
        return [(xy, area)]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-5)
    cv2.setRNGSeed(0)
    _, lab, _ = cv2.kmeans(xy.astype(np.float32), k, None, crit, 5, cv2.KMEANS_PP_CENTERS)
    lab = lab[:, 0]
    return [(xy[lab == i], area[lab == i]) for i in range(k) if (lab == i).sum() >= 6]


def _split_columns(xy: np.ndarray, area: np.ndarray, stack: StackArea, with_col: bool = False):
    c, s = np.cos(stack.yaw), np.sin(stack.yaw)
    ly = -s * (xy[:, 0] - stack.pos[0]) + c * (xy[:, 1] - stack.pos[1])
    col = np.argmin(np.abs(ly[:, None] - np.array(SLOT_Y)[None]), axis=1)
    out = [(i, (xy[col == i], area[col == i])) for i in range(len(SLOT_Y)) if (col == i).sum() >= 6]
    return out if with_col else [g for _, g in out]


def detect_stack_area(rgb: np.ndarray, cam: Camera) -> StackArea | None:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    wood = cv2.inRange(hsv, np.array(WOOD_RANGE[0]), np.array(WOOD_RANGE[1]))
    wood = cv2.morphologyEx(wood, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts = _contour_points(wood)
    if not cnts:
        return None
    big = max(cnts, key=lambda c: cv2.contourArea(c.astype(np.float32)))
    hull = cv2.convexHull(big.astype(np.float32))[:, 0, :]
    base = cam.backproject(hull, 0.0)[:, :2].astype(np.float32)
    (cx, cy), (w, h), ang = cv2.minAreaRect(base)
    if w * h < 0.5 * 4 * PLATFORM_BASE_HALF[0] * PLATFORM_BASE_HALF[1]:
        return None
    # long side of the base runs along the stack-frame y axis
    # minAreaRect's angle is the direction of its width side; the long side is the stack y axis
    long_dir = np.deg2rad(ang) + (np.pi / 2 if h > w else 0.0)
    yaw = (long_dir - np.pi / 2 + np.pi / 2) % np.pi - np.pi / 2   # stack x axis, in [-pi/2, pi/2)
    hx, hy = sorted((w / 2, h / 2))
    return StackArea(np.array([cx, cy, PLATFORM_HEIGHT]), float(yaw), (hx, hy))


def _on_platform(xy: np.ndarray, stack: StackArea | None, margin: float = 0.01) -> bool:
    if stack is None:
        return False
    c, s = np.cos(stack.yaw), np.sin(stack.yaw)
    d = xy - stack.pos[:2]
    lx, ly = c * d[0] + s * d[1], -s * d[0] + c * d[1]
    return abs(lx) <= PLATFORM_BASE_HALF[0] + margin and abs(ly) <= PLATFORM_BASE_HALF[1] + margin


SPILL_FILL = 0.5      # a wall column group below this fill, with nothing above it, is spill


def _merge_spill(wall: list, face: float) -> list:
    """Wall groups [(colour, row, col, xy, area)]: a group with fill < SPILL_FILL in a column
    where no higher row is seen is not a partly hidden cube (nothing hides it) but the edge of a
    neighbouring cube of the same colour that sits off its slot along the row; merge it into
    that neighbour so the neighbour's measured centre shows the offset (10 Dec: the placement
    check needs it)."""
    groups = [list(g) for g in wall]
    seen_rows = {}
    for colour, row, col, xy, area in groups:
        if area.sum() / face >= SPILL_FILL:
            seen_rows.setdefault(col, set()).add(row)
    keep = []
    for g in groups:
        colour, row, col, xy, area = g
        hidden = any(r > row for r in seen_rows.get(col, ()))
        if area.sum() / face < SPILL_FILL and not hidden:
            mates = [h for h in groups if h is not g and h[0] == colour and abs(h[2] - col) == 1
                     and h[4].sum() / face >= SPILL_FILL]
            if mates:
                m = max(mates, key=lambda h: h[4].sum())
                m[3], m[4] = np.concatenate([m[3], xy]), np.concatenate([m[4], area])
                continue
        keep.append(g)
    return keep


def detect_cubes(rgb: np.ndarray, cam: Camera, stack: StackArea | None) -> list[CubeDetection]:
    out = []
    wall = []                        # on-platform column groups, resolved after all colours
    face = CUBE * CUBE
    for colour, mask in colour_masks(rgb).items():
        # symmetric 3x3 kernel: an even-sized kernel shifts the mask by a pixel (~2 mm)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        for pts in _contour_points(mask):
            if len(pts) < 6:
                continue
            xy, area = _metric_pixels(cam, pts, mask, CUBE)
            if len(xy) < 6:
                continue
            centre = (xy * area[:, None]).sum(0) / area.sum()
            on_plat = _on_platform(centre, stack)
            z_top = PLATFORM_HEIGHT + CUBE * (COLOURS.index(colour) + 1) if on_plat else CUBE
            if on_plat:
                xy, area = _metric_pixels(cam, pts, mask, z_top)
            if on_plat:
                # the wall's columns are known: split by stack-frame y (neighbours touch, and a
                # taller cube can hide part of its neighbour's top, so area counts are unreliable)
                for col, (gxy, garea) in _split_columns(xy, area, stack, with_col=True):
                    wall.append((colour, COLOURS.index(colour), col, gxy, garea))
                continue
            groups, min_fill = _split(xy, area, max(1, int(round(area.sum() / face)))), MIN_FILL
            for gxy, garea in groups:
                centre, yaw, a, aspect = _summarise(gxy, garea)
                fill = a / face
                if not (min_fill <= fill <= MAX_FILL) or (not on_plat and aspect > MAX_ASPECT):
                    continue
                out.append(CubeDetection(colour, np.array([centre[0], centre[1], z_top - CUBE / 2]),
                                         yaw, on_plat, fill))
    for colour, row, col, gxy, garea in _merge_spill(wall, face):
        centre, yaw, a, aspect = _summarise(gxy, garea)
        fill = a / face
        if not (0.25 <= fill <= MAX_FILL + 0.6):     # a merged spill can exceed one face
            continue
        z_top = PLATFORM_HEIGHT + CUBE * (row + 1)
        out.append(CubeDetection(colour, np.array([centre[0], centre[1], z_top - CUBE / 2]), yaw, True, fill))
    return out


def perceive(rgb: np.ndarray, cam: Camera | None = None) -> Perception:
    """Full bird's-eye perception on one RGB image (H, W, 3, uint8)."""
    cam = cam or Camera.load()
    if rgb.shape[:2] != (cam.height, cam.width):
        raise ValueError(f"expected a {cam.width}x{cam.height} image, got {rgb.shape[1]}x{rgb.shape[0]}")
    stack = detect_stack_area(rgb, cam)
    return Perception(detect_cubes(rgb, cam, stack), stack)


def draw(rgb: np.ndarray, result: Perception, cam: Camera | None = None) -> np.ndarray:
    """Overlay detections on a copy of the image: cube outlines + labels, platform, slots."""
    cam = cam or Camera.load()
    img = rgb.copy()
    pen = {"green": (0, 255, 0), "white": (255, 0, 255), "saffron": (255, 64, 0)}
    for c in result.cubes:
        cy, sy = np.cos(c.yaw), np.sin(c.yaw)
        h = CUBE / 2
        corners = np.array([[c.pos[0] + cy * a - sy * b, c.pos[1] + sy * a + cy * b, c.pos[2] + h]
                            for a, b in ((-h, -h), (h, -h), (h, h), (-h, h))])
        uv = cam.project(corners).round().astype(np.int32)
        cv2.polylines(img, [uv], True, pen[c.colour], 1, cv2.LINE_AA)
        u, v = cam.project(c.pos + [0, 0, h])[0].round().astype(int)
        label = f"{c.colour[0].upper()} {c.pos[0]:.3f},{c.pos[1]:.3f} {np.rad2deg(c.yaw):.0f}d"
        cv2.putText(img, label, (u + 12, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(img, label, (u + 12, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.33, pen[c.colour], 1, cv2.LINE_AA)
    if result.stack is not None:
        st = result.stack
        cs, sn = np.cos(st.yaw), np.sin(st.yaw)
        bx, by = PLATFORM_BASE_HALF
        base = np.array([[st.pos[0] + cs * a - sn * b, st.pos[1] + sn * a + cs * b, 0.0]
                         for a, b in ((-bx, -by), (bx, -by), (bx, by), (-bx, by))])
        cv2.polylines(img, [cam.project(base).round().astype(np.int32)], True, (255, 255, 0), 1, cv2.LINE_AA)
        for p in result.stack.slots().values():
            u, v = cam.project(p)[0].round().astype(int)
            cv2.drawMarker(img, (u, v), (255, 255, 0), cv2.MARKER_CROSS, 6, 1)
    return img


# ---------------------------------------------------------------- in-hand cube (corner cameras)
# Side faces are darker than the top, so these thresholds are looser than the bird's-eye ones.
# White is separated from the light table by brightness (cube faces glow at ~205-255).
SIDE_HSV = {
    "saffron": ((5, 130, 120), (28, 255, 255)),
    "green": ((35, 90, 45), (90, 255, 255)),
    "white": ((0, 0, 205), (180, 45, 255)),
}
INHAND_METHOD = "edges"          # "edges" (all colours) or "mask" (colour IoU; white always edges)
_CORNERS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float) * (CUBE / 2)


def side_mask(rgb: np.ndarray, colour: str) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lo, hi = SIDE_HSV[colour]
    return cv2.inRange(hsv, np.array(lo), np.array(hi)) > 0


def _silhouette(cam: Camera, centre: np.ndarray, yaw: float, shape, origin) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    uv = cam.project(centre + _CORNERS @ R.T) - origin - 0.5   # pixel (i, j) has its centre at i + 0.5
    hull = cv2.convexHull(uv.astype(np.float32)).round().astype(np.int32)
    out = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(out, hull, 1)
    return out.astype(bool)


def estimate_held_cube(images: dict, cams: dict, robot_masks: dict, colour: str, guess: np.ndarray,
                       yaw: float, pad_axis: np.ndarray, span: float = 0.006):
    """Held-cube centre from the corner cameras.

    The grasp fixes the cube along the closing axis and squares its yaw to the fingers, so only
    the offset along the finger pads (`pad_axis`, unit xy) and the vertical slip are searched,
    within +-span of `guess`. For each hypothesis the cube silhouette is projected into every
    camera and compared (IoU, robot pixels excluded) with that camera's colour mask, inside a
    small region around the hypotheses so that wall cubes further away do not interfere.
    `robot_masks[cam]` is True where the robot (from its own joint angles) covers the image.
    Returns (centre, score) with score = mean IoU of the best hypothesis.
    """
    pad = np.array([pad_axis[0], pad_axis[1], 0.0])
    zax = np.array([0.0, 0.0, 1.0])

    def hyp(a, b):
        return guess + a * pad + b * zax

    views = []
    for name, cam in cams.items():
        # region of interest: all extreme hypotheses, plus a margin
        ext = np.concatenate([cam.project(hyp(a, b) + _CORNERS) for a in (-span, span) for b in (-span, span)])
        x0, y0 = np.floor(ext.min(0)).astype(int) - 3
        x1, y1 = np.ceil(ext.max(0)).astype(int) + 3
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, cam.width), min(y1, cam.height)
        if x1 - x0 < 5 or y1 - y0 < 5:
            continue
        crop = images[name][y0:y1, x0:x1]
        valid = ~robot_masks[name][y0:y1, x0:x1]
        if INHAND_METHOD == "edges" or colour == "white":
            # outline-to-edge fit: works for every colour (white side faces, V ~120-180, are as
            # bright as the table) and is not pulled by same-colour cubes nearby
            gray = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32), (3, 3), 0.8)
            m = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
            # ignore edges of the robot itself (dilated self-mask)
            valid = ~cv2.dilate(robot_masks[name][y0:y1, x0:x1].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        else:
            m = side_mask(crop, colour) & valid
        views.append((cam, m, valid, (y1 - y0, x1 - x0), np.array([x0, y0], float)))

    def score(a, b):
        tot, n = 0.0, 0
        for cam, m, valid, shape, origin in views:
            if INHAND_METHOD == "edges" or colour == "white":
                sil = _silhouette(cam, hyp(a, b), yaw, shape, origin).astype(np.uint8)
                edge = (cv2.morphologyEx(sil, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0) & valid
                if edge.sum() < 10:
                    continue
                tot += float(m[edge].mean()) / 255.0
                n += 1
                continue
            sil = _silhouette(cam, hyp(a, b), yaw, shape, origin) & valid
            union = (sil | m).sum()
            if sil.sum() < 15:          # cube hidden in this view
                continue
            tot += (sil & m).sum() / max(union, 1)
            n += 1
        return tot / max(n, 1)

    best, best_s = (0.0, 0.0), -1.0
    for step, half in ((0.001, span), (0.00025, 0.001)):
        ca, cb = best
        grid = np.arange(-half, half + 1e-9, step)
        for a in ca + grid:
            for b in cb + grid:
                sc = score(a, b)
                if sc > best_s:
                    best, best_s = (a, b), sc
    return hyp(*best), best_s


# ------------------------------------------------------------------------------------------
# Obstacle mapping (L3): visual hull of the obstacle silhouettes in the five calibrated feeds,
# reduced to a height map. Obstacles are blue with a light-blue speckle (the speckle is for
# pixel matching / triangulation across views; the hue segments them). Pixels that could hide
# an obstacle never carve what may lie behind them: deep shadow hides everything; a cube hides
# only what is lower than it (CUBE_HIDE_Z on the table, STACK_HIDE_Z over the stacking area);
# the robot hides only what is farther than its own surface (depth rendered from its joint
# angles, like its mask). Only voxels connected to the table are kept (obstacles stand on it).
OBSTACLE_HSV = ((105, 60, 15), (125, 255, 255))
DARK_V = 25                       # below this V a pixel is unknown (shadowed faces go black)
MAP_X, MAP_Y = (-0.12, 0.93), (-0.58, 0.58)                 # mapped volume (table top up)
MAP_Z = 0.52                      # m, just above the tallest published obstacle (obstacles.TALL_HEIGHT)
CUBE_HIDE_Z = 0.05                # m, a table cube hides nothing above this
STACK_HIDE_Z, STACK_HIDE_R = 0.32, 0.15   # m, the same for cubes on the stack (within R of its centre)
ROBOT_DEPTH_MARGIN = 0.03         # m, voxels this close in front of the robot surface stay unknown
MAP_CELL = 0.01                   # m, voxel size (x, y, z)
MASK_DILATE = 2                   # px, silhouettes grown so thin wall tops are not carved away
MIN_OBST_VIEWS = 2                # a kept voxel is seen as obstacle by at least this many feeds


@dataclass
class HeightMap:
    """Obstacle top height (m above the table) per MAP_CELL column; 0 where free."""
    x0: float
    y0: float
    cell: float
    h: np.ndarray                 # (nx, ny)

    def points(self, min_h: float = 0.005) -> tuple[np.ndarray, np.ndarray]:
        """Centres (M, 2) and tops (M,) of the occupied cells (motion_planner obstacle samples)."""
        ix, iy = np.nonzero(self.h > min_h)
        xy = np.stack([self.x0 + (ix + 0.5) * self.cell, self.y0 + (iy + 0.5) * self.cell], 1)
        return xy, self.h[ix, iy]


def obstacle_masks(rgb: np.ndarray, robot_mask: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Boolean masks of one feed, dilated by MASK_DILATE: obstacle, dark, cube, robot (the last
    three exclude obstacle pixels)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    k = np.ones((2 * MASK_DILATE + 1,) * 2, np.uint8)
    grow = lambda m: cv2.dilate(m.astype(np.uint8), k) > 0
    obst = grow(cv2.inRange(hsv, np.array(OBSTACLE_HSV[0]), np.array(OBSTACLE_HSV[1])) > 0)
    cube = np.zeros(obst.shape, bool)
    for m in colour_masks(rgb).values():
        cube |= m > 0
    out = {"obstacle": obst, "dark": grow(hsv[..., 2] < DARK_V) & ~obst, "cube": grow(cube) & ~obst,
           "robot": np.zeros(obst.shape, bool)}
    if robot_mask is not None:
        out["robot"] = grow(robot_mask) & ~obst
    return out


def grounded(occ: np.ndarray, base_layers: int = 2) -> np.ndarray:
    """The voxels connected (6-neighbourhood) to the bottom layers: obstacles stand on the table,
    so blobs floating free above it (seen by too few feeds to be carved) are dropped. Window
    lintels stay: they connect through the wall beside the window."""
    g = np.zeros_like(occ)
    g[:, :, :base_layers] = occ[:, :, :base_layers]
    while True:
        d = g.copy()
        for ax in range(3):
            hi = (slice(None),) * ax + (slice(1, None),)
            lo = (slice(None),) * ax + (slice(None, -1),)
            d[hi] |= g[lo]
            d[lo] |= g[hi]
        d &= occ
        if np.array_equal(d, g):
            return g
        g = d


def map_obstacles(images: dict, cams: dict, robot_masks: dict | None = None,
                  robot_depth: dict | None = None, stack_xy=None) -> HeightMap:
    """Height map of the obstacles (see obstacle_voxels)."""
    return height_map(obstacle_voxels(images, cams, robot_masks, robot_depth, stack_xy))


def height_map(occ: np.ndarray) -> HeightMap:
    """Top of the occupied voxels (MAP grid) per column."""
    top = np.where(occ.any(2), (occ.shape[2] - np.argmax(occ[:, :, ::-1], axis=2)) * MAP_CELL, 0.0)
    return HeightMap(MAP_X[0], MAP_Y[0], MAP_CELL, top)


def voxel_centres(shape) -> np.ndarray:
    """World centres (nx, ny, nz, 3) of the MAP voxel grid."""
    xs = MAP_X[0] + (np.arange(shape[0]) + 0.5) * MAP_CELL
    ys = MAP_Y[0] + (np.arange(shape[1]) + 0.5) * MAP_CELL
    zs = (np.arange(shape[2]) + 0.5) * MAP_CELL
    return np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), -1)


def obstacle_voxels(images: dict, cams: dict, robot_masks: dict | None = None,
                    robot_depth: dict | None = None, stack_xy=None) -> np.ndarray:
    """Occupied MAP voxels (nx, ny, nz) bool from calibrated feeds {name: rgb}, {name: Camera}.
    robot_masks / robot_depth {name: (H, W)}: where the robot covers each feed and its depth along
    the camera axis there (inf elsewhere); without depth the robot hides everything behind its
    mask. stack_xy: stacking-area centre (cubes stacked there hide up to STACK_HIDE_Z)."""
    xs = np.arange(MAP_X[0] + MAP_CELL / 2, MAP_X[1], MAP_CELL)
    ys = np.arange(MAP_Y[0] + MAP_CELL / 2, MAP_Y[1], MAP_CELL)
    zs = np.arange(MAP_CELL / 2, MAP_Z, MAP_CELL)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    cube_hide = np.full(len(pts), CUBE_HIDE_Z)
    if stack_xy is not None:
        near = np.linalg.norm(pts[:, :2] - np.asarray(stack_xy, float)[:2], axis=1) < STACK_HIDE_R
        cube_hide[near] = STACK_HIDE_Z
    low = pts[:, 2] <= cube_hide
    k = np.ones((2 * MASK_DILATE + 1,) * 2, np.uint8)
    keep = np.ones(len(pts), bool)
    votes = np.zeros(len(pts), np.int16)
    for name, rgb in images.items():
        cam = cams[name]
        m = obstacle_masks(rgb, None if robot_masks is None else robot_masks.get(name))
        pc = (pts - cam.t) @ cam.R
        front = pc[:, 2] > 1e-6
        uv = np.full((len(pts), 2), -1.0)
        uv[front] = (pc[front] @ cam.K.T)[:, :2] / (pc[front] @ cam.K.T)[:, 2:3]
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        seen = front & (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
        us, vs = u[seen], v[seen]
        o = np.zeros(len(pts), bool)
        n = np.zeros(len(pts), bool)
        o[seen] = m["obstacle"][vs, us]
        n[seen] = m["dark"][vs, us] | (m["cube"][vs, us] & low[seen])
        rob = m["robot"][vs, us]
        if robot_depth is not None and name in robot_depth:
            dep = np.where(np.isfinite(robot_depth[name]), robot_depth[name], 1e3).astype(np.float32)
            dep = cv2.erode(dep, k)                     # the dilated mask rim takes the nearest depth
            rob &= pc[seen, 2] > dep[vs, us] - ROBOT_DEPTH_MARGIN
        n[seen] |= rob
        keep &= ~seen | o | n
        votes += o
    return grounded((keep & (votes >= MIN_OBST_VIEWS)).reshape(X.shape))
