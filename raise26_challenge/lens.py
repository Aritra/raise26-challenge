"""Camera lenses: the five feeds come out as real cameras deliver them (user decision 10 Dec).

Every feed is lens-distorted (OpenCV / Brown-Conrady model: radial k1 k2 k3, tangential p1 p2),
with a principal point a few pixels off the image centre and a tiny fx / fy difference, like a
calibrated industrial camera. The numbers below are fixed (the same for every scene and team)
and published in cameras.yaml and calibration.yaml (`K`, `dist`), so a team can undistort with
`cv2.undistort(img, K, dist)` or `cv2.initUndistortRectifyMap`.

How a feed is made (evaluator side, `FeedRenderer`): MuJoCo renders an ideal pinhole image with
the camera's focal length on a slightly larger canvas (the barrel lens sees a little more than
the pinhole frame at its edges and corners); every output pixel is then looked up through the
lens model (`undistort_normalised`, the exact inverse of the published model) and
bilinearly interpolated. Pixel coordinates follow cameras.yaml (principal point near W/2, H/2).

Kit perception (perception.Camera) undistorts each feed back to an ideal pinhole camera using
only the published K and dist.
"""
from __future__ import annotations

import copy

import cv2
import mujoco
import numpy as np

from raise26_challenge import spec

# Per camera: dist = (k1, k2, p1, p2, k3); pp = principal-point offset from (W/2, H/2) in px;
# fx_over_fy = pixel aspect. Barrel distortion of a wide-angle (48 deg vertical) corner camera and
# a milder lens on the overhead camera; tangential terms from slight lens tilt.
LENSES = {
    "birdseye":       dict(dist=(-0.105, 0.021, 0.0004, -0.0003, 0.0), pp=(3.6, -2.4), fx_over_fy=1.0006),
    "cam_far_left":   dict(dist=(-0.262, 0.078, 0.0011, -0.0006, -0.0095), pp=(-4.1, 2.8), fx_over_fy=0.9995),
    "cam_far_right":  dict(dist=(-0.255, 0.074, -0.0008, 0.0009, -0.0088), pp=(5.2, -1.9), fx_over_fy=1.0004),
    "cam_near_left":  dict(dist=(-0.270, 0.083, 0.0006, 0.0012, -0.0101), pp=(-2.7, -3.3), fx_over_fy=1.0007),
    "cam_near_right": dict(dist=(-0.258, 0.076, -0.0012, -0.0004, -0.0092), pp=(3.1, 4.0), fx_over_fy=0.9997),
}
MARGIN_PX = 4                 # extra source canvas around what the lens needs


def pinhole_f(fovy_deg: float, height: int = spec.IMG_H) -> float:
    """Focal length (px) of MuJoCo's ideal camera with vertical field of view fovy."""
    return (height / 2) / np.tan(np.deg2rad(fovy_deg) / 2)


def camera_matrix(name: str, fovy_deg: float, width: int = spec.IMG_W, height: int = spec.IMG_H) -> np.ndarray:
    """K of the real (distorted) camera: the pinhole focal length, the lens's pixel aspect and
    principal-point offset."""
    lens = LENSES[name]
    f = pinhole_f(fovy_deg, height)
    return np.array([[f * lens["fx_over_fy"], 0.0, width / 2 + lens["pp"][0]],
                     [0.0, f, height / 2 + lens["pp"][1]],
                     [0.0, 0.0, 1.0]])


def dist_coeffs(name: str) -> np.ndarray:
    return np.array(LENSES[name]["dist"], float)


_GRIDS: dict = {}


def _normalised_grid(K, D, width, height):
    """Undistorted normalised coordinates (x/z, y/z) of every output pixel, shape (H, W, 2)
    (cached: the lenses are fixed)."""
    key = (K.tobytes(), D.tobytes(), width, height)
    if key not in _GRIDS:
        _GRIDS[key] = _compute_grid(K, D, width, height)
    return _GRIDS[key]


def distort_normalised(x, y, D):
    """The published lens model on normalised pinhole coordinates (OpenCV's equations)."""
    k1, k2, p1, p2, k3 = D
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return xd, yd


def undistort_normalised(xd, yd, D, iters: int = 200):
    """Inverse of `distort_normalised` by fixed-point iteration (OpenCV's undistortPoints scheme,
    run to convergence); checked to < 1e-9 by the caller's residual."""
    k1, k2, p1, p2, k3 = D
    x, y = xd.copy(), yd.copy()
    for _ in range(iters):
        r2 = x * x + y * y
        radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        x, y = (xd - dx) / radial, (yd - dy) / radial
    return x, y


def _compute_grid(K, D, width, height):
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    xd = (u - K[0, 2]) / K[0, 0]
    yd = (v - K[1, 2]) / K[1, 1]
    x, y = undistort_normalised(xd, yd, D)
    rx, ry = distort_normalised(x, y, D)
    assert max(np.abs(rx - xd).max(), np.abs(ry - yd).max()) < 1e-9, "lens inverse did not converge"
    return np.stack([x, y], -1)


class FeedRenderer:
    """Renders the camera feeds through their lenses (what the policy receives)."""

    def __init__(self, model: mujoco.MjModel, width: int = spec.IMG_W, height: int = spec.IMG_H,
                 cameras=spec.CAMERAS):
        self.width, self.height = width, height
        grids, need = {}, [0.0, 0.0]
        self.K, self.D, self.f = {}, {}, {}
        for c in cameras:
            fovy = float(model.cam_fovy[model.camera(c).id])
            K, D = camera_matrix(c, fovy, width, height), dist_coeffs(c)
            n = _normalised_grid(K, D, width, height)
            f = pinhole_f(fovy, height)
            need[0] = max(need[0], float(np.abs(n[..., 0]).max() * f))
            need[1] = max(need[1], float(np.abs(n[..., 1]).max() * f))
            grids[c], self.K[c], self.D[c], self.f[c] = n, K, D, f
        self.src_w = 2 * int(np.ceil(need[0] + MARGIN_PX))
        self.src_h = 2 * int(np.ceil(need[1] + MARGIN_PX))
        m2 = copy.deepcopy(model)           # rendering copy: wider pinhole canvas, same focal length
        for c in cameras:
            m2.cam_fovy[m2.camera(c).id] = float(np.rad2deg(2 * np.arctan((self.src_h / 2) / self.f[c])))
        m2.vis.global_.offwidth = max(int(m2.vis.global_.offwidth), self.src_w)
        m2.vis.global_.offheight = max(int(m2.vis.global_.offheight), self.src_h)
        self.model = m2
        self.renderer = mujoco.Renderer(m2, self.src_h, self.src_w)
        self.maps = {}
        for c, n in grids.items():
            mx = (n[..., 0] * self.f[c] + self.src_w / 2).astype(np.float32)
            my = (n[..., 1] * self.f[c] + self.src_h / 2).astype(np.float32)
            self.maps[c] = cv2.convertMaps(mx, my, cv2.CV_16SC2)

    def pinhole(self, data: mujoco.MjData, cam: str) -> np.ndarray:
        """The ideal (undistorted) wide render the feed is made from."""
        self.renderer.update_scene(data, camera=cam)
        return self.renderer.render()

    def feed(self, data: mujoco.MjData, cam: str) -> np.ndarray:
        """uint8 [H, W, 3]: the camera's lens-distorted image."""
        m1, m2 = self.maps[cam]
        return cv2.remap(self.pinhole(data, cam), m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def close(self):
        self.renderer.close()
