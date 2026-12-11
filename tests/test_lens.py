"""Lens-distorted feeds (lens.py): the published model, the render canvas and the feed path."""
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np
import yaml

from raise26_challenge import episode_scene as ES
from raise26_challenge import lens as L
from raise26_challenge import runner as R
from raise26_challenge import spec


def test_cameras_yaml_publishes_the_lens_model():
    with open(os.path.join(os.path.dirname(L.__file__), "cameras.yaml")) as f:
        y = yaml.safe_load(f)
    for cam in spec.CAMERAS:
        c = y["cameras"][cam]
        np.testing.assert_allclose(c["dist"], L.dist_coeffs(cam))
        np.testing.assert_allclose(c["K"], L.camera_matrix(cam, c["fovy_deg"]), atol=1e-3)


def test_lens_model_is_monotonic_over_the_image():
    """No fold-over: the radial factor grows with radius across the whole (pinhole) frame."""
    for cam in spec.CAMERAS:
        k1, k2, _, _, k3 = L.dist_coeffs(cam)
        r = np.linspace(0, 1.0, 200)
        assert np.all(np.diff(r * (1 + k1 * r**2 + k2 * r**4 + k3 * r**6)) > 0), cam


def test_feed_canvas_covers_every_output_pixel_and_matches_the_published_model():
    m, d = ES.build(ES.sample(100, 1))
    mujoco.mj_forward(m, d)
    fr = L.FeedRenderer(m)
    for cam in spec.CAMERAS:
        mx, my = cv2.convertMaps(*fr.maps[cam], cv2.CV_32FC1)
        assert mx.min() >= 0 and my.min() >= 0
        assert mx.max() <= fr.src_w - 1 and my.max() <= fr.src_h - 1
        # a source (pinhole) pixel, distorted with the PUBLISHED model, lands where the map says
        n = np.array([[[0.31, -0.22]]])
        px, _ = cv2.projectPoints(np.c_[n[0], np.ones(1)], np.zeros(3), np.zeros(3), fr.K[cam], fr.D[cam])
        u, v = px.ravel()
        src = (n[0, 0, 0] * fr.f[cam] + fr.src_w / 2, n[0, 0, 1] * fr.f[cam] + fr.src_h / 2)
        assert abs(mx[int(round(v)), int(round(u))] - src[0]) < 1.0
        assert abs(my[int(round(v)), int(round(u))] - src[1]) < 1.0


def test_sensors_give_distorted_feeds_reproducibly():
    """Same scene -> same feeds. MuJoCo's GL renderer itself varies by up to 2 intensity levels
    with the render history (measured 10 Dec, plain mujoco.Renderer too), so allow that."""
    sc = ES.sample(102, 2)
    m, d = ES.build(sc)
    mujoco.mj_forward(m, d)
    fr = L.FeedRenderer(m)
    a = R.Sensors(m, d, fr, 0, np.zeros(spec.ACT_SIZE, np.float32), 3).images
    b = R.Sensors(m, d, L.FeedRenderer(m), 0, np.zeros(spec.ACT_SIZE, np.float32), 3).images
    assert a.shape == (5, spec.IMG_H, spec.IMG_W, 3) and a.dtype == np.uint8
    assert np.abs(a.astype(int) - b.astype(int)).max() <= 3
