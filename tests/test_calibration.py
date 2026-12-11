"""calibration.yaml is complete (spec.CALIBRATION_KEYS) and matches what the generator builds."""
import importlib.util
from pathlib import Path

import yaml

from raise26_challenge import spec

ROOT = Path(__file__).resolve().parents[1]


def _gen():
    s = importlib.util.spec_from_file_location("export_calibration", ROOT / "scripts" / "export_calibration.py")
    mod = importlib.util.module_from_spec(s); s.loader.exec_module(mod)
    return mod


def test_calibration_has_every_key_and_is_up_to_date():
    pub = yaml.safe_load((ROOT / "raise26_challenge" / "calibration.yaml").read_text())
    for k in spec.CALIBRATION_KEYS:
        assert k in pub, k
    assert pub == yaml.safe_load(yaml.safe_dump(_gen().build(), sort_keys=False))


def test_calibration_never_gives_the_per_scene_poses():
    pub = yaml.safe_load((ROOT / "raise26_challenge" / "calibration.yaml").read_text())
    assert str(pub["wall"]["pose"]).startswith("NOT given")
    assert str(pub["obstacles"]["placement"]).startswith("NOT given")
    assert pub["cube"]["edge"] == 0.04 and pub["wall"]["slot_pitch"] == 0.04
    for c in pub["cameras"]["intrinsics_extrinsics"].values():
        assert len(c["dist"]) == 5 and c["dist"][0] < 0          # barrel lenses, published


def test_pairwise_calibration_is_consistent():
    """Project world points with each camera's P; the pairwise F holds for every pair."""
    import numpy as np
    cal = yaml.safe_load((ROOT / "raise26_challenge" / "calibration.yaml").read_text())["cameras"]
    rng = np.random.default_rng(0)
    pts = np.c_[rng.uniform(0.2, 0.8, 20), rng.uniform(-0.4, 0.4, 20), rng.uniform(0, 0.3, 20), np.ones(20)]
    proj = {}
    for n, c in cal["intrinsics_extrinsics"].items():
        x = (np.array(c["P"]) @ pts.T).T
        proj[n] = np.c_[x[:, :2] / x[:, 2:], np.ones(20)]
    for key, pr in cal["pairs"].items():
        i, j = key.split("->")
        F = np.array(pr["F"])
        resid = np.abs(np.einsum("ni,ij,nj->n", proj[j], F, proj[i]))
        scale = np.linalg.norm(proj[j], axis=1) * np.linalg.norm(proj[i], axis=1) * np.abs(F).max()
        assert (resid / scale).max() < 1e-6, key
        Ti = np.array(cal["intrinsics_extrinsics"][i]["T_world_from_cam"])
        Tj = np.array(cal["intrinsics_extrinsics"][j]["T_world_from_cam"])
        assert abs(np.linalg.norm(Ti[:3, 3] - Tj[:3, 3]) - pr["baseline"]) < 1e-3


def test_projection_lands_on_the_cube_in_the_distorted_feeds():
    """A cube's top centre projected with the published K, dist and pose (cv2.projectPoints) is
    cube-coloured in each lens-distorted feed; the ideal pinhole projection (P) misses near the
    image edge, so the distortion is real."""
    import os
    os.environ.setdefault("MUJOCO_GL", "egl")
    import cv2
    import mujoco
    import numpy as np
    from raise26_challenge import episode_scene as ES
    from raise26_challenge import lens as L
    cal = yaml.safe_load((ROOT / "raise26_challenge" / "calibration.yaml").read_text())["cameras"]
    sc = ES.sample(100, 1)
    m, d = ES.build(sc)
    mujoco.mj_forward(m, d)
    fr = L.FeedRenderer(m)
    hits, shifts = 0, []
    for name in [c for c in sc.cubes if c.startswith("cube_green")]:
        top = d.body(name).xpos + [0, 0, 0.018]
        for cam, c in cal["intrinsics_extrinsics"].items():
            T = np.array(c["T_cam_from_world"])
            rvec, _ = cv2.Rodrigues(T[:3, :3])
            px, _ = cv2.projectPoints(top[None], rvec, T[:3, 3], np.array(c["K"]), np.array(c["dist"]))
            u, v = px.ravel().round().astype(int)
            if not (5 <= u < spec.IMG_W - 5 and 5 <= v < spec.IMG_H - 5):
                continue
            x = np.array(c["P"]) @ np.r_[top, 1.0]
            shifts.append(np.linalg.norm(x[:2] / x[2] - px.ravel()))
            img = fr.feed(d, cam).astype(int)
            pxl = img[v, u]
            hits += int(pxl[1] > pxl[0] + 20 and pxl[1] > pxl[2] + 20)    # green dominates
    assert hits >= 0.8 * len(shifts) and len(shifts) >= 6
    assert max(shifts) > 3.0          # distortion moves points by pixels


def test_undistorted_feed_matches_the_pinhole_render():
    """perception.Camera.undistort (published K, dist only) turns each feed back into the ideal
    pinhole image the kit's geometry assumes."""
    import os
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco
    import numpy as np
    from raise26_challenge import episode_scene as ES
    from raise26_challenge import lens as L
    from raise26_challenge import perception as P
    m, d = ES.build(ES.sample(104, 3))
    mujoco.mj_forward(m, d)
    fr = L.FeedRenderer(m)
    r = mujoco.Renderer(m, spec.IMG_H, spec.IMG_W)
    for cam in spec.CAMERAS:
        r.update_scene(d, camera=cam)
        ideal = r.render().astype(float)
        feed = fr.feed(d, cam)
        rect = P.Camera.load(cam).undistort(feed).astype(float)
        inner = (slice(20, -20), slice(20, -20))
        err_rect = np.abs(rect - ideal)[inner].mean()
        err_raw = np.abs(feed.astype(float) - ideal)[inner].mean()
        assert err_rect < 6.0, (cam, err_rect)
        assert err_raw > 1.5 * err_rect, (cam, err_raw, err_rect)
