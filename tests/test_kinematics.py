import mujoco
import numpy as np

from raise26_challenge import env_train as E
from raise26_challenge import kinematics as K
from raise26_challenge import scene as S


def test_fk_matches_mujoco():
    m = S.load_model()
    d = mujoco.MjData(m)
    sid = m.site("gripper").id
    rng = np.random.default_rng(0)
    for q in [K.HOME_Q, K.PERCEIVE_Q] + [rng.uniform(E.spec.JOINT_LOW, E.spec.JOINT_HIGH) for _ in range(20)]:
        d.qpos[:7] = q
        mujoco.mj_kinematics(m, d)
        p, R = K.fk(q)
        assert np.allclose(p, d.site_xpos[sid], atol=1e-6)
        assert np.allclose(R, d.site_xmat[sid].reshape(3, 3), atol=1e-6)


def test_keyframes_match_scene():
    m = S.load_model()
    assert np.allclose(m.key("home").qpos[:7], K.HOME_Q)
    assert np.allclose(m.key("perceive").qpos[:7], K.PERCEIVE_Q)


def test_ik_reaches_above_cube_poses():
    for x, y, yaw in [(0.4, -0.3, 0.2), (0.6, 0.1, 1.2), (0.35, 0.4, 0.7)]:
        pos = np.array([x, y, 0.02 + 0.06])
        rot = K.grasp_rotation(yaw)
        q, ep, er = K.ik(pos, rot, K.HOME_Q)
        assert ep < 1e-3 and er < 1e-2
        p, R = K.fk(q)
        assert np.allclose(p, pos, atol=1e-3)


def test_cartesian_path_is_straight():
    pos = np.array([0.55, 0.1, 0.36])
    rot = K.grasp_rotation(0.4)
    path = K.cartesian_path(K.PERCEIVE_Q, pos, rot)
    assert path is not None and len(path) > 3
    p0 = K.fk(K.PERCEIVE_Q)[0]
    for q in path:
        p = K.fk(q)[0]
        d = pos - p0
        off = (p - p0) - np.dot(p - p0, d) / np.dot(d, d) * d
        assert np.linalg.norm(off) < 2e-3                    # on the line
    assert np.allclose(K.fk(path[-1])[0], pos, atol=1e-3)


def test_hold_target_matches_training_hold_ctrl():
    """The kit's gravity hold (published masses, no simulator) equals env_train.hold_ctrl."""
    m = S.load_model()
    assert np.allclose(K.KP, m.actuator_gainprm[:7, 0])
    rng = np.random.default_rng(1)
    for q in [K.HOME_Q, K.PERCEIVE_Q] + [rng.uniform(E.spec.JOINT_LOW, E.spec.JOINT_HIGH) for _ in range(20)]:
        assert np.allclose(K.hold_target(q), E.hold_ctrl(m, q), atol=2e-4)
