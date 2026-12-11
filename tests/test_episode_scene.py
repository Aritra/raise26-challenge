import mujoco
import numpy as np
import pytest

from raise26_challenge import episode_scene as ES
from raise26_challenge import layouts as L
from raise26_challenge import perception as P
from raise26_challenge import scene as S


def test_deterministic_and_levels():
    a, b = ES.sample(3, 2), ES.sample(3, 2)
    assert np.allclose(a.stack_pos, b.stack_pos) and a.stack_yaw == b.stack_yaw
    assert all(np.allclose(a.cubes[n][0], b.cubes[n][0]) for n in S.CUBE_NAMES)
    assert len(ES.sample(3, 1).slots) == 3 and len(a.slots) == 9
    assert not ES.sample(4, 2).structures and ES.sample(4, 3).structures
    with pytest.raises(ValueError):
        ES.sample(0, 4)


def test_wall_pose_in_published_ranges_and_cubes_clear_of_it():
    r = L.RANGES["stack_area"]["random"]
    sides = set()
    for seed in range(20):
        sc = ES.sample(seed, 2)
        x, y = sc.stack_pos[:2]
        assert r["x"][0] <= x <= r["x"][1] and r["abs_y"][0] <= abs(y) <= r["abs_y"][1]
        assert r["yaw"][0] <= sc.stack_yaw <= r["yaw"][1]
        sides.add(np.sign(y))
        for p, _ in sc.cubes.values():
            assert np.linalg.norm(p[:2] - sc.stack_pos[:2]) > 0.15
    assert sides == {-1.0, 1.0}


def test_build_moves_wall_and_kit_perception_finds_it():
    sc = ES.sample(7, 2)
    m, d = ES.build(sc)
    assert np.allclose(d.site("stack_area").xpos[:2], sc.stack_pos[:2], atol=1e-9)
    assert S.slot_yaw(d) == pytest.approx(sc.stack_yaw, abs=1e-9)
    r = mujoco.Renderer(m, 480, 640)
    r.update_scene(d, camera="birdseye")
    perc = P.perceive(r.render())
    r.close()
    assert perc.stack is not None
    assert np.linalg.norm(perc.stack.pos[:2] - sc.stack_pos[:2]) < 0.005
    assert abs((perc.stack.yaw - sc.stack_yaw + np.pi / 2) % np.pi - np.pi / 2) < np.deg2rad(1.0)
    assert len([c for c in perc.cubes if not c.on_platform]) == 9


def test_l3_scenes_generate_for_many_seeds():
    for seed in range(100, 108):      # ~20 s per L3 scene (obstacle sampling)
        sc = ES.sample(seed, 3)
        assert sc.structures and sc.unreachable
