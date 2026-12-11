import mujoco
import numpy as np

from raise26_challenge import obstacles as O
from raise26_challenge import scene as S


def test_scene_is_deterministic_and_compiles():
    a, b = O.sample_scene(0), O.sample_scene(0)
    assert [(s.kind, s.x, s.y, s.yaw) for s in a.structures] == [(s.kind, s.x, s.y, s.yaw) for s in b.structures]
    m = O.build_model(a)
    assert len(O.obstacle_geoms(m)) > 10
    d = mujoco.MjData(m)
    S.reset_home(m, d, "perceive")
    mujoco.mj_step(m, d)


def test_constraints():
    for seed in range(3):
        lay = O.sample_scene(seed)
        kinds = [s.kind for s in lay.structures]
        assert kinds.count("tall") == 1 and kinds.count("tall_across") == 1 and "trap" in kinds
        for name, (p, _) in lay.cubes.cubes.items():
            dist = O.footprint_dist(p[:2], lay.structures)
            if name in lay.unreachable:
                trap = next(s for s in lay.structures if s.kind == "trap")
                assert np.hypot(p[0] - trap.x, p[1] - trap.y) < 1e-9
            else:
                assert dist >= O.CUBE_CLEARANCE
        for s in lay.structures:
            top = max((p.pos[2] + p.size[2]) if p.kind == "box" else p.verts[:, 2].max() for p in s.parts)
            assert top <= (O.TALL_HEIGHT[1] if s.kind.startswith("tall") else O.MAX_HEIGHT) + 1e-9


def test_l3_scenes_make_transfers_cross_walls():
    """L3 (user decision 8 Dec): at least MIN_CROSSINGS reachable cubes have a wall of at least
    CROSS_MIN_H across their straight transfer line, and each has a planned transfer path."""
    from raise26_challenge import episode_scene as ES, motion_planner as MP
    for seed in range(3):
        sc = ES.sample(seed, 3)
        cross = O.crossings(sc.structures, sc.cubes, sc.unreachable, sc.stack_pos[:2])
        assert sum(h >= O.CROSS_MIN_H for h in cross.values()) >= O.MIN_CROSSINGS
        blocks = [b for st in sc.structures for b in st.blocks()]
        for name, h in cross.items():
            if h >= O.CROSS_MIN_H:
                MP.plan_transfer(sc.cubes[name][0], np.r_[sc.stack_pos[:2], 0.30], blocks)
