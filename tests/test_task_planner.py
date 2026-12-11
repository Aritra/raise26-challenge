import mujoco
import numpy as np
import pytest

from raise26_challenge import layouts as L
from raise26_challenge import perception as P
from raise26_challenge import scene as S
from raise26_challenge.task_planner import BUILD_ORDER, TaskPlanner


@pytest.fixture(scope="module")
def world():
    m = S.load_model()
    return m, mujoco.MjData(m), P.Camera.load(), mujoco.Renderer(m, 480, 640)


def perceive(world, seed, built=(), remove=()):
    m, d, cam, r = world
    S.reset_home(m, d, "perceive")
    L.apply(m, d, L.sample_cubes(seed))
    for slot, cube in built:
        S.set_cube_pose(m, d, cube, d.site(slot).xpos.copy(), S.slot_yaw(d))
    for cube in remove:                       # move a cube off the table (out of view)
        S.set_cube_pose(m, d, cube, [2.0, 2.0, 0.02])
    mujoco.mj_forward(m, d)
    r.update_scene(d, camera="birdseye")
    return P.perceive(r.render(), cam)


def test_first_task_is_nearest_green_to_first_slot(world):
    m, d, _, _ = world
    plan = TaskPlanner().plan(perceive(world, 0))
    assert plan.task.slot == "slot_r0_c0" and plan.task.colour == "green"
    slot = d.site("slot_r0_c0").xpos
    greens = [S.cube_pos(m, d, f"cube_green_{i}") for i in range(3)]
    nearest = min(greens, key=lambda p: np.linalg.norm(p[:2] - slot[:2]))
    assert np.linalg.norm(plan.task.cube.pos - nearest) < 0.003
    assert plan.blocked == [] and plan.filled == [] and not plan.done


def test_partial_wall_continues_in_order(world):
    built = [("slot_r0_c0", "cube_green_0"), ("slot_r0_c1", "cube_green_1"), ("slot_r0_c2", "cube_green_2"),
             ("slot_r1_c0", "cube_white_0")]
    plan = TaskPlanner().plan(perceive(world, 3, built))
    assert plan.task.slot == "slot_r1_c1" and plan.task.colour == "white"
    assert set(plan.filled) == {s for s, _ in built}
    assert not plan.task.cube.on_platform


def test_give_up_and_blocked_column(world):
    # only one saffron cube left in view; giving up on it blocks the remaining top-row slots
    built = [(s, f"cube_{c}_{int(s[-1])}") for s, c in zip(BUILD_ORDER[:6], ["green"] * 3 + ["white"] * 3)]
    perc = perceive(world, 4, built, remove=("cube_saffron_1", "cube_saffron_2"))
    tp = TaskPlanner()
    plan = tp.plan(perc)
    assert plan.task.slot == "slot_r2_c0" and plan.blocked == ["slot_r2_c1", "slot_r2_c2"]
    tp.give_up(plan.task.cube.pos)
    plan = tp.plan(perc)
    assert plan.task is None and plan.blocked == ["slot_r2_c0", "slot_r2_c1", "slot_r2_c2"]


def test_missing_support_blocks_above(world):
    perc = perceive(world, 5, remove=("cube_green_1", "cube_green_2"))
    plan = TaskPlanner().plan(perc)
    # one green: r0_c0 gets it; r0_c1/c2 have none, so r1_c1, r1_c2, r2_c1, r2_c2 lack support
    assert plan.task.slot == "slot_r0_c0"
    assert plan.blocked == ["slot_r0_c1", "slot_r0_c2", "slot_r1_c1", "slot_r1_c2", "slot_r2_c1", "slot_r2_c2"]


def test_full_wall_is_done(world):
    built = [(s, f"cube_{S.COLOURS[int(s[6])]}_{int(s[-1])}") for s in BUILD_ORDER]
    plan = TaskPlanner().plan(perceive(world, 6, built))
    assert plan.done and plan.task is None and len(plan.filled) == 9


def _perceive_offset(world, seed, built, shift=(0.0, 0.0), turn=0.0):
    """Like perceive(), the last built cube shifted (xy, m) and turned (rad) in its slot."""
    m, d, cam, r = world
    S.reset_home(m, d, "perceive")
    L.apply(m, d, L.sample_cubes(seed))
    for k, (slot, cube) in enumerate(built):
        p = d.site(slot).xpos.copy()
        yaw = S.slot_yaw(d)
        if k == len(built) - 1:
            p[:2] += shift
            yaw += turn
        S.set_cube_pose(m, d, cube, p, yaw)
    mujoco.mj_forward(m, d)
    r.update_scene(d, camera="birdseye")
    return P.perceive(r.render(), cam)


def test_placement_check_marks_a_shifted_or_turned_cube_misplaced(world):
    """A visible wall cube 14 mm off its slot, or turned 20 deg, fails the placement check: its
    slot is misplaced (not filled, not rebuilt) and the slots above it are blocked. Small errors
    (4 mm, 4 deg) still count as filled."""
    built = [("slot_r0_c0", "cube_green_0"), ("slot_r0_c1", "cube_green_1")]
    for shift, turn, bad in (((0.0, 0.014), 0.0, True), ((0.0, 0.0), np.deg2rad(20), True),
                             ((0.003, 0.003), np.deg2rad(4), False)):
        plan = TaskPlanner().plan(_perceive_offset(world, 3, built, shift, turn))
        if bad:
            assert plan.misplaced == ["slot_r0_c1"], (shift, turn, plan)
            assert "slot_r0_c1" not in plan.filled and {"slot_r0_c1", "slot_r1_c1", "slot_r2_c1"} <= set(plan.blocked)
            assert plan.task.slot == "slot_r0_c2"          # the build carries on elsewhere
        else:
            assert plan.misplaced == [] and {"slot_r0_c0", "slot_r0_c1"} <= set(plan.filled)
