from dataclasses import asdict

import numpy as np

from raise26_challenge import episode_scene as ES
from raise26_challenge import runner as R
from tests import onnx_helpers as H


def test_episode_policy_finishes_and_scores_deterministically(tmp_path):
    H.episode_counter(tmp_path / "p.onnx", finish_after=5)
    sc = ES.sample(11, 1)
    a = R.run_episode(sc, R.OnnxPolicy(tmp_path / "p.onnx"), max_steps=50)
    b = R.run_episode(sc, R.OnnxPolicy(tmp_path / "p.onnx"), max_steps=50)
    assert a.finished and a.steps == 6
    assert asdict(a) == asdict(b)
    assert a.placement == 0.0 and a.compactness == 0.0 and a.smoothness == 0.0
    assert a.efficiency >= 0.0 and a.penalty == 0.0


def test_kit_pipeline_perceives_and_sequences(tmp_path):
    H.skill_constant(tmp_path / "s.onnx", flags=(1.0, -1.0))     # says done at once
    pol = R.KitPipeline(tmp_path / "s.onnx", approach=False)
    res = R.run_episode(ES.sample(12, 2), pol, max_steps=40)
    tasks = [e for e in pol.log if e[0] == "task"]
    assert tasks and tasks[0][2] == "slot_r0_c0" and tasks[0][3] == "green"
    assert any(e[0] == "skill_end" and e[3] == "done" for e in pol.log)
    # the cube never moved, so each one is skipped (no replays) and the episode finishes early
    assert any(e[0] == "skip_cube" for e in pol.log)
    assert res.finished and res.steps < 40


def test_kit_maps_obstacles_and_plans_each_transfer(tmp_path):
    """L3: at each perceive the kit maps the obstacles from the five feeds (intersected over the
    episode) and plans the cube's transfer on that map; the path clears the true obstacles."""
    from raise26_challenge import motion_planner as MP
    H.skill_constant(tmp_path / "s.onnx", flags=(1.0, -1.0))
    sc = ES.sample(1, 3)
    pol = R.KitPipeline(tmp_path / "s.onnx", approach=False)
    R.run_episode(sc, pol, max_steps=40)
    paths = [e for e in pol.log if e[0] == "path"]
    assert len(paths) >= 2 and paths[0][3] in ("over", "around")
    assert pol.height_map is not None and (pol.height_map.h > 0.005).sum() > 300
    truth = MP.as_obstacles([b for st in sc.structures for b in st.blocks()])
    path = pol.task["path"]
    moving = np.linalg.norm(path.points[:, :2] - path.points[0, :2], axis=1) > 1e-9
    under = MP._height_profile(path.points[moving, :2], truth, 0.03) + MP.HANG - path.points[moving, 2]
    assert under.max() < 0.005


def test_kit_feeds_v01_skills_the_first_66_inputs(tmp_path):
    from raise26_challenge import skill_spec
    H.skill_constant(tmp_path / "s.onnx", flags=(1.0, -1.0), obs_size=skill_spec.OBS_SIZE_V01)
    pol = R.KitPipeline(tmp_path / "s.onnx", approach=False, map_obstacles=False)
    R.run_episode(ES.sample(12, 1), pol, max_steps=10)
    assert pol.obs_size == 66 and any(e[0] == "skill_end" for e in pol.log)


def test_images_render_only_when_read(tmp_path):
    H.episode_counter(tmp_path / "p.onnx")
    pol = R.OnnxPolicy(tmp_path / "p.onnx")
    assert "images" not in pol.net.inputs
    m, d = ES.build(ES.sample(1, 1))
    import mujoco
    r = mujoco.Renderer(m, 480, 640)
    s = R.Sensors(m, d, r, 0, np.zeros(8, np.float32), 1)
    assert s._images is None
    assert s.images.shape == (5, 480, 640, 3) and s.images.dtype == np.uint8
    r.close()


def test_kit_pipeline_can_ignore_give_up(tmp_path):
    H.skill_constant(tmp_path / "s.onnx", flags=(-1.0, 1.0))     # always "gives up"
    pol = R.KitPipeline(tmp_path / "s.onnx", give_up=False, approach=False)
    R.run_episode(ES.sample(12, 1), pol, max_steps=30)
    assert not any(e[0] == "skill_end" for e in pol.log)          # keeps working on the cube
    pol = R.KitPipeline(tmp_path / "s.onnx", approach=False)
    R.run_episode(ES.sample(12, 1), pol, max_steps=30)
    assert any(e[0] == "skill_end" and e[3] == "give_up" for e in pol.log)


def test_kit_approach_reaches_above_the_cube_without_touching_it(tmp_path):
    """The kit's approach move ends 6 cm above the chosen cube, hand square to it; no cube moves."""
    from raise26_challenge import kinematics as K
    from raise26_challenge import scene as S
    H.skill_constant(tmp_path / "s.onnx", flags=(-1.0, -1.0))
    pol = R.KitPipeline(tmp_path / "s.onnx", give_up=False)
    sc = ES.sample(12, 1)
    seen = {}
    orig = pol._skill

    def spy(s):
        if "q" not in seen:
            seen["q"], seen["cube"] = s.parts["joint_pos"].copy(), pol.task["cube"].copy()
            seen["moved"] = max(np.linalg.norm(S.cube_pos(s._m, s._d, n) - sc.cubes[n][0]) for n in S.CUBE_NAMES)
        return orig(s)
    pol._skill = spy
    R.run_episode(sc, pol, max_steps=400)
    assert any(e[0] == "handover" and e[2] == "reached" for e in pol.log)
    p, _ = K.fk(seen["q"])
    assert np.linalg.norm(p - (seen["cube"] + [0, 0, R.KitPipeline.APPROACH_H])) < 0.01
    assert seen["moved"] < 1e-3


def test_kit_departs_straight_up_after_the_skill(tmp_path):
    """After the skill ends the kit lifts the hand vertically to SAFE_Z before the move home
    (a joint-space move from beside a placed cube swept it out of the wall)."""
    from raise26_challenge import motion_planner as MP
    H.skill_constant(tmp_path / "s.onnx", flags=(1.0, -1.0))     # done at once
    pol = R.KitPipeline(tmp_path / "s.onnx", give_up=False)
    path = []
    orig = pol._depart

    def spy(s):
        if "home" not in phases[phases.index("depart"):] and not pol.braking:   # first lift only
            path.append(s.parts["ee_pos"].copy())
        return orig(s)
    pol._depart = spy
    phases = []
    orig_act = pol.act

    def act(s):
        if not phases or phases[-1] != pol.phase:
            phases.append(pol.phase)
        return orig_act(s)
    pol.act = act
    R.run_episode(ES.sample(12, 1), pol, max_steps=700)
    assert "depart" in phases and phases[phases.index("depart") + 1] == "home"
    path = np.array(path)
    assert path[-1, 2] > MP.SAFE_Z - 0.02
    drift = np.linalg.norm(path[:, :2] - path[0, :2], axis=1)
    low = path[:, 2] < path[0, 2] + 0.05          # fingers may still be beside the cube
    assert drift[low].max() < 0.01 and drift.max() < 0.03


def test_kit_ends_skill_when_cube_released_near_slot(tmp_path):
    """Release detection: the cube estimate was within RELEASE_NEAR of the target while held and
    the gripper has been open RELEASE_STEPS steps -> the kit ends the skill ('released')."""
    H.skill_constant(tmp_path / "s.onnx", flags=(-1.0, -1.0))
    pol = R.KitPipeline(tmp_path / "s.onnx", give_up=False, approach=False)
    pol.reset(1)
    pol.phase = "skill"
    pol.task = dict(slot="slot_r0_c0", index=0, target=np.array([0.55, 0.26, 0.172]), slot_yaw=0.0,
                    cube=np.array([0.55, 0.26, 0.18]), cube_yaw=0.0, colour="green", held_steps=0,
                    waypoints=np.zeros((2, 3)), neighbours=np.zeros(3, np.float32), start=0, steps=0,
                    prev=np.zeros(8, np.float32), offset=None, hand_yaw0=None, frame=0.0,
                    cube0=np.array([0.40, -0.20, 0.02]))
    widths = [0.019, 0.019, 0.035, 0.035, 0.035]
    pol._cube_estimate = lambda s: (pol.task["cube"], 0.0)

    class Fake:
        def __init__(self, w, step):
            self.parts = {"joint_pos": np.array([0, 0.3, 0, -1.57, 0, 2.0, -0.78]), "joint_vel": np.zeros(7),
                          "gripper": np.array([w, w]), "joint_target": np.zeros(7),
                          "ee_pos": np.array([0.55, 0.26, 0.18]), "ee_rot": np.array([1, 0, 0, 0, -1, 0.0])}
            self.step = step
    for i, w in enumerate(widths):
        pol.act(Fake(w, i))
    ends = [e for e in pol.log if e[0] == "skill_end"]
    assert ends and ends[0][3] == "released" and ends[0][1] == 4
    assert pol.phase in ("depart", "home")


def test_kit_skips_cube_that_never_moved(tmp_path):
    """A skill that times out with the cube still where it started marks that cube given up, so the
    planner does not replay the same failure; a cube that moved is kept for a retry."""
    H.skill_constant(tmp_path / "s.onnx", flags=(-1.0, -1.0))

    class Fake:
        def __init__(self, step):
            self.parts = {"joint_pos": np.array([0, 0.3, 0, -1.57, 0, 2.0, -0.78]), "joint_vel": np.zeros(7),
                          "gripper": np.array([0.017, 0.017]), "joint_target": np.zeros(7),
                          "ee_pos": np.array([0.40, -0.20, 0.30]), "ee_rot": np.array([1, 0, 0, 0, -1, 0.0])}
            self.step = step
    for moved, skipped in ((0.002, True), (0.05, False)):
        pol = R.KitPipeline(tmp_path / "s.onnx", give_up=False, approach=False)
        pol.reset(1)
        pol.phase = "skill"
        start = np.array([0.40, -0.20, 0.02])
        pol.task = dict(slot="slot_r0_c2", index=2, target=np.array([0.55, 0.34, 0.172]), slot_yaw=0.0,
                        cube=start + [moved, 0, 0], cube_yaw=0.0, colour="green", held_steps=0,
                        waypoints=np.zeros((2, 3)), neighbours=np.zeros(3, np.float32), start=0,
                        steps=R.skill_spec.SKILL_TIMEOUT_STEPS - 1, prev=np.zeros(8, np.float32),
                        offset=None, hand_yaw0=None, frame=0.0, cube0=start)
        pol._cube_estimate = lambda s, pol=pol: (pol.task["cube"], 0.0)
        pol.act(Fake(0))
        assert [e[3] for e in pol.log if e[0] == "skill_end"] == ["timeout"]
        assert bool(pol.planner.given_up) == skipped
        assert any(e[0] == "skip_cube" for e in pol.log) == skipped


def test_kit_approach_far_side_cube_matches_training_branch(tmp_path):
    """A cube on the far side of the robot from the wall (seed 304, second green cube): the
    approach must end at the home-seeded IK configuration the training starts use, not the
    wrapped branch a straight line from the wall side reaches (the skill stalled there)."""
    from raise26_challenge import kinematics as K, motion_planner as MP
    H.skill_constant(tmp_path / "s.onnx", flags=(-1.0, -1.0))
    pol = R.KitPipeline(tmp_path / "s.onnx", give_up=False)
    pol.reset(1)
    cube, yaw = np.array([0.27, -0.23, 0.02]), 0.3
    # hand at transit height over the stacking area, as after placing a cube
    q_now, ep, _ = K.ik(np.array([0.55, 0.30, MP.SAFE_Z]), K.grasp_rotation(0.0), K.HOME_Q)
    assert ep < 1e-3
    for q0 in (q_now, pol.q_home):
        goals = pol._approach_goals(cube, yaw, q0)
        assert goals
        low = cube + [0, 0, pol.APPROACH_H]
        q_ref, _, _ = K.ik(low, K.grasp_rotation(yaw), K.HOME_Q)
        assert np.abs(goals[-1][0] - q_ref).max() < 0.1
        assert min(K.fk(q)[0][2] for q, _, _ in goals) > low[2] - 0.005


def test_kit_follow_pulls_run_ahead_targets_back(tmp_path):
    """With the position targets left far ahead of the arm (a skill's last fast actions), the
    follower walks them back to the goal's gravity hold instead of adding to them (no overshoot)."""
    H.skill_constant(tmp_path / "s.onnx", flags=(-1.0, -1.0))
    pol = R.KitPipeline(tmp_path / "s.onnx", give_up=False)
    pol.reset(1)
    q = np.array([0, 0.3, 0, -1.57, 0, 2.0, -0.78])
    goal = q + 0.02                      # just above the measured angles
    target = q + 0.3                     # targets far past the goal
    pol.phase, pol.goal_steps = "depart", 0
    pol.goals = [(goal, 0.01, pol.APPROACH_MAX), (goal, 0.01, pol.APPROACH_MAX)]

    class Fake:
        parts = {"joint_pos": q, "joint_target": target, "joint_vel": np.zeros(7), "gripper": np.array([0.04, 0.04])}
        step = 0
    a = pol.act(Fake()).action[:7]
    assert np.all(a < 0)


def test_kit_brakes_in_place_before_the_lift(tmp_path):
    """After a skill the kit first holds the arm where it is each step (targets = gravity hold of
    the measured angles), and plans the lift only once the arm is still."""
    from raise26_challenge import kinematics as K
    H.skill_constant(tmp_path / "s.onnx", flags=(-1.0, -1.0))
    pol = R.KitPipeline(tmp_path / "s.onnx", give_up=False)
    pol.reset(1)
    pol.phase, pol.braking, pol.goals, pol.goal_steps = "depart", True, [], 0
    q = np.array([0.2, 0.6, 0.0, -2.0, 0.0, 2.6, 0.6])

    class Fake:
        def __init__(self, vel):
            self.parts = {"joint_pos": q, "joint_target": q + 0.2, "joint_vel": np.full(7, vel),
                          "gripper": np.array([0.04, 0.04])}
            self.step = 0
    a = pol.act(Fake(0.5)).action[:7]
    assert np.allclose(a, np.clip((K.hold_target(q) - (q + 0.2)) / R.spec.JOINT_DELTA, -1, 1), atol=1e-6)
    assert pol.braking and not pol.goals
    pol.act(Fake(0.0))
    assert not pol.braking and pol.goals and pol.phase == "depart"
    assert K.fk(pol.goals[-1][0])[0][2] > K.fk(q)[0][2] + 0.05


def test_wrist_alignment_squares_the_fingers_across_the_row():
    import numpy as np
    from raise26_challenge import kinematics as K
    from raise26_challenge.runner import KitPipeline as KP
    q = np.asarray(K.HOME_Q, float)
    e0, de = KP.closing_axis_error(q, 0.0)
    assert abs(abs(de) - 1.0) < 0.05                       # hand down: joint 7 turns the fingers 1:1
    q1 = q.copy(); q1[6] += 0.1
    e1, _ = KP.closing_axis_error(q1, 0.0)
    assert abs((e1 - e0) - 0.1 * de) < 5e-3
    # the zone: held over the slot -> a joint 7 action toward zero error; low -> hold; else None
    kp = KP.__new__(KP); kp.log = []
    t = dict(target=np.array([0.55, 0.3, 0.172]), slot_yaw=e0 + 0.2, slot="slot_r0_c0", steps=0)
    p = dict(gripper=np.array([0.019]), joint_pos=q, joint_target=q.copy())
    a = kp._align(t, t["target"] + [0.0, 0.0, 0.05], p)
    assert a is not None and np.sign(-(-0.2) / de) == np.sign(a)   # error -0.2 rad -> turn back
    assert kp._align(t, t["target"] + [0.0, 0.0, 0.01], p) == 0.0
    assert kp._align(t, t["target"] + [0.1, 0.0, 0.05], p) is None
    p_open = dict(p, gripper=np.array([0.035]))
    assert kp._align(dict(t, near_held=False), t["target"] + [0.0, 0.0, 0.05], p_open) is None


def test_obstacle_check_sees_the_arm_inside_a_wall():
    import mujoco
    from raise26_challenge import kinematics as K
    sc = ES.sample(307, 3)
    chk = R.ObstacleCheck(sc)
    m, d = ES.build(sc)
    assert chk.active and not chk.overlap(d.qpos)          # perceive pose: clear of every wall
    mujoco.mj_forward(m, d)
    i = next(i for i in range(m.ngeom) if (m.geom(i).name or "").startswith("obst_")
             and 0.3 < np.linalg.norm(d.geom_xpos[i][:2]) < 0.7)
    top = d.geom_xpos[i] + [0.0, 0.0, m.geom_size[i][2] - 0.03]   # fingers 3 cm into the wall top
    q, ep, er = K.ik(top, K.grasp_rotation(0.0), K.HOME_Q)
    assert ep < 1e-3
    qpos = d.qpos.copy(); qpos[:7] = q
    assert chk.overlap(qpos)


def test_kit_lift_rises_straight_up_once_when_the_path_crosses_a_wall():
    from types import SimpleNamespace
    from raise26_challenge import kinematics as K
    from raise26_challenge.runner import KitPipeline as KP
    kp = KP.__new__(KP); kp.log = []
    q = np.asarray(K.HOME_Q, float)
    ee, rot = K.fk(q)
    cube0 = ee - [0.0, 0.0, 0.10]
    wall = SimpleNamespace(points=[ee, ee + [0.0, 0.1, 0.12], ee + [0.0, 0.2, 0.0]],
                           clearance=[ee[2], ee[2], ee[2]])          # the middle point clears a wall
    flat = SimpleNamespace(points=wall.points, clearance=[p[2] for p in wall.points])
    p = dict(gripper=np.array([0.019]), joint_pos=q)
    cube = cube0 + [0.0, 0.0, 0.03]
    t = lambda path: dict(path=path, cube0=cube0, steps=5, slot="slot_r0_c0")
    assert kp._lift_goals(t(flat), p, cube) == []                    # nothing to clear
    assert kp._lift_goals(t(wall), dict(p, gripper=np.array([0.035])), cube) == []   # not held
    assert kp._lift_goals(t(wall), p, cube0) == []                   # still on the table
    tw = t(wall)
    goals = kp._lift_goals(tw, p, cube)
    assert goals and tw["lift_checked"] and kp._lift_goals(tw, p, cube) == []   # once per task
    end, end_rot = K.fk(goals[-1][0])
    assert np.allclose(end[:2], ee[:2], atol=5e-3) and abs(end[2] - (ee[2] + 0.12)) < 5e-3
    assert np.allclose(end_rot, rot, atol=1e-2)                      # straight up, same grasp


def test_kit_approach_rises_over_walls_taller_than_the_transit_height():
    from raise26_challenge import kinematics as K
    from raise26_challenge import motion_planner as MP
    from raise26_challenge.runner import KitPipeline as KP
    kp = KP.__new__(KP); kp.log = []; kp.height_map = None
    q = np.asarray(K.HOME_Q, float)
    start, cube = K.fk(q)[0], np.array([0.55, 0.25, 0.02])
    assert kp._transit_z(start, cube) == MP.SAFE_Z                    # no map: unchanged
    mid = (start[:2] + cube[:2]) / 2                                   # a 0.41 m wall across the way
    xy = mid + np.stack(np.meshgrid(np.linspace(-0.02, 0.02, 5), np.linspace(-0.1, 0.1, 21)), -1).reshape(-1, 2)
    kp.height_map = (xy, np.full(len(xy), 0.41))
    z = kp._transit_z(start, cube)
    assert abs(z - (0.41 + MP.MARGIN_Z + MP.HANG)) < 1e-6
    goals = kp._approach_goals(cube, 0.0, q)
    assert goals and ("approach_high", round(z, 3)) in kp.log
    zs = [K.fk(g[0])[0][2] for g in goals]
    assert max(zs) > z - 0.01
    for g in goals:                                                     # never below z over the wall
        p = K.fk(g[0])[0]
        if np.linalg.norm(p[:2] - mid) < 0.05:
            assert p[2] > z - 0.02


def test_kit_max_row_limits_the_rows_attempted(tmp_path):
    H.skill_constant(tmp_path / "s.onnx")
    pol = R.KitPipeline(tmp_path / "s.onnx", max_row=0)
    pol.reset(3)
    assert pol.rows == 1                                        # L2/L3: bottom row only
    pol.reset(1)
    assert pol.rows == 1
    assert R.KitPipeline(tmp_path / "s.onnx").max_row == 2      # default: the full wall


def test_kit_stuck_retries_retry_a_cube_before_skipping_it(tmp_path):
    """A skill that ends with its cube unmoved: with stuck_retries=1 the kit retries that cube
    once (log 'retry_cube'), then skips it."""
    H.skill_constant(tmp_path / "s.onnx", flags=(1.0, -1.0))     # says done at once
    pol = R.KitPipeline(tmp_path / "s.onnx", approach=False, map_obstacles=False, stuck_retries=1)
    R.run_episode(ES.sample(12, 1), pol, max_steps=60)
    ev = [e[0] for e in pol.log if e[0] in ("retry_cube", "skip_cube")]
    assert ev[:2] == ["retry_cube", "skip_cube"]
    assert R.KitPipeline(tmp_path / "s.onnx").stuck_retries == 0       # default: skip at once


def test_kit_row_spread_aims_the_columns_apart_along_the_row():
    """row_spread s: column c is aimed (c - 1) * s along the row (perpendicular to the stacking
    area's x axis), so neighbours get a gap of s; rows above keep their column's offset."""
    import types
    import numpy as np
    from raise26_challenge import perception as P
    yaw = 0.3
    stack = P.StackArea(np.array([0.55, 0.3, 0.1524]), yaw, (0.118, 0.163))
    slots = stack.slots()
    along = np.array([-np.sin(yaw), np.cos(yaw)])
    for slot, c in (("slot_r0_c0", 0), ("slot_r1_c1", 1), ("slot_r2_c2", 2)):
        t = R.KitPipeline.__new__(R.KitPipeline)
        t.row_spread = 0.003
        tgt = R.KitPipeline._aim(t, slot, slots[slot], yaw)
        np.testing.assert_allclose(tgt[:2] - slots[slot][:2], (c - 1) * 0.003 * along, atol=1e-12)
        assert tgt[2] == slots[slot][2]
