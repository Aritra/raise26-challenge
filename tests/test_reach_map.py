import numpy as np

from raise26_challenge import episode_scene as ES
from raise26_challenge import reach_map as RM


def _tiny_map():
    x, y, z = np.array([0.4, 0.5]), np.array([0.0, 0.1]), np.array([0.02, 0.04])
    shape = (2, 2, 2, len(RM.YAWS))
    reach = np.ones(shape, bool)
    margin = np.full(shape, 0.3, np.float32)
    manip = np.full(shape, 1.0, np.float32)
    reach[1, 1, 1] = False                            # one cell out of reach
    margin[0, 1, 0, 0] = 0.01                         # one yaw near a joint limit
    margin[1, 0, 0] = 0.08                            # moderate margin
    return RM.ReachMap(x, y, z, RM.YAWS, reach, margin, manip)


def test_grades_from_margin_manipulability_and_reach():
    rm = _tiny_map()
    assert rm.grade([0.4, 0.0, 0.02]) == 3
    assert rm.grade([0.5, 0.1, 0.04]) == 0
    assert rm.grade([0.5, 0.0, 0.02]) == 2
    assert rm.grade([0.4, 0.1, 0.02]) == 1                         # worst over the yaws
    assert rm.grade([0.4, 0.1, 0.02], best=True) == 3
    assert rm.grade([0.4, 0.1, 0.02], yaw=RM.YAWS[0]) == 1
    assert rm.grade([0.4, 0.1, 0.02], yaw=RM.YAWS[0] + np.pi / 2) == 1   # 90 deg symmetry
    assert rm.grade([0.4, 0.1, 0.02], yaw=RM.YAWS[2]) == 3
    assert rm.grade([2.0, 0.0, 0.02]) == 0                          # off the grid


def test_ik_cells_reachable_in_front_and_not_far_away():
    from raise26_challenge import kinematics as K
    ok, margin, manip, _ = RM.solve_cell(np.array([0.55, 0.2, 0.02]), 0.0, (K.HOME_Q,))
    assert ok and margin > RM.SAFE[0] and manip > 0
    assert not RM.solve_cell(np.array([0.9, 0.6, 0.02]), 0.0, (K.HOME_Q,))[0]


def test_scene_report_grades_cubes_and_level_slots():
    rm = RM.ReachMap(RM.GRID_X, RM.GRID_Y, RM.GRID_Z, RM.YAWS,
                     *(np.ones((len(RM.GRID_X), len(RM.GRID_Y), len(RM.GRID_Z), len(RM.YAWS)), t)
                       for t in (bool, np.float32, np.float32)))
    r = RM.scene_report(ES.sample(100, 1), rm)
    assert r["n_slots"] == 3 and r["verdict"] == "full" and len(r["cubes"]) == 9
    rm.grades[:] = 0
    assert RM.scene_report(ES.sample(102, 2), rm)["verdict"] == "none"
