import numpy as np
import pytest

from raise26_challenge import env_train as E
from raise26_challenge import motion_planner as MP


def test_safe_z_matches_training_env():
    assert MP.SAFE_Z == E.SAFE_Z


def test_straight_route_without_obstacles():
    w = MP.route([0.4, -0.3], [0.55, 0.3])
    assert w.shape == (2, 3) and (w[:, 2] == MP.SAFE_Z).all()
    assert np.allclose(w[0, :2], [0.4, -0.3]) and np.allclose(w[-1, :2], [0.55, 0.3])


def test_route_goes_around_a_wall():
    wall = np.array([[0.45, -0.1], [0.55, -0.1], [0.55, 0.1], [0.45, 0.1]])
    w = MP.route([0.5, -0.35], [0.5, 0.35], [wall])
    assert len(w) > 2
    for a, b in zip(w[:-1], w[1:]):
        for t in np.linspace(0, 1, 50):
            assert not MP.blocked(a[:2] + (b[:2] - a[:2]) * t, [wall], MP.CLEARANCE - 1e-6)


def test_no_path_raises():
    box = np.array([[0.3, -0.6], [0.95, -0.6], [0.95, 0.6], [0.3, 0.6]])   # covers the goal side
    with pytest.raises(ValueError):
        MP.route([0.25, 0.0], [0.9, 0.0], [box])


# ---------------------------------------------------------------- plan_transfer (L2/L3)
def _wall_block(x0, y0, x1, y1, h, t=0.016):
    d = np.array([x1 - x0, y1 - y0]) / np.hypot(x1 - x0, y1 - y0)
    n = np.array([-d[1], d[0]]) * t / 2
    a, b = np.array([x0, y0]), np.array([x1, y1])
    return MP.Block(np.array([a - n, b - n, b + n, a + n]), np.full(4, h))


def _check_clear(path, blocks):
    """Independent check on the exact footprints: along the transfer (after the lift) the held
    cube's lowest point is MARGIN_Z above every block top within CLEAR_XY."""
    lifted = path.points[:, 2] >= path.points[0, 2] + MP.LIFT - 1e-9
    for p in path.points[lifted]:
        for bl in blocks:
            if MP._quad_dist(p[:2], bl.quad) < MP.CLEAR_XY - 0.011:     # sample spacing slack
                assert p[2] - MP.HANG >= bl.top.max() + MP.MARGIN_Z - 0.01, (p, bl.top)


def test_transfer_without_obstacles_is_a_straight_low_line():
    start, goal = np.array([0.40, -0.30, 0.02]), np.array([0.55, 0.30, 0.172])
    path = MP.plan_transfer(start, goal)
    assert path.kind == "over"
    assert np.allclose(path.points[0], start) and np.allclose(path.points[-1], goal + [0, 0, MP.PRE_PLACE])
    # straight in the table plane, never above the higher end point, rising monotonically
    d = np.cross(np.r_[goal[:2] - start[:2], 0], np.c_[path.points[:, :2] - start[:2], np.zeros(len(path.points))])
    assert np.abs(d[:, 2]).max() / np.linalg.norm(goal[:2] - start[:2]) < 1e-6
    assert path.points[:, 2].max() <= goal[2] + MP.PRE_PLACE + 1e-9
    assert np.all(np.diff(path.points[:, 2]) >= -1e-9)


def test_transfer_arches_smoothly_over_a_low_wall():
    start, goal = np.array([0.40, -0.30, 0.02]), np.array([0.55, 0.30, 0.172])
    blocks = [_wall_block(0.30, 0.0, 0.65, 0.0, 0.20)]
    path = MP.plan_transfer(start, goal, blocks)
    assert path.kind == "over"
    _check_clear(path, blocks)
    assert path.points[:, 2].max() < 0.20 + MP.HANG + MP.MARGIN_Z + 0.04      # not needlessly high
    arch = path.points[path.points[:, 2] >= start[2] + MP.LIFT - 1e-9]
    slope = np.diff(arch[:, 2]) / np.linalg.norm(np.diff(arch[:, :2], axis=0), axis=1)
    assert np.abs(np.diff(slope)).max() < 0.5                                   # no kinks


def test_transfer_goes_around_a_wall_too_tall_to_pass_over():
    start, goal = np.array([0.40, -0.30, 0.02]), np.array([0.55, 0.30, 0.172])
    blocks = [_wall_block(0.40, 0.0, 0.70, 0.0, 0.60), _wall_block(0.30, -0.15, 0.50, -0.15, 0.10)]
    path = MP.plan_transfer(start, goal, blocks)
    assert path.kind == "around"
    for p in path.points:
        assert MP._quad_dist(p[:2], blocks[0].quad) >= MP.CLEAR_XY - 1e-6
    _check_clear(path, blocks[1:])
    assert path.points[:, 2].max() <= MP.Z_MAX


def test_transfer_rises_vertically_clear_of_a_wall_beside_the_cube():
    """A wall 5 cm from the cube (inside CLEAR_XY): the hand goes straight up until clear of it,
    then sideways; and straight down at the end when the slot has a wall beside it."""
    start, goal = np.array([0.40, -0.30, 0.02]), np.array([0.55, 0.30, 0.172])
    blocks = [_wall_block(0.35, -0.35, 0.35, -0.25, 0.15), _wall_block(0.60, 0.25, 0.60, 0.35, 0.30)]
    path = MP.plan_transfer(start, goal, blocks)
    at_start = np.linalg.norm(path.points[:, :2] - start[:2], axis=1) < 1e-9
    first_side = np.argmin(at_start)
    assert at_start[:first_side].all() and first_side > 0
    assert path.points[first_side - 1, 2] >= 0.15 + MP.HANG + MP.MARGIN_Z - 1e-6
    assert np.allclose(path.points[-1], goal + [0, 0, MP.PRE_PLACE])
    end_col = np.linalg.norm(path.points[:, :2] - goal[:2], axis=1) < 1e-9
    assert path.points[end_col, 2].max() >= 0.30 + MP.HANG + MP.MARGIN_Z - 1e-6
    sideways = ~at_start & ~end_col
    for p in path.points[sideways]:
        for bl in blocks:
            if MP._quad_dist(p[:2], bl.quad) < MP.CLEAR_XY - 0.011:
                assert p[2] - MP.HANG >= bl.top.max() + MP.MARGIN_Z - 0.01


def test_transfer_on_a_height_map_matches_the_blocks():
    """Obstacles as a perceived height map (1 cm cells, perception.HeightMap.points()) give the
    same kind of path, clear of the true block."""
    class Map:
        def __init__(self, blocks, cell=0.01, x0=-0.12, y0=-0.58):
            self.h = np.zeros((105, 116))
            for b in blocks:
                p, t = b.samples(0.003)
                ix, iy = np.floor((p[:, 0] - x0) / cell).astype(int), np.floor((p[:, 1] - y0) / cell).astype(int)
                np.maximum.at(self.h, (ix, iy), t)
            self.x0, self.y0, self.cell = x0, y0, cell

        def points(self):
            ix, iy = np.nonzero(self.h > 0.005)
            return np.stack([self.x0 + (ix + 0.5) * self.cell, self.y0 + (iy + 0.5) * self.cell], 1), self.h[ix, iy]

    start, goal = np.array([0.40, -0.30, 0.02]), np.array([0.55, 0.30, 0.172])
    for blocks, kind in (([_wall_block(0.30, 0.0, 0.65, 0.0, 0.20)], "over"),
                         ([_wall_block(0.40, 0.0, 0.70, 0.0, 0.60)], "around")):
        path = MP.plan_transfer(start, goal, Map(blocks))
        assert path.kind == kind
        if kind == "over":
            _check_clear(path, blocks)
        else:
            assert min(MP._quad_dist(p[:2], blocks[0].quad) for p in path.points) >= MP.CLEAR_XY - 0.01


def test_least_turn_yaws():
    for cube_yaw in np.linspace(-np.pi, np.pi, 17):
        for axis in (0.0, 0.3, np.pi / 2):
            g, p = MP.least_turn_yaws(cube_yaw, axis)
            assert abs(np.sin(2 * (g - cube_yaw))) < 1e-9 and abs(np.cos(g - cube_yaw) * np.sin(g - cube_yaw)) < 1e-9
            assert abs(np.sin(p - axis)) < 1e-9
            assert abs(p - g) <= np.pi / 4 + 1e-9
    path = MP.plan_transfer([0.4, -0.3, 0.02], [0.55, 0.3, 0.172], grasp_yaw=0.2, place_yaw=0.5)
    assert np.isclose(path.yaw[0], 0.2) and np.isclose(path.yaw[-1], 0.5)
    assert np.all(np.diff(path.yaw) >= 0)


def test_transfer_on_sampled_l3_scenes():
    """Every reachable cube of a few generated L3 scenes gets a clear path to a bottom-row slot."""
    from raise26_challenge import obstacles as O
    slot = np.array([0.55, 0.30, 0.172])
    for seed in range(4):
        lay = O.sample_scene(seed)
        blocks = [b for st in lay.structures for b in st.blocks()]
        for name, (p, yaw) in lay.cubes.cubes.items():
            if name in lay.unreachable:
                continue
            path = MP.plan_transfer(np.asarray(p, float), slot, blocks)
            _check_clear(path, blocks)
            assert path.points[:, 2].max() <= MP.Z_MAX
