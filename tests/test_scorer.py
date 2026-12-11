import pytest

from raise26_challenge import metrics as M
from raise26_challenge import runner as R
from raise26_challenge import scorer as SC


def _ep(placement, steps, energy=10.0, smooth=0.1, n=3, penalty=0.0, level=1):
    filled = [f"slot_r0_c{i}" for i in range(int(round(placement * n)))]
    return R.EpisodeResult(0, level, steps, True, placement, placement, True, energy, smooth,
                           {}, penalty, filled)


def test_rank_points_ties_and_ineligible():
    assert SC._rank_points([3, 2, 1], True, [True] * 3) == [1.0, 0.5, 0.0]
    assert SC._rank_points([1, 1, 0], True, [True] * 3) == [0.75, 0.75, 0.0]
    # the ineligible team is last even with the best raw value
    assert SC._rank_points([1, 5, 9], False, [False, True, True]) == [0.0, 1.0, 0.5]


def test_doing_nothing_does_not_win_time():
    res = {"idle": [_ep(0.0, 1)], "builder": [_ep(1.0, 900)]}
    out = SC.rank_teams(res)
    assert list(out) == ["builder", "idle"]
    assert out["builder"]["score"] == pytest.approx(sum(M.WEIGHTS.values()))
    assert out["idle"]["score"] == 0.0


def test_weights_and_penalty():
    res = {"a": [_ep(1.0, 600, penalty=2.0)], "b": [_ep(1.0, 300)]}
    out = SC.rank_teams(res)
    # same placement/compactness/energy/smoothness (tie: 0.5 each), b faster
    w = M.WEIGHTS
    tie = 0.5 * (w["placement"] + w["compactness"] + w["efficiency"] + w["smoothness"])
    assert out["b"]["score"] == pytest.approx(tie + w["time"])
    assert out["a"]["score"] == pytest.approx(tie - 2.0 * SC.SAFETY_SCALE)


def test_level_factors_give_each_level_its_share():
    """6/6/18 scenes: L1 x1.0, L2 x1.5, L3 x0.83, so the levels count 20/30/50 (organiser, 10 Dec)."""
    levels = [1] * 6 + [2] * 6 + [3] * 18
    f = SC.level_factors(levels)
    share = {lv: sum(x for x, l in zip(f, levels) if l == lv) / len(levels) for lv in (1, 2, 3)}
    assert share == pytest.approx(M.LEVEL_WEIGHTS)
    assert f[0] == pytest.approx(1.0) and f[6] == pytest.approx(1.5) and f[12] == pytest.approx(0.5 * 30 / 18)
    assert SC.level_factors([3, 3]) == pytest.approx([1.0, 1.0])     # one level: unchanged


def test_ranking_weighs_scenes_by_level_and_scales_penalties():
    """Team a wins an L2 scene, b an L3 scene of equal raw value: with 1 L2 + 1 L3 scene the L2
    scene counts 0.3/0.8 x 2 and the L3 scene 0.5/0.8 x 2, so b leads. Penalties are scaled by
    SAFETY_SCALE (0.1) and by the level factor."""
    assert SC.SAFETY_SCALE == pytest.approx(0.1)
    res = {"a": [_ep(1.0, 300, level=2), _ep(0.0, 300, level=3)],
           "b": [_ep(0.0, 300, level=2), _ep(1.0, 300, level=3, penalty=10.0)]}
    out = SC.rank_teams(res)
    full = sum(M.WEIGHTS.values())
    f2, f3 = 0.3 / 0.8 * 2, 0.5 / 0.8 * 2
    assert out["a"]["score"] == pytest.approx(full * f2)
    assert out["b"]["score"] == pytest.approx(full * f3 - 10.0 * 0.1 * f3)
    assert list(out) == ["b", "a"]


def test_penalties_can_never_add_points():
    """A (corrupted) negative or non-finite penalty never raises a score; non-finite metric values
    rank worst; the configured points and scale are positive (organiser, 10 Dec)."""
    assert SC.SAFETY_SCALE > 0 and all(v > 0 for v in R.SAFETY_POINTS.values())
    clean = SC.rank_teams({"a": [_ep(1.0, 300)], "b": [_ep(1.0, 600)]})
    for bad in (-50.0, float("nan"), float("-inf")):
        out = SC.rank_teams({"a": [_ep(1.0, 300, penalty=bad)], "b": [_ep(1.0, 600)]})
        assert out["a"]["score"] <= clean["a"]["score"] + 1e-9 and out["a"]["penalty"] >= 0.0
    assert SC._rank_points([float("nan"), 2.0, 1.0], True, [True] * 3) == [0.0, 1.0, 0.5]
    assert SC._rank_points([float("inf"), 5.0], False, [True] * 2) == [0.0, 1.0]
